"""第一性原理运动学 + 声学事实提取器（纯离线：标准库 + numpy + Pillow + 系统 ffmpeg）。

设计目标：在**没有 opencv / scipy** 的标准离线沙箱里，把每一拍动作的「物理真相」量化出来，
让“左右手写反”“没发力的伸臂顶架写成重拳”这类浮夸/颠倒错误在渲染前就被机器拦住：

1. `peak_motion_speed`：上肢交锋核心区相邻帧位移速率（帧差 / 空间梯度 ≈ 像素/帧）95 分位；
2. `motion_blur_drop`：高速帧相对静止帧的水平梯度高频能量下降量（动态模糊程度）；
3. `contact_dwell_ms`：触点邻域内头部/抱架交汇区最长“连续不动”时长（手臂贴住抱架顶架 ≈ 驻留）；
4. `torso_turn_score`：腰胯带外观变化幅度（转胯送肩强度）；
5. `target_recoil_score`：触点后上半身受迫运动能量（真实命中才有的被动抖动）；
6. `impact_transient_db`：100-2500 Hz 皮革击打频段 20ms 峰值包络相对底噪的突显度。

同时产出两件**人工目检工件**（都在 `cache/<slug>/round_XX/facts/`）：
- `moment_XX_slow8x.mp4`：0.125x（8 倍慢放）运动尾迹视频，暖橙红=向右推进，青色=向左推进，
  顶部 36px 物理仪表栏显示 `orig_t / frame / speed / audio_spike`（全部 Pillow 绘制，
  **绝不使用 ffmpeg drawtext/subtitles 滤镜**）；
- `moment_XX_audio_1x.mp3`：该精讲窗口的 1.0x 原声切片，用于实听确认击打声是否真的存在。
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schemas import (
    BeatPhysicalFacts,
    HudOverlayEvent,
    MomentPhysicalFacts,
    PowerLevel,
    RoundAnalysis,
    RoundPhysicalFacts,
)

# ---- 采样常量 ----
FPS = 25
FRAME_MS = 1000.0 / FPS  # 40ms
ANALYSIS_W, ANALYSIS_H = 640, 360
VIDEO_W, VIDEO_H = 1280, 720
_VIDEO_SCALE = VIDEO_W // ANALYSIS_W  # 720p 检验视频相对分析分辨率的倍数（=2）
AUDIO_SR = 16000
SLOW_FACTOR = 8  # 0.125x 慢放
PRE_MARGIN = 0.16  # 窗口前置余量（秒）
POST_MARGIN = 0.24  # 窗口后置余量（秒）
HUD_H = 36

# ---- 区域划分（归一化 [0,1]）----
CORE_BOX = (0.18, 0.82, 0.12, 0.62)  # x0, x1, y0, y1 上肢交锋核心区
HEAD_BOX = (0.25, 0.75, 0.05, 0.45)  # 头部/抱架交汇区
TORSO_BOX = (0.20, 0.80, 0.55, 0.85)  # 腰胯带
UPPER_BOX = (0.15, 0.85, 0.05, 0.55)  # 上半身

# ---- 计算阈值 ----
_GRAD_EPS = 5.0  # 帧差/梯度除法的正则项（灰度级）
_MOTION_DIFF_MIN = 4.0  # 参与位移估计的最小帧差（滤掉压缩噪声）
_MOTION_COVER_MIN = 0.002  # 运动像素最小覆盖率（0.2%）
_SPEED_MIN_REF = 3.0  # 相对突显基准下限（像素/帧@640 宽）
_SPEED_REL = 3.0  # 相对突显系数：本 Moment 中位运动速度 × 该系数 = 满量程 100
_DWELL_REL = 0.95  # 驻留阈值 = 本 Moment 中位非刚体残差 × 该系数（相对突显）
_DWELL_RESIDUAL_MIN = 3.0  # 驻留残差阈值下限（灰度级）
_DWELL_RESIDUAL_MAX = 13.0  # 驻留残差阈值上限（灰度级，防止快门变形长驻留）
_DWELL_MAX_SHIFT = 20  # HEAD_BOX 局部对齐允许的最大整数平移（像素）
_CAM_MAX_SHIFT = 24  # 全画幅手持镜头摇移允许的最大整数平移（像素）
_SCORE_FULL_SCALE = 255.0  # 区域外观变化分数归一化分母（灰度级满量程）
_TRAIL_DIFF_MIN = 22.0  # 运动尾迹的显著运动门槛
_SILENCE_RMS = 1e-4  # ≈ -80 dBFS，视为全静音
_IMPACT_MAX_DB = 40.0  # 击打突显度上限（防止底噪趋零时爆表）
_BAND_LO_HZ, _BAND_HI_HZ = 100.0, 2500.0

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Courier.ttc",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)


# --------------------------------------------------------------------------- #
# 基础 IO
# --------------------------------------------------------------------------- #

def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"命令失败: {' '.join(cmd)}\n{proc.stderr[-2000:]}")


def _decode_video(video: Path, start: float, dur: float, w: int, h: int) -> np.ndarray:
    """解码 [start, start+dur] 为 (N, h, w, 3) uint8 数组（fps=25，直接 scale 到目标尺寸）。"""
    if dur <= 0:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}",
        "-i", str(video),
        "-vf", f"fps={FPS},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fb = w * h * 3
    n = len(raw) // fb
    if n == 0:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    return np.frombuffer(raw[: n * fb], dtype=np.uint8).reshape(n, h, w, 3).copy()


def _decode_audio(video: Path, start: float, dur: float) -> np.ndarray:
    """解码为 16kHz 单声道 float32 [-1, 1]。"""
    if dur <= 0:
        return np.zeros(0, dtype=np.float32)
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}",
        "-i", str(video),
        "-ac", "1", "-ar", str(AUDIO_SR),
        "-f", "s16le", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _gray_batch(frames: np.ndarray) -> np.ndarray:
    """(N,H,W,3) uint8 → (N,H,W) float32 灰度。"""
    f = frames.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _crop(h: int, w: int, box: tuple[float, float, float, float]) -> tuple[slice, slice]:
    x0, x1, y0, y1 = box
    return (
        slice(int(y0 * h), max(int(y1 * h), int(y0 * h) + 1)),
        slice(int(x0 * w), max(int(x1 * w), int(x0 * w) + 1)),
    )


def _box_blur(a: np.ndarray) -> np.ndarray:
    """3x3 均值模糊（纯 numpy，替代 scipy.ndimage.uniform_filter）。"""
    if a.shape[0] < 3 or a.shape[1] < 3:
        return a
    p = np.pad(a, 1, mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0


def _dilate(mask: np.ndarray) -> np.ndarray:
    """3x3 膨胀（纯 numpy，让尾迹更连贯可见）。"""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


# --------------------------------------------------------------------------- #
# 手持镜头摇移（Camera Pan）刚体对齐：纯 numpy 2D FFT 相位相关
# --------------------------------------------------------------------------- #

_HANN_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _hanning2d(shape: tuple[int, int]) -> np.ndarray:
    win = _HANN_CACHE.get(shape)
    if win is None:
        win = np.hanning(shape[0])[:, None] * np.hanning(shape[1])[None, :]
        _HANN_CACHE[shape] = win
    return win


def _phase_align_shift(
    prev_patch: np.ndarray,
    cur_patch: np.ndarray,
    max_shift: int = 20,
) -> tuple[int, int]:
    """2D FFT 相位相关求刚体整像素平移 (dy, dx)，满足 `prev[y+dy, x+dx] ≈ cur[y, x]`。

    两个块先减均值再乘汉宁窗抑制边界泄漏，互功率谱取相位后 `irfft2` 找峰，
    峰值裁剪到 `[-max_shift, max_shift]`。本函数不使用 `np.roll`（避免环绕伪影），
    调用方一律用 `_aligned_pair` 的重叠子区域比对。
    """
    a = np.asarray(prev_patch, dtype=np.float32)
    b = np.asarray(cur_patch, dtype=np.float32)
    if a.shape != b.shape or a.shape[0] < 8 or a.shape[1] < 8:
        return 0, 0
    win = _hanning2d(a.shape)
    a = (a - float(a.mean())) * win
    b = (b - float(b.mean())) * win
    cross = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
    cross /= np.abs(cross) + 1e-8
    corr = np.fft.irfft2(cross, s=a.shape)
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = peak[0] if peak[0] <= a.shape[0] // 2 else peak[0] - a.shape[0]
    dx = peak[1] if peak[1] <= a.shape[1] // 2 else peak[1] - a.shape[1]
    return int(np.clip(dy, -max_shift, max_shift)), int(np.clip(dx, -max_shift, max_shift))


def _overlap_bounds(shape: tuple[int, int], dy: int, dx: int) -> tuple[int, int, int, int] | None:
    """`prev[y+dy, x+dx] ≈ cur[y, x]` 的有效重叠区（cur 坐标系）。"""
    h, w = shape
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return None
    return y0, y1, x0, x1


def _aligned_pair(
    prev: np.ndarray,
    cur: np.ndarray,
    dy: int = 0,
    dx: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """扣除刚体平移后返回重叠区内的逐像素对应视图 (prev_view, cur_view)。"""
    bounds = _overlap_bounds(cur.shape, dy, dx)
    if bounds is None:
        return None
    y0, y1, x0, x1 = bounds
    return prev[y0 + dy:y1 + dy, x0 + dx:x1 + dx], cur[y0:y1, x0:x1]


def _camera_shifts(gray: np.ndarray, max_shift: int = _CAM_MAX_SHIFT) -> list[tuple[int, int]]:
    """逐帧估计全画幅手持镜头摇移：shifts[k] 使 `gray[k-1]` 平移后与 `gray[k]` 对齐。"""
    shifts: list[tuple[int, int]] = [(0, 0)]
    for k in range(1, len(gray)):
        shifts.append(_phase_align_shift(gray[k - 1], gray[k], max_shift=max_shift))
    return shifts


def _cumulative_shift(shifts: list[tuple[int, int]], k_a: int, k_b: int) -> tuple[int, int]:
    """k_a → k_b 的累计镜头摇移（用于跨多帧的区域外观变化对比）。"""
    dy = dx = 0
    for k in range(k_a + 1, min(k_b, len(shifts) - 1) + 1):
        dy += shifts[k][0]
        dx += shifts[k][1]
    return dy, dx


# --------------------------------------------------------------------------- #
# 五维物理量（全部先扣相机摇移再统计）
# --------------------------------------------------------------------------- #

def _displacement_percentile(
    prev: np.ndarray,
    cur: np.ndarray,
    box: tuple[float, float, float, float] = CORE_BOX,
    dy: int = 0,
    dx: int = 0,
) -> float:
    """扣除相机摇移后，box 内相邻帧位移速率 95 分位（像素/帧，640 宽量纲）。"""
    h, w = cur.shape
    ys, xs = _crop(h, w, box)
    pair = _aligned_pair(prev[ys, xs], cur[ys, xs], dy, dx)
    if pair is None:
        return 0.0
    pv, cv = pair
    d = np.abs(cv - pv)
    moving = d >= _MOTION_DIFF_MIN
    if moving.mean() < _MOTION_COVER_MIN:
        return 0.0
    gy, gx = np.gradient(cv)
    grad = _box_blur(np.sqrt(gx * gx + gy * gy))
    vals = (d / (grad + _GRAD_EPS))[moving]
    if vals.size == 0:
        return 0.0
    return float(np.percentile(vals, 95))


def _frame_motion_series(
    gray: np.ndarray,
    cam_shifts: list[tuple[int, int]],
    box: tuple[float, float, float, float] = CORE_BOX,
) -> np.ndarray:
    """每帧（相对前一帧）在 box 内的位移速率序列（像素/帧，已扣相机摇移）。"""
    out = np.zeros(len(gray), dtype=np.float32)
    for k in range(1, len(gray)):
        out[k] = _displacement_percentile(gray[k - 1], gray[k], box, *cam_shifts[k])
    return out


def _speed_reference(disp_series: np.ndarray) -> float:
    """跨景别相对突显基准 = 本 Moment 中位运动速度 × 系数（下限保护）。"""
    vals = disp_series[1:] if disp_series.size > 1 else disp_series
    med = float(np.median(vals)) if vals.size else 0.0
    return max(_SPEED_MIN_REF, _SPEED_REL * med)


def _peak_motion_speed(disp_series: np.ndarray, k_lo: int, k_hi: int, ref: float) -> float:
    """beat 区间内位移速率峰值相对本 Moment 中位背景运动的突显度（归一化 0-100）。"""
    seg = disp_series[max(1, k_lo): min(len(disp_series), k_hi + 1)]
    if seg.size == 0 or ref <= 0:
        return 0.0
    return float(min(100.0, 100.0 * float(seg.max()) / ref))


def _motion_blur_drop(gray: np.ndarray, k_lo: int, k_hi: int, cam_shifts: list[tuple[int, int]]) -> float:
    """高速帧相对静止帧的水平梯度高频能量下降量（0-100，越大越糊）。"""
    energies: list[float] = []
    motions: list[float] = []
    h, w = gray.shape[1], gray.shape[2]
    ys, xs = _crop(h, w, CORE_BOX)
    for k in range(max(1, k_lo), min(len(gray), k_hi + 1)):
        pair = _aligned_pair(gray[k - 1][ys, xs], gray[k][ys, xs], *cam_shifts[k])
        if pair is None:
            continue
        pv, cv = pair
        dx1 = np.abs(np.diff(cv, axis=1))
        energies.append(float(np.abs(np.diff(dx1, axis=1)).mean()))  # 水平梯度二阶（高频）能量
        motions.append(float(np.abs(cv - pv).mean()))
    if not energies:
        return 0.0
    e = np.asarray(energies)
    m = np.asarray(motions)
    fast = e[m >= np.percentile(m, 75)]
    slow = e[m <= np.percentile(m, 25)]
    if fast.size == 0 or slow.size == 0:
        return 0.0
    e_fast = float(fast.mean())
    e_slow = float(slow.mean())
    if e_slow <= 1e-6:
        return 0.0
    return float(np.clip(100.0 * (1.0 - min(e_fast / e_slow, 1.0)), 0.0, 100.0))


def _head_residual_series(gray: np.ndarray) -> np.ndarray:
    """逐帧 `HEAD_BOX` 局部刚体对齐后的非刚体残差序列（index 0 占位，不做统计）。

    先对头部/抱架交汇区做局部相位相关对齐（扣除两人头部 + 贴靠手臂随手持镜头的
    共同平移），再取重叠区残差均值：手臂贴死抱架共同平移时残差极小，
    主动出拳/摇闪（手与头相对位移）时残差明显变大。
    """
    h, w = gray.shape[1], gray.shape[2]
    ys, xs = _crop(h, w, HEAD_BOX)
    out = np.zeros(len(gray), dtype=np.float32)
    for k in range(1, len(gray)):
        prev_p = gray[k - 1][ys, xs]
        cur_p = gray[k][ys, xs]
        dy, dx = _phase_align_shift(prev_p, cur_p, max_shift=_DWELL_MAX_SHIFT)
        pair = _aligned_pair(prev_p, cur_p, dy, dx)
        out[k] = 1e6 if pair is None else float(np.abs(pair[1] - pair[0]).mean())
    return out


def _dwell_threshold(resid: np.ndarray) -> float:
    """驻留残差阈值：相对本 Moment 中位残差突显（带上下限）。"""
    med = float(np.median(resid[1:])) if resid.size > 1 else 0.0
    return float(np.clip(_DWELL_REL * med, _DWELL_RESIDUAL_MIN, _DWELL_RESIDUAL_MAX))


def _contact_dwell_ms(resid: np.ndarray, k_lo: int, k_hi: int, threshold: float) -> int:
    """触点邻域内头部/抱架交汇区最长“非刚体残差极小”时长（毫秒，1 帧 = 40ms）。"""
    k_lo = max(1, k_lo)
    k_hi = min(len(resid) - 1, k_hi)
    if k_hi < k_lo:
        return 0
    best = 0
    run = 0
    for k in range(k_lo, k_hi + 1):
        if float(resid[k]) <= threshold:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return int(round(best * FRAME_MS))


def _region_change(
    gray: np.ndarray,
    k_a: int,
    k_b: int,
    box: tuple[float, float, float, float],
    shift: tuple[int, int] = (0, 0),
) -> float:
    """两个时间点之间区域外观变化幅度（归一化 0-100，已扣累计镜头摇移）。"""
    if k_b <= k_a or k_b >= len(gray):
        return 0.0
    h, w = gray.shape[1], gray.shape[2]
    ys, xs = _crop(h, w, box)
    pair = _aligned_pair(gray[k_a][ys, xs], gray[k_b][ys, xs], shift[0], shift[1])
    if pair is None:
        return 0.0
    raw = float(np.abs(pair[1] - pair[0]).mean())
    return float(min(100.0, 100.0 * raw / _SCORE_FULL_SCALE))


def _recoil_score(gray: np.ndarray, k_hi: int, cam_shifts: list[tuple[int, int]]) -> float:
    """触点后 0.16s 上半身受迫运动能量（归一化 0-100，已扣相机摇移）。"""
    k_lo = max(1, k_hi)
    k_end = min(len(gray) - 1, k_hi + int(round(0.16 * FPS)))
    h, w = gray.shape[1], gray.shape[2]
    ys, xs = _crop(h, w, UPPER_BOX)
    vals: list[float] = []
    for k in range(k_lo, k_end + 1):
        pair = _aligned_pair(gray[k - 1][ys, xs], gray[k][ys, xs], *cam_shifts[k])
        if pair is not None:
            vals.append(float(np.abs(pair[1] - pair[0]).mean()))
    if not vals:
        return 0.0
    return float(min(100.0, 100.0 * np.mean(vals) / _SCORE_FULL_SCALE))


def _bandpass(pcm: np.ndarray, lo: float, hi: float, sr: int = AUDIO_SR) -> np.ndarray:
    """纯 numpy.fft.rfft 理想带通（保留皮革击打频段）。"""
    if pcm.size < 8:
        return pcm
    spec = np.fft.rfft(pcm)
    freqs = np.fft.rfftfreq(pcm.size, d=1.0 / sr)
    spec[(freqs < lo) | (freqs > hi)] = 0.0
    return np.fft.irfft(spec, n=pcm.size)


def _envelope(pcm: np.ndarray, sr: int = AUDIO_SR, win: float = 0.02, hop: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """20ms 窗 / 5ms 步长的 RMS 包络，返回 (包络, 每段中心相对时间)。"""
    n = max(1, int(sr * win))
    h = max(1, int(sr * hop))
    if pcm.size < n:
        rms = float(np.sqrt(np.mean(pcm ** 2) + 1e-12)) if pcm.size else 0.0
        return np.array([rms], dtype=np.float32), np.array([0.0], dtype=np.float32)
    cnt = 1 + (pcm.size - n) // h
    idx = np.arange(n)[None, :] + (np.arange(cnt) * h)[:, None]
    frames = pcm[idx]
    env = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    centers = (np.arange(cnt) * h + n / 2.0) / sr
    return env.astype(np.float32), centers.astype(np.float32)


def _envelope_prominence(env: np.ndarray, centers: np.ndarray, t: float, *, half: float = 0.08) -> float:
    """t 附近 20ms 峰值包络相对前后背景中位底噪的突显度（dB，全静音为 0.0）。"""
    if env.size == 0 or float(env.max()) < _SILENCE_RMS:
        return 0.0
    sel = (centers >= t - half) & (centers <= t + half)
    if not sel.any():
        return 0.0
    peak = float(env[sel].max())
    bg_mask = ~((centers >= t - 3 * half) & (centers <= t + 3 * half))
    bg = float(np.median(env[bg_mask])) if bg_mask.any() else float(np.median(env))
    bg = max(bg, _SILENCE_RMS)
    if peak <= 0.0:
        return 0.0
    return float(np.clip(20.0 * math.log10(peak / bg), 0.0, _IMPACT_MAX_DB))


def suggest_power_level(
    *,
    peak_motion_speed: float,
    contact_dwell_ms: int,
    torso_turn_score: float,
    target_recoil_score: float,
    impact_transient_db: float,
) -> PowerLevel:
    """按第一性原理物理量判定发力等级（防止虚探/顶架被写成重拳）。"""
    if contact_dwell_ms >= 200 and impact_transient_db < 5.5 and peak_motion_speed < 28:
        return "feint_post"
    if (
        peak_motion_speed >= 32
        and (
            torso_turn_score >= 14
            or impact_transient_db >= 6.5
            or target_recoil_score >= 18
        )
        and contact_dwell_ms < 200
    ):
        return "heavy_power"
    if peak_motion_speed >= 20 and contact_dwell_ms < 200:
        return "crisp_snap"
    return "light_probe"


# --------------------------------------------------------------------------- #
# 目检工件：1.0x 原声切片 + 0.125x 运动尾迹视频
# --------------------------------------------------------------------------- #

def _hud_font(size: int = 26):
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 老版本 Pillow
        return ImageFont.load_default()


def _cut_audio_1x(video: Path, start: float, dur: float, out_mp3: Path) -> None:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.05, dur):.3f}",
        "-i", str(video), "-vn", "-ac", "2", "-ar", "44100",
        "-c:a", "libmp3lame", "-b:a", "160k", str(out_mp3),
    ])


def _render_slow8x(
    video: Path,
    out_mp4: Path,
    start: float,
    dur: float,
    frame_times: np.ndarray,
    speed_curve: np.ndarray,
    spike_curve: np.ndarray,
    cam_shifts: list[tuple[int, int]] | None = None,
) -> None:
    """以 0.125x 输出运动尾迹 + 顶部物理仪表栏视频（每帧重复 8 次，25fps 编码）。

    `cam_shifts` 为分析分辨率下逐帧全画幅手持镜头摇移；输出分辨率恰好是 2 倍，
    因此直接 ×2 扣除，尾迹只高亮真正挥出的拳臂，不把围绳/背景刷上颜色。
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fb = VIDEO_W * VIDEO_H * 3
    dec = subprocess.Popen(
        [
            "ffmpeg", "-v", "error",
            "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}",
            "-i", str(video),
            "-vf", f"fps={FPS},scale={VIDEO_W}:{VIDEO_H}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{VIDEO_W}x{VIDEO_H}", "-framerate", str(FPS), "-i", "-",
            "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert dec.stdout is not None and enc.stdin is not None
    font = _hud_font()
    trail: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    prev_gray: np.ndarray | None = None
    prev_cx: float | None = None
    k = 0
    cys, cxs = _crop(VIDEO_H, VIDEO_W, CORE_BOX)  # 只在交锋核心区画尾迹，避免镜头摇移满屏刷色
    try:
        while True:
            buf = dec.stdout.read(fb)
            if len(buf) < fb:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(VIDEO_H, VIDEO_W, 3).astype(np.float32)
            gray = frame.mean(axis=2)
            if prev_gray is not None:
                shift = cam_shifts[k] if cam_shifts is not None and k < len(cam_shifts) else (0, 0)
                dy2, dx2 = shift[0] * _VIDEO_SCALE, shift[1] * _VIDEO_SCALE
                pair = _aligned_pair(prev_gray[cys, cxs], gray[cys, cxs], dy2, dx2)
                if pair is not None:
                    pv, cv = pair
                    core = np.abs(cv - pv)
                    mask_local = core > _TRAIL_DIFF_MIN
                    if int(mask_local.sum()) >= 40:
                        xs = np.arange(core.shape[1], dtype=np.float32)[None, :]
                        mass = float(core.sum())
                        cx = float((core * xs).sum() / mass) if mass > 0 else None
                        if cx is not None:
                            if prev_cx is None or cx > prev_cx + 1.0:
                                color = (255, 90, 60)  # 向右推进：暖橙红
                            elif cx < prev_cx - 1.0:
                                color = (50, 220, 255)  # 向左推进：青色
                            else:
                                color = trail[0][1] if trail else (255, 90, 60)
                            core_shape = (cys.stop - cys.start, cxs.stop - cxs.start)
                            bounds = _overlap_bounds(core_shape, dy2, dx2)
                            sub = np.zeros(core_shape, dtype=bool)
                            if bounds is not None:
                                y0, y1, x0, x1 = bounds
                                sub[y0:y1, x0:x1] = _dilate(mask_local)
                            mask = np.zeros(gray.shape, dtype=bool)
                            mask[cys, cxs] = sub
                            trail.insert(0, (mask, color))
                            trail = trail[:3]
                            prev_cx = cx
            for age, (mask, color) in enumerate(trail):
                alpha = 0.38 / (1.0 + 1.6 * age)
                frame[mask] = frame[mask] * (1.0 - alpha) + np.asarray(color, dtype=np.float32) * alpha

            img = Image.fromarray(frame.clip(0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, VIDEO_W, HUD_H], fill=(14, 14, 18))
            t_orig = float(frame_times[k]) if k < len(frame_times) else start
            spd = float(speed_curve[k]) if k < len(speed_curve) else 0.0
            db = float(spike_curve[k]) if k < len(spike_curve) else 0.0
            hud = f"orig_t={t_orig:.2f}s | frame={k} | speed={spd:.1f} | audio_spike={db:+.1f}dB"
            draw.text((10, 5), hud, fill=(0, 255, 180), font=font)
            out = np.asarray(img, dtype=np.uint8)
            for _ in range(SLOW_FACTOR):
                enc.stdin.write(out.tobytes())

            prev_gray = gray
            k += 1
    finally:
        if dec.stdout is not None:
            dec.stdout.close()
        dec.wait()
        try:
            enc.stdin.close()
        except Exception:  # pragma: no cover - 编码器已退出
            pass
        enc.wait()
    if enc.returncode != 0:  # pragma: no cover
        raise RuntimeError(f"慢放检验视频编码失败: {out_mp4}")


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #

def _frame_index(t: float, window_start: float, n_frames: int) -> int:
    if n_frames <= 0:
        return 0
    return int(min(max(round((t - window_start) * FPS), 0), n_frames - 1))


def extract_round_facts(
    video: Path,
    analysis: RoundAnalysis,
    cache_round_dir: Path,
    *,
    time_offset: float = 0.0,
    use_pose: bool = True,
) -> RoundPhysicalFacts:
    """对某回合全部启用精讲点做运动学/声学/可选 2D 姿态手性实测，落盘 facts.json 与目检视频。"""
    from .pose_chirality import (
        BeatPoseHandEstimate,
        PoseChiralityEstimator,
        estimate_moment_beat_hands,
        pose_backend_available,
    )

    facts_dir = cache_round_dir / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)

    pose_estimator: PoseChiralityEstimator | None = None
    if use_pose and pose_backend_available():
        try:
            pose_estimator = PoseChiralityEstimator()
        except Exception:  # noqa: BLE001 - 姿态权重缺失或推理后端异常时回退为 unknown
            pose_estimator = None

    enabled = [(i, m) for i, m in enumerate(analysis.moments, 1) if m.enabled]
    moments: list[MomentPhysicalFacts] = []

    for m_idx, (_, m) in enumerate(enabled, 1):
        win_start = max(0.0, m.start - time_offset - PRE_MARGIN)
        win_end = m.end - time_offset + POST_MARGIN
        dur = max(0.1, win_end - win_start)

        frames = _decode_video(video, win_start, dur, ANALYSIS_W, ANALYSIS_H)
        if frames.shape[0] < 2:
            raise RuntimeError(f"精讲 {m_idx}「{m.title}」窗口解码帧数不足（{frames.shape[0]}），无法实测")
        gray = _gray_batch(frames)
        # 先估全画幅手持镜头摇移，后续所有运动量都在扣移后的残差上统计
        cam_shifts = _camera_shifts(gray)
        disp_series = _frame_motion_series(gray, cam_shifts, CORE_BOX)
        speed_ref = _speed_reference(disp_series)
        head_resid = _head_residual_series(gray)
        dwell_thr = _dwell_threshold(head_resid)

        pcm = _decode_audio(video, win_start, dur)
        env, centers = _envelope(_bandpass(pcm, _BAND_LO_HZ, _BAND_HI_HZ))
        centers_abs = centers + win_start

        n = gray.shape[0]
        frame_times = win_start + np.arange(n, dtype=np.float32) / FPS
        speed_curve = np.minimum(100.0, 100.0 * disp_series / max(speed_ref, 1e-6)).astype(np.float32)
        spike_curve = np.asarray(
            [_envelope_prominence(env, centers_abs, float(t)) for t in frame_times], dtype=np.float32
        )

        audio_path = facts_dir / f"moment_{m_idx:02d}_audio_1x.mp3"
        _cut_audio_1x(video, m.start - time_offset - 0.25, (m.end - m.start) + 0.60, audio_path)
        slow_path = facts_dir / f"moment_{m_idx:02d}_slow8x.mp4"
        _render_slow8x(
            video, slow_path, win_start, dur, frame_times, speed_curve, spike_curve, cam_shifts
        )

        active_beats: list[tuple[int, object, int, int]] = []
        for b_idx, b in enumerate(m.beats, 1):
            if b.mode == "freeze" or b.end is None or b.end <= b.start:
                continue
            b_s = b.start - time_offset
            b_e = b.end - time_offset
            k_lo = _frame_index(b_s, win_start, n)
            k_hi = _frame_index(b_e, win_start, n)
            active_beats.append((b_idx, b, k_lo, k_hi))

        pose_estimates: list[BeatPoseHandEstimate]
        if pose_estimator is not None and active_beats:
            pose_estimates = estimate_moment_beat_hands(
                frames,
                [(k_lo, k_hi) for _, _, k_lo, k_hi in active_beats],
                estimator=pose_estimator,
            )
        else:
            pose_estimates = [
                BeatPoseHandEstimate("unknown", None, 0.0, 0.0, 0) for _ in active_beats
            ]
        del frames

        beats: list[BeatPhysicalFacts] = []
        for (b_idx, b, k_lo, k_hi), pose_est in zip(active_beats, pose_estimates):
            b_s = b.start - time_offset
            b_e = b.end - time_offset

            peak = _peak_motion_speed(disp_series, k_lo, k_hi, speed_ref)
            blur_drop = _motion_blur_drop(gray, k_lo, k_hi, cam_shifts)
            # 点刹拍的 b_e 是“顶架结束”时刻，真正的贴靠驻留发生在 [b_e - 0.32, b_e + 0.08]
            dwell_lo = _frame_index(max(b_s, b_e - 0.32), win_start, n)
            dwell_hi = _frame_index(min(win_end, b_e + 0.08), win_start, n)
            dwell = _contact_dwell_ms(head_resid, dwell_lo, dwell_hi, dwell_thr)
            torso = _region_change(
                gray, k_lo, k_hi, TORSO_BOX, _cumulative_shift(cam_shifts, k_lo, k_hi)
            )
            recoil = _recoil_score(gray, k_hi, cam_shifts)
            impact = _envelope_prominence(env, centers_abs, b_e)

            beats.append(
                BeatPhysicalFacts(
                    beat_index=b_idx,
                    start=round(b.start, 3),
                    end=round(b.end, 3),
                    peak_motion_speed=round(peak, 2),
                    motion_blur_drop=round(blur_drop, 2),
                    contact_dwell_ms=int(dwell),
                    torso_turn_score=round(torso, 2),
                    target_recoil_score=round(recoil, 2),
                    impact_transient_db=round(impact, 2),
                    suggested_power_level=suggest_power_level(
                        peak_motion_speed=peak,
                        contact_dwell_ms=dwell,
                        torso_turn_score=torso,
                        target_recoil_score=recoil,
                        impact_transient_db=impact,
                    ),
                    dominant_hand=pose_est.dominant_hand,
                    hand_displacement_ratio=pose_est.hand_displacement_ratio,
                )
            )

        moments.append(
            MomentPhysicalFacts(
                moment_index=m_idx,
                title=m.title,
                start=m.start,
                end=m.end,
                slow8x_video=str(slow_path.relative_to(cache_round_dir)),
                audio_1x=str(audio_path.relative_to(cache_round_dir)),
                beats=beats,
            )
        )

    hud_overlays = detect_hud_overlays(video, analysis.start, analysis.end, time_offset=time_offset)
    facts = RoundPhysicalFacts(
        round_number=analysis.number,
        moments=moments,
        hud_overlays=hud_overlays,
    )
    (facts_dir / "facts.json").write_text(facts.model_dump_json(indent=2), encoding="utf-8")
    return facts


def measure_spans_physics(
    video: Path,
    spans: list[tuple[str, float, float]],
    *,
    time_offset: float = 0.0,
) -> dict[str, BeatPhysicalFacts]:
    """轻量纯离线实测：对任意若干 `(span_id, orig_start_s, orig_end_s)` 提取运动学与声学物理量。

    不生成慢放视频或音频切片，专为 P03 独立复核阶段提供 `contact_dwell_ms` / `impact_transient_db`
    等客观物理提示（例如区分「伸臂顶架滞留 >= 200ms」与「实击刺拳/重拳」）。
    """
    valid = [(sid, s, e) for sid, s, e in spans if e > s + 0.03]
    if not valid or not Path(video).exists():
        return {}

    min_s = min(s for _, s, _ in valid)
    max_e = max(e for _, _, e in valid)
    win_start = max(0.0, min_s - time_offset - PRE_MARGIN)
    win_end = max(win_start + 0.12, max_e - time_offset + POST_MARGIN)
    dur = win_end - win_start
    try:
        frames = _decode_video(Path(video), win_start, dur, ANALYSIS_W, ANALYSIS_H)
    except Exception:  # noqa: BLE001 - 解码异常不阻断上层分析
        return {}
    if frames.shape[0] < 2:
        return {}

    gray = _gray_batch(frames)
    del frames
    cam_shifts = _camera_shifts(gray)
    disp_series = _frame_motion_series(gray, cam_shifts, CORE_BOX)
    speed_ref = _speed_reference(disp_series)
    head_resid = _head_residual_series(gray)
    dwell_thr = _dwell_threshold(head_resid)

    try:
        pcm = _decode_audio(Path(video), win_start, dur)
        env, centers = _envelope(_bandpass(pcm, _BAND_LO_HZ, _BAND_HI_HZ))
    except Exception:  # noqa: BLE001 - 无音轨视频按静音处理
        env, centers = np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    centers_abs = centers + win_start
    n = gray.shape[0]

    out: dict[str, BeatPhysicalFacts] = {}
    for idx, (sid, orig_s, orig_e) in enumerate(valid, 1):
        b_s = orig_s - time_offset
        b_e = orig_e - time_offset
        k_lo = _frame_index(b_s, win_start, n)
        k_hi = _frame_index(b_e, win_start, n)
        peak = _peak_motion_speed(disp_series, k_lo, k_hi, speed_ref)
        blur_drop = _motion_blur_drop(gray, k_lo, k_hi, cam_shifts)
        dwell_lo = _frame_index(max(b_s, b_e - 0.32), win_start, n)
        dwell_hi = _frame_index(min(win_end, b_e + 0.08), win_start, n)
        dwell = _contact_dwell_ms(head_resid, dwell_lo, dwell_hi, dwell_thr)
        torso = _region_change(
            gray, k_lo, k_hi, TORSO_BOX, _cumulative_shift(cam_shifts, k_lo, k_hi)
        )
        recoil = _recoil_score(gray, k_hi, cam_shifts)
        impact = _envelope_prominence(env, centers_abs, b_e)
        out[sid] = BeatPhysicalFacts(
            beat_index=idx,
            start=round(orig_s, 3),
            end=round(orig_e, 3),
            peak_motion_speed=round(peak, 2),
            motion_blur_drop=round(blur_drop, 2),
            contact_dwell_ms=int(dwell),
            torso_turn_score=round(torso, 2),
            target_recoil_score=round(recoil, 2),
            impact_transient_db=round(impact, 2),
            suggested_power_level=suggest_power_level(
                peak_motion_speed=peak,
                contact_dwell_ms=dwell,
                torso_turn_score=torso,
                target_recoil_score=recoil,
                impact_transient_db=impact,
            ),
        )
    return out


def load_round_facts(cache_round_dir: Path) -> RoundPhysicalFacts | None:
    """读取 cache/<slug>/round_XX/facts/facts.json（不存在则返回 None）。"""
    p = cache_round_dir / "facts" / "facts.json"
    if not p.exists():
        return None
    return RoundPhysicalFacts.model_validate_json(p.read_text(encoding="utf-8"))


_HUD_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "bottom_right": (0.68, 0.80, 0.98, 0.96),
    "bottom_left": (0.02, 0.80, 0.32, 0.96),
    "top_right": (0.68, 0.04, 0.98, 0.20),
    "top_left": (0.02, 0.04, 0.32, 0.20),
}


def detect_hud_overlays(
    video: Path,
    start: float,
    end: float,
    *,
    time_offset: float = 0.0,
    region: str = "bottom_right",
    fps: float = 1.0,
) -> list[HudOverlayEvent]:
    """纯离线转播角落 HUD/统计卡片检测（ffmpeg 灰度 ROI 解码 + NumPy 梯度能量阶跃检测）。"""
    if region not in _HUD_REGIONS:
        raise ValueError(f"不支持的 HUD 区域: {region!r}，可选 {sorted(_HUD_REGIONS)}")
    dur = max(0.0, end - start)
    if dur < 3.0 or fps <= 0 or not Path(video).exists():
        return []

    x0, y0, x1, y1 = _HUD_REGIONS[region]
    roi_w, roi_h = 192, 108
    clip_start = max(0.0, start - time_offset)
    crop_expr = f"crop=iw*{x1 - x0:.4f}:ih*{y1 - y0:.4f}:iw*{x0:.4f}:ih*{y0:.4f}"
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{clip_start:.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(video),
        "-vf", f"fps={fps:.4f},{crop_expr},scale={roi_w}:{roi_h}",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fb = roi_w * roi_h
    n_frames = len(raw) // fb
    if n_frames < 3:
        return []

    frames = np.frombuffer(raw[: n_frames * fb], dtype=np.uint8).reshape(n_frames, roi_h, roi_w).astype(np.float32)
    gx = np.abs(np.diff(frames, axis=2))
    gy = np.abs(np.diff(frames, axis=1))
    # 综合平均梯度能量与高对比边缘占比（文字/矩形色条同时拉高两项）
    mean_grad = 0.5 * (gx.mean(axis=(1, 2)) + gy.mean(axis=(1, 2)))
    sharp_ratio = 0.5 * ((gx > 18.0).mean(axis=(1, 2)) + (gy > 18.0).mean(axis=(1, 2))) * 100.0
    energies = mean_grad + 0.5 * sharp_ratio

    med = float(np.median(energies))
    mad = float(np.median(np.abs(energies - med)))
    sigma = max(1.4826 * mad, 0.5)
    threshold = max(med + 2.5 * sigma, med * 1.35, 4.0)

    active = energies > threshold
    # 桥接最多 1 帧单点抖动，避免字幕闪烁导致区间断裂
    bridged = active.copy()
    for k in range(1, n_frames - 1):
        if not bridged[k] and bridged[k - 1] and bridged[k + 1]:
            bridged[k] = True

    events: list[HudOverlayEvent] = []
    i = 0
    while i < n_frames:
        if not bridged[i]:
            i += 1
            continue
        j = i
        while j + 1 < n_frames and bridged[j + 1]:
            j += 1
        ev_start = start + i / fps
        ev_end = min(end, start + (j + 1) / fps)
        if ev_end - ev_start >= 3.0:
            seg_mean = float(energies[i : j + 1].mean())
            conf = round(min(1.0, max(0.5, (seg_mean - med) / max(med, 8.0))), 3)
            events.append(
                HudOverlayEvent(
                    region=region,
                    start=round(ev_start, 2),
                    end=round(ev_end, 2),
                    confidence=conf,
                )
            )
        i = j + 1
    return events
