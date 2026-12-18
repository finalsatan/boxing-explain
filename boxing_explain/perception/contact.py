"""M6：命中与打击目标判定（腕到对手关键点距离 + 头部受迫后仰 + 100-2500Hz 击打声）。

保守原则：信息不足时一律标 `outcome="unknown"`，宁可保守绝不编造「打中」。
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from ..schemas import PunchEvent
from .pose import (
    HALPE_HEAD,
    HALPE_L_EAR,
    HALPE_L_EYE,
    HALPE_L_HIP,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_NECK,
    HALPE_NOSE,
    HALPE_R_EAR,
    HALPE_R_EYE,
    HALPE_R_HIP,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
)

AUDIO_SR = 16000
_HEAD_INDICES = (HALPE_NOSE, HALPE_L_EYE, HALPE_R_EYE, HALPE_L_EAR, HALPE_R_EAR, HALPE_HEAD)


def _mean_valid_point(kp: np.ndarray, indices: Sequence[int], min_score: float = 0.25) -> np.ndarray | None:
    pts = [kp[i, :2] for i in indices if i < kp.shape[0] and kp[i, 2] >= min_score]
    if not pts:
        return None
    return np.mean(np.stack(pts, axis=0), axis=0)


def _extract_audio_pcm(video_path: Path, start_s: float, duration_s: float) -> np.ndarray:
    """用 ffmpeg 提取单声道 float32 PCM（16kHz）。失败时返回空数组。"""

    if not video_path.exists() or duration_s <= 0.05:
        return np.zeros((0,), dtype=np.float32)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_s):.3f}",
        "-t",
        f"{duration_s:.3f}",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SR),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=20)
    except Exception:  # noqa: BLE001
        return np.zeros((0,), dtype=np.float32)
    if res.returncode != 0 or not res.stdout:
        return np.zeros((0,), dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32)


def compute_impact_transient_db(
    pcm: np.ndarray,
    peak_offset_s: float,
    *,
    sr: int = AUDIO_SR,
    window_half_s: float = 0.08,
    bg_half_s: float = 0.60,
) -> float:
    """计算峰值时刻附近 100–2500 Hz 皮革击打频段相对局部底噪的瞬态突显度（dB）。"""

    if pcm.size < int(0.1 * sr):
        return 0.0
    c_idx = int(round(peak_offset_s * sr))
    lo_bg = max(0, c_idx - int(bg_half_s * sr))
    hi_bg = min(pcm.size, c_idx + int(bg_half_s * sr))
    seg = pcm[lo_bg:hi_bg]
    if seg.size < 256:
        return 0.0
    # 频域带通（100..2500 Hz）
    spec = np.fft.rfft(seg)
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    mask = (freqs >= 100.0) & (freqs <= 2500.0)
    bp = np.fft.irfft(spec * mask, n=seg.size)

    # 20ms 能量包络
    win = max(16, int(0.020 * sr))
    sq = bp * bp
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.sqrt(np.maximum(0.0, np.convolve(sq, kernel, mode="same")))

    c_local = c_idx - lo_bg
    w_half = int(window_half_s * sr)
    p0 = max(0, c_local - w_half)
    p1 = min(env.size, c_local + w_half)
    if p1 <= p0:
        return 0.0
    peak_rms = float(np.max(env[p0:p1]))
    bg_rms = float(np.percentile(env, 40))
    if peak_rms < 1e-4:
        return 0.0
    return float(min(35.0, max(0.0, 20.0 * np.log10(peak_rms / max(bg_rms, 1e-4)))))


def enrich_events_with_contact(
    events: list[PunchEvent],
    poses: np.ndarray,
    *,
    fps: float,
    start_ms: int = 0,
    audio_video_path: Path | None = None,
    time_offset_s: float = 0.0,
) -> list[PunchEvent]:
    """用空间距离 + 头部后仰 + 声学冲击三路信号补全每个事件的 target 与 outcome。"""

    arr = np.asarray(poses, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] == 0 or not events:
        return events

    t_len = arr.shape[0]
    fps_f = max(1.0, float(fps))
    frame_ms = 1000.0 / fps_f

    pcm = np.zeros((0,), dtype=np.float32)
    if audio_video_path is not None and audio_video_path.exists():
        round_dur_s = (t_len / fps_f) + 0.5
        pcm = _extract_audio_pcm(audio_video_path, max(0.0, start_ms / 1000.0 - time_offset_s), round_dur_s)

    for ev in events:
        # 顶架与虚晃不是出拳命中
        if ev.lead_subtype == "feint":
            ev.target = "unknown"
            ev.outcome = "missed"
            ev.confidence["outcome"] = 0.80
            continue

        slot = 0 if ev.actor == "boxer_A" else 1
        opp_slot = 1 - slot
        t_pk = int(round((ev.peak_ms - start_ms) / frame_ms))
        t_pk = max(0, min(t_len - 1, t_pk))

        wr_idx = HALPE_L_WRIST if ev.hand_side == "left" else HALPE_R_WRIST
        sh_idx = HALPE_L_SHOULDER if ev.hand_side == "left" else HALPE_R_SHOULDER
        self_kp = arr[t_pk, slot]
        opp_kp = arr[t_pk, opp_slot]

        if self_kp[wr_idx, 2] < 0.25:
            continue
        wr_pt = self_kp[wr_idx, :2]

        # 对手躯干尺度
        opp_scale = 60.0
        if opp_kp[HALPE_L_SHOULDER, 2] >= 0.25 and opp_kp[HALPE_R_SHOULDER, 2] >= 0.25:
            opp_scale = max(
                24.0,
                float(np.linalg.norm(opp_kp[HALPE_L_SHOULDER, :2] - opp_kp[HALPE_R_SHOULDER, :2])),
            )

        opp_head = _mean_valid_point(opp_kp, _HEAD_INDICES)
        opp_torso = _mean_valid_point(opp_kp, (HALPE_L_SHOULDER, HALPE_R_SHOULDER, HALPE_L_HIP, HALPE_R_HIP, HALPE_NECK))
        opp_guard_pts = [
            opp_kp[i, :2] for i in (HALPE_L_WRIST, HALPE_R_WRIST) if opp_kp[i, 2] >= 0.25
        ]

        d_head = float(np.linalg.norm(wr_pt - opp_head)) / opp_scale if opp_head is not None else 9.9
        d_torso = float(np.linalg.norm(wr_pt - opp_torso)) / opp_scale if opp_torso is not None else 9.9
        d_guard = (
            min(float(np.linalg.norm(wr_pt - gp)) for gp in opp_guard_pts) / opp_scale
            if opp_guard_pts
            else 9.9
        )

        # 目标区域
        target: Literal["head", "body", "guard", "unknown"] = "unknown"
        min_d = min(d_head, d_torso, d_guard)
        if min_d <= 1.35:
            if d_guard <= 0.55 and d_guard <= d_head + 0.12:
                target = "guard"
            elif d_head <= d_torso:
                target = "head"
            else:
                target = "body"
        elif opp_head is not None and opp_torso is not None:
            # 未触及，按出拳高度估计瞄准区
            target = "head" if abs(float(wr_pt[1] - opp_head[1])) <= abs(float(wr_pt[1] - opp_torso[1])) else "body"

        # 头部后仰速度（峰后 120ms 沿出拳方向）
        head_recoil = 0.0
        post_frames = max(2, int(round(0.12 * fps_f)))
        if opp_head is not None and self_kp[sh_idx, 2] >= 0.25:
            punch_dir = wr_pt - self_kp[sh_idx, :2]
            pn = float(np.linalg.norm(punch_dir))
            if pn > 5.0:
                punch_u = punch_dir / pn
                t_after = min(t_len - 1, t_pk + post_frames)
                opp_head_after = _mean_valid_point(arr[t_after, opp_slot], _HEAD_INDICES)
                if opp_head_after is not None:
                    head_recoil = max(
                        0.0,
                        float(np.dot(opp_head_after - opp_head, punch_u)) / opp_scale,
                    )

        # 声学冲击
        impact_db = 0.0
        if pcm.size > 0:
            offset_s = (ev.peak_ms - start_ms) / 1000.0
            impact_db = compute_impact_transient_db(pcm, offset_s)

        ev.features["min_dist_head"] = round(d_head, 3)
        ev.features["min_dist_torso"] = round(d_torso, 3)
        ev.features["min_dist_guard"] = round(d_guard, 3)
        ev.features["head_recoil"] = round(head_recoil, 3)
        ev.features["impact_transient_db"] = round(impact_db, 2)

        # 顶架接触在拳套/胸口，按 blocked（贴架阻断）而非 landed
        if ev.lead_subtype == "post":
            ev.target = "guard" if d_guard <= 0.9 else target
            ev.outcome = "blocked" if min_d <= 0.95 else "missed"
            ev.confidence["outcome"] = 0.72
            continue

        # 保守结果判定：有原声时三路印证；静音/解说盖声视频允许基于清晰视觉距离+头部显著受迫后仰判定 landed
        outcome: Literal["landed", "blocked", "missed", "unknown"] = "unknown"
        out_conf = 0.35
        audio_available = pcm.size > 0 and impact_db > 0.5

        if min_d > 1.55 and opp_head is not None:
            outcome = "missed"
            out_conf = 0.78
        elif d_guard <= 0.48 and head_recoil < 0.14:
            outcome = "blocked"
            out_conf = 0.72
        elif (d_head <= 0.72 or d_torso <= 0.68) and (
            (head_recoil >= 0.16 and (audio_available or ev.visibility == "clear"))
            or (audio_available and impact_db >= 7.5)
        ):
            if ev.visibility == "clear" or head_recoil >= 0.26:
                outcome = "landed"
                out_conf = min(0.90, 0.65 + 0.45 * head_recoil + 0.015 * impact_db)
            else:
                outcome = "unknown"
                out_conf = 0.45
        elif not audio_available and ev.visibility == "clear" and d_head <= 0.88 and head_recoil >= 0.22:
            outcome = "landed"
            out_conf = min(0.86, 0.62 + 0.40 * head_recoil)
        elif min_d <= 0.85:
            outcome = "blocked" if target == "guard" else "unknown"
            out_conf = 0.50

        ev.target = target
        ev.outcome = outcome
        ev.confidence["outcome"] = round(out_conf, 3)

    return events
