"""ffmpeg / 图像相关的底层工具。"""

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CJK_FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
]


@lru_cache(maxsize=1)
def cjk_font() -> str:
    for p in CJK_FONT_CANDIDATES:
        if Path(p).exists():
            return p
    if shutil.which("fc-list"):
        out = subprocess.run(["fc-list", ":lang=zh", "file"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            path = line.split(":")[0].strip()
            if path:
                return path
    raise RuntimeError("找不到中文字体，请安装 fonts-wqy-zenhei 或 fonts-noto-cjk")


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"命令失败: {' '.join(cmd)}\n{proc.stderr[-2000:]}")


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


@dataclass
class Frame:
    """一帧图像。前两个字段保持 `(t, image)` 位置顺序不变（向后兼容）。

    `t` 为真实源帧时间戳（秒）；`pts` / `source_ms` 来自 ffmpeg `showinfo` 的真实 PTS；
    `alias` 仅在需要（如证据清单 F001）时填写，`contact_sheets` 会自动渲染到角标。
    """

    t: float
    image: Image.Image
    pts: int | None = None
    source_ms: int | None = None
    alias: str | None = None


_PTS_RE = re.compile(r"\bpts:\s*(-?\d+)")
_PTS_TIME_RE = re.compile(r"\bpts_time:\s*(-?[0-9.]+)")


@lru_cache(maxsize=64)
def _stream_start_seconds(video: str) -> float:
    """容器视频流起点秒数（非零 start_time 的源需要它把切片时间换算到容器时间轴）。"""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=start_time", "-of", "json", video,
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            return 0.0
        streams = (json.loads(proc.stdout or "{}") or {}).get("streams") or []
        return float(streams[0].get("start_time") or 0.0) if streams else 0.0
    except (OSError, ValueError, json.JSONDecodeError):  # pragma: no cover - 异常输入
        return 0.0


def parse_showinfo(stderr: str) -> list[tuple[int | None, float | None]]:
    """从 ffmpeg stderr 解析 `[Parsed_showinfo_*]` 行的真实 `(pts, pts_time)`。"""
    out: list[tuple[int | None, float | None]] = []
    for line in stderr.splitlines():
        if "Parsed_showinfo" not in line or " n:" not in line:
            continue
        m_pts = _PTS_RE.search(line)
        m_t = _PTS_TIME_RE.search(line)
        if m_pts is None and m_t is None:
            continue
        out.append((int(m_pts.group(1)) if m_pts else None, float(m_t.group(1)) if m_t else None))
    return out


def extract_frames(video: Path, start: float, end: float, fps: float, width: int) -> list[Frame]:
    """按真实源帧 PTS 抽帧（半开区间 `[start, end)`，单位秒）。

    使用 `-copyts` + `select` + `showinfo` + `-fps_mode passthrough`：
    返回的 `Frame.t` 是真实源帧时间戳，不再用 `start + i / fps` 推算，
    因此 VFR / 非整数帧率比下不会累积漂移；源帧率不足时不复制假帧（只返回真实帧）。
    签名保持向后兼容。
    """
    if end <= start or fps <= 0:
        return []
    origin = _stream_start_seconds(str(video))
    step = max(0.0, (1.0 / fps) - 0.002)
    select = (
        f"gte(t,{start + origin:.6f})*lt(t,{end + origin:.6f})*"
        f"(isnan(prev_selected_t)+gte(t-prev_selected_t,{step:.6f}))"
    )
    tmp = Path(tempfile.mkdtemp(prefix="frames_"))
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-v", "info",
                "-copyts", "-ss", f"{start:.6f}", "-to", f"{end:.6f}", "-i", str(video),
                "-an", "-sn",
                "-vf", f"select='{select}',scale={int(width)}:-2,showinfo",
                "-fps_mode", "passthrough",
                "-q:v", "4", str(tmp / "%06d.jpg"),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"命令失败: ffmpeg 抽帧 {video}\n{proc.stderr[-2000:]}")
        files = sorted(tmp.glob("*.jpg"))
        info = parse_showinfo(proc.stderr)
        frames: list[Frame] = []
        for i, p in enumerate(files):
            img = Image.open(p)
            img.load()
            pts, pts_time = info[i] if i < len(info) else (None, None)
            t = pts_time - origin if pts_time is not None else start + i / fps
            frames.append(Frame(t=round(t, 6), image=img, pts=pts, source_ms=int(round(t * 1000))))
        return frames
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def contact_sheets(frames: list[Frame], cols: int, rows: int, label_fmt: str = "{:.1f}s") -> list[tuple[Image.Image, float, float]]:
    """把帧拼成带时间戳的网格图，返回 (图, 起始时间, 结束时间)。"""
    if not frames:
        return []
    w, h = frames[0].image.size
    font = ImageFont.load_default(size=max(14, h // 9))
    per = cols * rows
    sheets = []
    for k in range(0, len(frames), per):
        chunk = frames[k:k + per]
        sheet = Image.new("RGB", (cols * w, rows * h), "black")
        draw = ImageDraw.Draw(sheet)
        for i, fr in enumerate(chunk):
            x, y = (i % cols) * w, (i // cols) * h
            sheet.paste(fr.image.resize((w, h)), (x, y))
            label = label_fmt.format(fr.t)
            if fr.alias:
                label = f"{fr.alias} {label}"
            box = draw.textbbox((x + 4, y + 4), label, font=font)
            draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill="black")
            draw.text((x + 4, y + 4), label, fill="yellow", font=font)
        sheets.append((sheet, chunk[0].t, chunk[-1].t))
    return sheets


def audio_energy(video: Path, hop: float = 0.5, sr: int = 8000) -> np.ndarray:
    """每 hop 秒一个 RMS 值（dB）。观众欢呼、解说激动处通常对应重击。"""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    n = int(sr * hop)
    frames = pcm[: len(pcm) // n * n].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-10)
    return 20 * np.log10(rms)


def loud_peaks(energy: np.ndarray, start: float, end: float, hop: float = 0.5, top: int = 8) -> list[float]:
    """区间内相对本区间中位数最响的若干时间点（彼此间隔 ≥4 秒）。"""
    a, b = int(start / hop), int(end / hop)
    seg = energy[a:b]
    if len(seg) == 0:
        return []
    order = np.argsort(seg - np.median(seg))[::-1]
    picked: list[float] = []
    for i in order:
        t = (a + i) * hop
        if all(abs(t - p) >= 4 for p in picked):
            picked.append(t)
        if len(picked) >= top:
            break
    return sorted(picked)
