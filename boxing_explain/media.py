"""ffmpeg / 图像相关的底层工具。"""

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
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
    t: float
    image: Image.Image


def extract_frames(video: Path, start: float, end: float, fps: float, width: int) -> list[Frame]:
    """按固定帧率抽帧。返回帧及其在原视频中的时间。"""
    tmp = Path(tempfile.mkdtemp(prefix="frames_"))
    try:
        run([
            "ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
            "-i", str(video), "-vf", f"fps={fps},scale={width}:-2",
            "-q:v", "4", str(tmp / "%06d.jpg"),
        ])
        frames = []
        for i, p in enumerate(sorted(tmp.glob("*.jpg"))):
            img = Image.open(p)
            img.load()
            frames.append(Frame(t=start + i / fps, image=img))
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
