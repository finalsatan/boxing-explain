"""用 yt-dlp 下载视频、元数据和字幕，并解析字幕。"""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    text: str


def download(
    url: str,
    workdir: Path,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    max_height: int = 1080,
) -> dict:
    """下载到 workdir，返回 info 字典。已下载过则直接读缓存。"""
    import yt_dlp

    workdir.mkdir(parents=True, exist_ok=True)
    info_path = workdir / "info.json"
    video_path = workdir / "video.mp4"
    if info_path.exists() and video_path.exists():
        return json.loads(info_path.read_text(encoding="utf-8"))

    opts = {
        "format": (
            f"bv*[height<={max_height}][vcodec^=avc]+ba[ext=m4a]/"
            f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
            f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b"
        ),
        "merge_output_format": "mp4",
        "outtmpl": {"default": str(workdir / "video.%(ext)s"), "subtitle": str(workdir / "subs")},
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "en-orig", "zh-Hans", "zh"],
        "subtitlesformat": "vtt",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    if cookies:
        opts["cookiefile"] = cookies
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)

    keep = {k: info.get(k) for k in ("id", "title", "description", "duration", "uploader", "chapters", "webpage_url")}
    info_path.write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
    return keep


_TS = re.compile(r"(\d+):(\d\d):(\d\d)[.,](\d+)|(\d+):(\d\d)[.,](\d+)")


def _sec(s: str) -> float:
    m = _TS.search(s)
    if not m:
        raise ValueError(s)
    if m.group(1):
        h, mi, se, ms = m.group(1, 2, 3, 4)
    else:
        h, (mi, se, ms) = "0", m.group(5, 6, 7)
    return int(h) * 3600 + int(mi) * 60 + int(se) + int(ms) / 10 ** len(ms)


def load_subtitles(workdir: Path) -> list[Cue]:
    """读取 workdir 下的 VTT 字幕（优先人工字幕），去掉自动字幕的滚动重复。"""
    files = sorted(workdir.glob("subs*.vtt"), key=lambda p: ("orig" in p.name, p.name))
    if not files:
        return []
    cues: list[Cue] = []
    lines = files[0].read_text(encoding="utf-8", errors="ignore").splitlines()
    i = 0
    while i < len(lines):
        if "-->" in lines[i]:
            a, b = lines[i].split("-->")
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip():
                text_lines.append(re.sub(r"<[^>]+>", "", lines[i]).strip())
                i += 1
            text = " ".join(t for t in text_lines if t)
            if text:
                cues.append(Cue(_sec(a), _sec(b.split()[0]), text))
        i += 1

    # YouTube 自动字幕每条会重复上一条的内容，只保留新增部分
    deduped: list[Cue] = []
    for c in cues:
        if deduped and c.text.startswith(deduped[-1].text):
            c = Cue(c.start, c.end, c.text[len(deduped[-1].text):].strip())
        if c.text and (not deduped or c.text != deduped[-1].text):
            deduped.append(c)
    return deduped


def transcript_window(cues: list[Cue], start: float, end: float, max_chars: int = 6000) -> str:
    """取 [start, end] 内的字幕，每行带时间戳。"""
    out = [f"[{c.start:.0f}s] {c.text}" for c in cues if c.end >= start and c.start <= end]
    text = "\n".join(out)
    return text[:max_chars]
