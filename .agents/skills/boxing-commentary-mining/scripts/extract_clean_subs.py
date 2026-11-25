#!/usr/bin/env python3
"""清洗 YouTube VTT 滚动字幕并按时间窗输出带时间戳的干净台词。"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

_TS = re.compile(r"(\d+):(\d\d):(\d\d)[.,](\d+)|(\d+):(\d\d)[.,](\d+)")
_TAG = re.compile(r"<[^>]+>")


def _sec(s: str) -> float:
    m = _TS.search(s)
    if not m:
        raise ValueError(f"无法解析时间戳: {s}")
    if m.group(1):
        h, mi, se, ms = m.group(1, 2, 3, 4)
    else:
        h, (mi, se, ms) = "0", m.group(5, 6, 7)
    return int(h) * 3600 + int(mi) * 60 + int(se) + int(ms) / (10 ** len(ms))


def extract_clean_cues(vtt_path: Path) -> list[tuple[float, float, str]]:
    lines = vtt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    raw: list[tuple[float, float, list[str]]] = []
    i = 0
    while i < len(lines):
        if "-->" in lines[i]:
            a, b = lines[i].split("-->", 1)
            t0, t1 = _sec(a), _sec(b.split()[0])
            text_lines: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip():
                clean = _TAG.sub("", lines[i]).strip()
                if clean:
                    text_lines.append(clean)
                i += 1
            if text_lines:
                raw.append((t0, t1, text_lines))
        i += 1

    # YouTube 自动字幕常为两行滚动：第 1 行是上一条旧文本，最后一行才是新增内容
    out: list[tuple[float, float, str]] = []
    prev_line = ""
    for t0, t1, text_lines in raw:
        candidate = text_lines[-1]
        if candidate == prev_line:
            continue
        if prev_line and candidate.startswith(prev_line):
            candidate = candidate[len(prev_line):].strip()
        if candidate:
            out.append((t0, t1, candidate))
            prev_line = text_lines[-1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="清洗并截取 VTT 字幕时间窗")
    ap.add_argument("vtt", type=Path, help="VTT 字幕文件路径")
    ap.add_argument("--start", type=float, default=0.0, help="起始秒数")
    ap.add_argument("--end", type=float, default=1e9, help="结束秒数")
    args = ap.parse_args()

    for t0, _t1, text in extract_clean_cues(args.vtt):
        if args.start <= t0 <= args.end:
            print(f"[{t0:6.1f}s] {text}")


if __name__ == "__main__":
    main()
