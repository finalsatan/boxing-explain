"""解说与视频画面对齐校验模块（Alignment Gate）。

在渲染前和审核期自动拦截以下高发“音画对不上”问题：
1. 精讲区间过长/过短、或 key_time 落在前半段导致慢放结束后定格帧“倒退回跳”；
2. 伴随解说抢跑剧透（例如距离铃响还有十几秒就提前念“铃声一响/回合结束”）；
3. 伴随解说时间乱序或落入精讲区间内；
4. 精讲源片段内部包含突兀切机位（通过低分帧像素差自动检测）；
5. 自动从成片抽取带烧录字幕的“字幕+画面”对照总览图（Sync Sheet），供逐帧目检。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from .schemas import RoundAnalysis

_BELL_SPOILER_RE = re.compile(r"(铃声|铃响|钟声|钟响|回合结束|结束了|打完了|冲着角台笑)")


def check_analysis_alignment(
    analysis: RoundAnalysis,
    *,
    est_cps: float = 4.5,
) -> list[str]:
    """对 RoundAnalysis 执行静态音画对齐与节奏红线检查，返回问题列表（空列表表示通过）。"""
    issues: list[str] = []
    enabled_moments = [m for m in analysis.moments if m.enabled]

    for idx, m in enumerate(enabled_moments, 1):
        dur = m.end - m.start
        if dur < 1.0:
            issues.append(f"精讲 {idx}「{m.title}」时长仅 {dur:.2f}s（< 1.0s），过短难以看清完整动作")
        elif dur > 6.5:
            issues.append(f"精讲 {idx}「{m.title}」时长 {dur:.2f}s（> 6.5s），容易包含静止前摇或切机位")

        if not (m.start <= m.key_time <= m.end):
            issues.append(
                f"精讲 {idx}「{m.title}」定格点 key_time={m.key_time:.2f}s 超出片段区间 [{m.start:.2f}, {m.end:.2f}]"
            )
        elif dur > 0:
            rel_pos = (m.key_time - m.start) / dur
            if rel_pos < 0.45:
                issues.append(
                    f"精讲 {idx}「{m.title}」定格点相对位置仅 {rel_pos:.0%}（< 45%），"
                    f"慢放播完后画面会倒退回跳，容易与尾句解说错位"
                )

    prev_t = -1.0
    for idx, line in enumerate(analysis.commentary, 1):
        if line.start < prev_t:
            issues.append(f"伴随解说 {idx} 起播时间 {line.start:.1f}s 早于上一条 {prev_t:.1f}s")
        prev_t = line.start

        if line.start < analysis.start or line.start > analysis.end:
            issues.append(
                f"伴随解说 {idx} 起播时间 {line.start:.1f}s 超出回合范围 [{analysis.start:.1f}, {analysis.end:.1f}]"
            )

        for m_idx, m in enumerate(enabled_moments, 1):
            if m.start <= line.start <= m.end:
                issues.append(
                    f"伴随解说 {idx}（{line.start:.1f}s）落入精讲 {m_idx} 区间 [{m.start:.1f}, {m.end:.1f}] 内"
                )

        if _BELL_SPOILER_RE.search(line.text):
            est_dur = max(2.0, len(re.sub(r"\s+", "", line.text)) / max(1.0, est_cps))
            est_end = line.start + est_dur
            rem_after_end = analysis.end - est_end
            if rem_after_end > 8.0 or (analysis.end - line.start) > 22.0:
                issues.append(
                    f"伴随解说 {idx}（{line.start:.1f}s，距回合结束还有 {analysis.end - line.start:.1f}s）"
                    f"疑似提前剧透终场画面：「{line.text[:24]}...」"
                )

    return issues


def detect_scene_cuts(
    video: Path,
    start: float,
    end: float,
    *,
    fps: int = 6,
    threshold: float = 0.28,
) -> list[float]:
    """检测视频 [start, end] 区间内的突兀切机位，返回切机位时间戳列表（秒）。"""
    dur = max(0.0, end - start)
    if dur <= 0.3 or not video.exists():
        return []

    w, h = 96, 54
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, start):.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(video),
        "-vf", f"fps={fps},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = w * h * 3
    n_frames = len(raw) // frame_bytes
    if n_frames < 2:
        return []

    frames = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, h, w, 3).astype(np.float32) / 255.0
    diffs = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2, 3))
    cuts: list[float] = []
    for i, d in enumerate(diffs, 1):
        if float(d) >= threshold:
            cuts.append(round(start + i / fps, 2))
    return cuts


def build_sync_sheets(
    parts_dir: Path,
    out_dir: Path,
    *,
    step_seconds: float = 2.5,
) -> list[Path]:
    """为每个精讲分段生成带真实字幕的 3x4 对照总览图（Sync Sheet），供逐帧核对音画同步。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets: list[Path] = []
    if not parts_dir.exists():
        return sheets

    for pt in sorted(parts_dir.glob("*_breakdown_*.mp4")):
        sheet = out_dir / f"sync_{pt.stem}.jpg"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(pt),
                "-vf", f"fps=1/{step_seconds:.2f},scale=640:360,tile=3x4",
                "-frames:v", "1",
                str(sheet),
            ],
            check=True,
        )
        if sheet.exists():
            sheets.append(sheet)
    return sheets
