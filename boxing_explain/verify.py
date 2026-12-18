"""解说与视频画面对齐校验模块（Alignment Gate）。

在渲染前和审核期自动拦截以下高发“音画对不上”问题：
1. 精讲区间过长/过短、或 key_time 落在前半段导致慢放结束后定格帧“倒退回跳”；
2. 伴随解说抢跑剧透（例如距离铃响还有十几秒就提前念“铃声一响/回合结束”）；
3. 伴随解说时间乱序或落入精讲区间内；
4. 精讲源片段内部包含突兀切机位（通过低分帧像素差自动检测）；
5. 自动从成片抽取带烧录字幕的“字幕+画面”对照总览图（Sync Sheet），供逐帧目检。
"""

from __future__ import annotations

import io
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .evidence import EditMap, EvidenceManifest, load_edit_map, load_evidence_manifest, sha256_file
from .artifacts import model_fingerprint, render_work_dir
from .quality import MAX_CPS_DEVIATION
from .schemas import AuditReport, NarrationManifest, RoundAnalysis, TimelinePlan

_BELL_SPOILER_RE = re.compile(r"(铃声|铃响|钟声|钟响|回合结束|结束了|打完了|冲着角台笑)")
_EVIDENCE_MANIFEST_REF_RE = re.compile(r"^manifest:([0-9a-f]{8,64}):([^@]*)@(-?\d+)-(-?\d+)ms$")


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
        elif dur > 0 and not m.beats:
            rel_pos = (m.key_time - m.start) / dur
            if rel_pos < 0.45:
                issues.append(
                    f"精讲 {idx}「{m.title}」定格点相对位置仅 {rel_pos:.0%}（< 45%），"
                    f"慢放播完后画面会倒退回跳，容易与尾句解说错位"
                )

        if m.beats:
            prev_beat_t = m.start - 0.5
            for b_idx, b in enumerate(m.beats, 1):
                if not b.text.strip():
                    issues.append(f"精讲 {idx} 节拍 {b_idx} 解说词为空")
                if not (m.start - 0.5 <= b.start <= m.end + 0.5):
                    issues.append(
                        f"精讲 {idx} 节拍 {b_idx} 起点 {b.start:.2f}s 超出片段区间 [{m.start:.2f}, {m.end:.2f}]"
                    )
                if b.mode in ("slow", "normal", "step"):
                    min_span = 0.035 if b.mode == "step" else 0.05
                    if b.end is None or b.end <= b.start + min_span:
                        issues.append(
                            f"精讲 {idx} 节拍 {b_idx}（{b.mode}）缺少有效终点 end（需 > start + {min_span:.2f}s）"
                        )
                    elif b.end > m.end + 0.5:
                        issues.append(
                            f"精讲 {idx} 节拍 {b_idx} 终点 {b.end:.2f}s 超出片段终点 {m.end:.2f}s"
                        )
                if b.mode != "normal" and not (b.mode == "freeze" and b.show_teaching_point) and b.start < prev_beat_t - 0.05:
                    issues.append(
                        f"精讲 {idx} 节拍 {b_idx} 起点 {b.start:.2f}s 早于前一拍 {prev_beat_t:.2f}s（非原速回看/总结定格拍不应倒退）"
                    )
                if b.mode != "normal":
                    prev_beat_t = b.end if (b.end is not None and b.end > b.start) else b.start

    eff_start = analysis.effective_live_start()
    if analysis.pre_round_start is not None and not (0.0 <= analysis.pre_round_start < analysis.start):
        issues.append(
            f"赛前起点 pre_round_start={analysis.pre_round_start:.2f}s 非法（需满足 0 <= pre_round_start < start={analysis.start:.2f}s）"
        )

    prev_t = -1.0
    for idx, line in enumerate(analysis.commentary, 1):
        if line.start < prev_t:
            issues.append(f"伴随解说 {idx} 起播时间 {line.start:.1f}s 早于上一条 {prev_t:.1f}s")
        prev_t = line.start

        if line.start < eff_start or line.start > analysis.end:
            issues.append(
                f"伴随解说 {idx} 起播时间 {line.start:.1f}s 超出回合范围 [{eff_start:.1f}, {analysis.end:.1f}]"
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
                "-vf", f"fps=1/{step_seconds:.2f},scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,tile=3x4",
                "-strict", "unofficial",
                "-frames:v", "1",
                str(sheet),
            ],
            check=True,
        )
        if sheet.exists():
            sheets.append(sheet)
    return sheets


def build_live_sync_sheets(
    parts_dir: Path,
    out_dir: Path,
    timeline: TimelinePlan,
    *,
    analysis: RoundAnalysis | None = None,
) -> list[Path]:
    """为原速伴随解说生成音画对照总览图 sync_live_commentary.jpg（每条解说抽 1 帧并叠加顶部标签）。"""
    if not parts_dir.exists() or not timeline.live_segments:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    fallback_live = sorted(parts_dir.glob("*_live.mp4"))
    tile_w, tile_h = 640, 360
    tiles: list[Image.Image] = []

    try:
        font = ImageFont.load_default(size=18)
    except TypeError:
        font = ImageFont.load_default()

    for idx, seg in enumerate(timeline.live_segments):
        matches = sorted(parts_dir.glob(f"*{seg.seg_index:02d}a_live.mp4"))
        if matches:
            part_mp4 = matches[0]
        elif idx < len(fallback_live):
            part_mp4 = fallback_live[idx]
        else:
            continue

        for sc in seg.scheduled:
            sample_t = max(0.0, sc.rel_start + min(1.0, sc.duration * 0.35))
            proc = subprocess.run(
                [
                    "ffmpeg", "-v", "error",
                    "-ss", f"{sample_t:.3f}",
                    "-i", str(part_mp4),
                    "-frames:v", "1",
                    "-vf", f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2",
                    "-f", "image2pipe", "-vcodec", "png", "-",
                ],
                capture_output=True,
            )
            if proc.returncode != 0 or not proc.stdout:
                continue
            tile = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
            draw = ImageDraw.Draw(tile)
            label = f"{sc.key} @ {sc.orig_start:.1f}s"
            draw.rectangle((0, 0, tile_w, 30), fill=(12, 16, 24))
            draw.text((10, 5), label, fill=(248, 224, 92), font=font)
            tiles.append(tile)

    if not tiles:
        return []

    cols = min(3, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (14, 16, 20))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * tile_w, r * tile_h))

    out_path = out_dir / "sync_live_commentary.jpg"
    sheet.save(out_path, quality=88)
    return [out_path]


def check_scene_cuts_for_analysis(
    video: Path,
    analysis: RoundAnalysis,
    *,
    time_offset: float = 0.0,
    fps: int = 6,
    threshold: float = 0.28,
) -> list[str]:
    """渲染前门禁：检查所有启用精讲区间内是否包含突兀切机位。"""
    issues: list[str] = []
    if not video.exists():
        return issues
    for idx, m in enumerate((m for m in analysis.moments if m.enabled), 1):
        s = max(0.0, m.start - time_offset)
        e = max(s, m.end - time_offset)
        cuts = detect_scene_cuts(video, s, e, fps=fps, threshold=threshold)
        if cuts:
            orig_cuts = [round(c + time_offset, 2) for c in cuts]
            issues.append(
                f"精讲 {idx}「{m.title}」区间 [{m.start:.2f}s, {m.end:.2f}s] 内检测到疑似切机位：{orig_cuts}"
            )
    return issues


def _ffprobe_json(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def _audio_rms_db(path: Path, hop: float = 1.0, sr: int = 8000) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(sr * hop)
    if len(pcm) < n:
        return np.array([], dtype=np.float32)
    frames = pcm[: len(pcm) // n * n].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-10)
    return 20.0 * np.log10(rms)


def audit_round_video(
    video_path: Path,
    cache_round_dir: Path,
    analysis: RoundAnalysis | None = None,
    *,
    manifest: NarrationManifest | None = None,
    extract_frames: bool = True,
) -> AuditReport:
    """结构化成片质量审计：输出 AuditReport 并落盘 cache_round_dir/audit_report.json。"""
    from .fact_extractor import load_round_facts
    from .linter import lint_analysis

    info = _ffprobe_json(video_path)
    fmt = info["format"]
    v_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    total_dur = float(fmt["duration"])
    size_mb = round(int(fmt["size"]) / (1024 * 1024), 2)
    layout = "vertical" if height > width else "landscape"
    work_dir = render_work_dir(cache_round_dir, layout)
    work_dir.mkdir(parents=True, exist_ok=True)
    video_hash = sha256_file(video_path)
    analysis_hash = model_fingerprint(analysis) if analysis else ""

    warnings: list[str] = []
    needs_human_listen: list[str] = []
    needs_human_visual: list[str] = []
    audit_frames: list[str] = []

    if min(width, height) < 720:
        warnings.append(f"输出分辨率偏低: {width}x{height}")

    parts_dir = work_dir / "parts"
    # 旧缓存仅供辅助排查；禁止据此宣布成片通过。
    if not parts_dir.exists():
        parts_dir = cache_round_dir / "parts"
        warnings.append("缺少按画幅绑定的渲染记录：旧 parts 缓存不能证明当前成片")
    parts = sorted(parts_dir.glob("*.mp4")) if parts_dir.exists() else []
    record_path = work_dir / "render_manifest.json"
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("video_sha256") != video_hash or record.get("analysis_sha256") != analysis_hash:
            warnings.append("成片或脚本与渲染记录指纹不一致，审核上下文已过期")
            parts = []
        if record.get("parts") != {p.name: sha256_file(p) for p in parts}:
            warnings.append("分段与当前成片的渲染记录不一致，禁止使用这些分段验收")
            parts = []
    else:
        warnings.append("缺少 render_manifest.json，无法确认分段与最终视频对应")
        parts = []
    if not parts:
        warnings.append("没有可用于验收当前成片的有效分段")
    audit_dir = work_dir / "audit_frames"
    if extract_frames:
        audit_dir.mkdir(parents=True, exist_ok=True)
        for old in audit_dir.glob("*.jpg"):
            old.unlink()

    parts_sum = 0.0
    compatible_parts = True
    for idx, pt in enumerate(parts, 1):
        p_info = _ffprobe_json(pt)
        pv = next((s for s in p_info["streams"] if s["codec_type"] == "video"), {})
        if (pv.get("width"), pv.get("height")) != (width, height):
            warnings.append(f"{pt.name} 画幅与成片不一致；跳过混用缓存")
            compatible_parts = False
            continue
        d = float(p_info["format"]["duration"])
        parts_sum += d
        rms = _audio_rms_db(pt, hop=1.0)
        if "_live" in pt.name and len(rms) >= 8:
            mid = len(rms) // 2
            first_loud = int(np.sum(rms[:mid] > -26.0))
            second_loud = int(np.sum(rms[mid:] > -26.0))
            if first_loud >= 4 and second_loud == 0 and d >= 25.0:
                warnings.append(f"{pt.name} 后半段无明显解说发声（前 {first_loud}s / 后 0s），疑似 adelay 叠话偏移")

        if extract_frames:
            sample_t = min(max(0.5, d * 0.5), max(0.2, d - 0.5))
            out_jpg = audit_dir / f"{idx:02d}_{pt.stem}.jpg"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{parts_sum - d + sample_t:.2f}", "-i", str(video_path), "-frames:v", "1", str(out_jpg)],
                check=True,
            )
            if out_jpg.exists():
                audit_frames.append(str(out_jpg))

    if parts and abs(parts_sum - total_dur) > 0.35:
        warnings.append(f"成片总时长 ({total_dur:.2f}s) 与分段累加 ({parts_sum:.2f}s) 偏差超过 0.35s")

    # 检查 manifest 中的语速、尾音与 ASR 异常
    if manifest is not None:
        cps_vals = [it.cps for it in manifest.items.values() if it.cps > 0]
        med_cps = float(np.median(cps_vals)) if cps_vals else 0.0
        for key, it in manifest.items.items():
            if it.tail_db is not None and it.tail_db > -22.0:
                warnings.append(f"配音 {key} 末尾 80ms 能量 {it.tail_db:.1f} dB > -22 dB，疑似吞尾字")
                needs_human_listen.append(key)
            max_cps_dev = MAX_CPS_DEVIATION
            if med_cps > 0 and it.cps > 0 and abs(it.cps - med_cps) / med_cps > max_cps_dev:
                warnings.append(f"配音 {key} 语速 {it.cps:.2f} 字/秒 偏离中位数 {med_cps:.2f} 超过 {max_cps_dev:.0%}")
            if it.needs_human_listen and key not in needs_human_listen:
                needs_human_listen.append(key)

    sync_sheets = [str(p) for p in build_sync_sheets(parts_dir, audit_dir)] if (extract_frames and compatible_parts and parts and record_path.exists()) else []
    facts = load_round_facts(cache_round_dir) if analysis is not None else None
    lint_issues = lint_analysis(analysis, facts=facts) if analysis is not None else []
    timeline: TimelinePlan | None = None
    if analysis is not None and manifest is not None:
        from .planner import plan_round_timeline
        timeline = plan_round_timeline(analysis, manifest)
        warnings.extend(timeline.blocking_errors)
        warnings.extend(f"{fix.key} 配音超出可用时窗" for fix in timeline.overflow_fixes)
        warnings.extend(f"{fix.key} 定格 {fix.hold_duration}s > {fix.max_hold_duration}s" for fix in timeline.timing_fixes)
    if extract_frames and compatible_parts and parts and record_path.exists() and timeline is not None:
        sync_sheets.extend(
            str(p) for p in build_live_sync_sheets(parts_dir, audit_dir, timeline, analysis=analysis)
        )

    edit_map_path, edit_map_warnings = audit_edit_map(work_dir, total_dur)
    warnings.extend(edit_map_warnings)
    if analysis is not None:
        evidence_warnings, evidence_visual = audit_moment_evidence(cache_round_dir, analysis)
        warnings.extend(evidence_warnings)
        for item in evidence_visual:
            if item not in needs_human_visual:
                needs_human_visual.append(item)

    completion_path = work_dir / "review_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8")) if completion_path.exists() else {}
    current_review = (bool(completion.get("reviewer")) and completion.get("video_sha256") == video_hash and completion.get("analysis_sha256") == analysis_hash)
    if current_review and completion.get("audio_listened"):
        needs_human_listen.clear()
    if current_review and completion.get("visual_reviewed"):
        needs_human_visual.clear()
    if not current_review or not completion.get("audio_listened"):
        needs_human_listen.append("required:all_moments_outro_and_representative_live_audio")
    if not current_review or not completion.get("visual_reviewed"):
        needs_human_visual.append("required:all_beats_feet_sequence_captions_and_transitions")
    report = AuditReport(
        round_number=analysis.number if analysis else 0,
        video_path=str(video_path),
        width=width,
        height=height,
        duration=round(total_dur, 2),
        size_mb=size_mb,
        warnings=warnings,
        lint_issues=lint_issues,
        needs_human_listen=needs_human_listen,
        needs_human_visual=needs_human_visual,
        sync_sheets=sync_sheets,
        audit_frames=audit_frames,
        edit_map_path=edit_map_path,
        video_sha256=video_hash,
        analysis_sha256=analysis_hash,
    )
    report_path = work_dir / "audit_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def record_manual_review(video: Path, round_dir: Path, analysis: RoundAnalysis, *,
                         reviewer: str, audio_listened: bool, visual_reviewed: bool) -> Path:
    """只由实际完成实听/目检的操作者明确调用；ASR 或零告警不会调用本函数。"""
    from datetime import datetime, timezone

    if not reviewer.strip() or not (audio_listened or visual_reviewed):
        raise ValueError("需填写审核者并明确已完成的实听/目检项目")
    info = _ffprobe_json(video)
    stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    work = render_work_dir(round_dir, "vertical" if stream["height"] > stream["width"] else "landscape")
    work.mkdir(parents=True, exist_ok=True)
    p = work / "review_completion.json"
    hashes = {"video_sha256": sha256_file(video), "analysis_sha256": model_fingerprint(analysis)}
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if any(old.get(k) != v for k, v in hashes.items()):
        old = {}
    p.write_text(json.dumps({**hashes, "reviewer": reviewer.strip(),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "audio_listened": audio_listened or old.get("audio_listened", False),
        "visual_reviewed": visual_reviewed or old.get("visual_reviewed", False),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _find_manifest_by_id(cache_round_dir: Path, manifest_id: str) -> EvidenceManifest | None:
    """在 cache/<slug>/round_XX/manifests/ 下按 ID 前缀定位证据清单。"""
    mdir = Path(cache_round_dir) / "manifests"
    if not mdir.exists():
        return None
    for path in sorted(mdir.glob("*/manifest.json")):
        try:
            manifest = load_evidence_manifest(path)
        except Exception:  # noqa: BLE001 - 损坏清单视为找不到
            continue
        if manifest.manifest_id == manifest_id or manifest.manifest_id.startswith(manifest_id):
            return manifest
    return None


def audit_edit_map(
    cache_round_dir: Path, total_duration_s: float
) -> tuple[str | None, list[str]]:
    """校验 edit_map.json 的连续性/总时长；返回 (路径, 告警列表)。"""
    warnings: list[str] = []
    edit_map_file = Path(cache_round_dir) / "edit_map.json"
    if not edit_map_file.exists():
        return None, warnings
    try:
        edit_map: EditMap = load_edit_map(edit_map_file)
    except Exception as exc:  # noqa: BLE001 - 损坏 edit_map 必须显式告警
        warnings.append(f"edit_map.json 解析失败（{type(exc).__name__}）：{exc}")
        return str(edit_map_file), warnings

    if abs(edit_map.total_output_ms / 1000.0 - total_duration_s) > 0.40:
        warnings.append(
            f"edit_map 总时长 {edit_map.total_output_ms / 1000.0:.2f}s 与成片时长 "
            f"{total_duration_s:.2f}s 偏差超过 0.40s"
        )
    prev = None
    for seg in edit_map.segments:
        if prev is not None and prev.output_end_ms > seg.output_start_ms + 5:
            warnings.append(
                f"edit_map 分段输出时间轴重叠：{prev.seg_id}(end={prev.output_end_ms}ms) "
                f"与 {seg.seg_id}(start={seg.output_start_ms}ms)"
            )
        if prev is not None and seg.output_start_ms < prev.output_start_ms:
            warnings.append(f"edit_map 分段输出时间轴非单调递增：{seg.seg_id}")
        prev = seg
    return str(edit_map_file), warnings


def audit_moment_evidence(
    cache_round_dir: Path, analysis: RoundAnalysis
) -> tuple[list[str], list[str]]:
    """校验每个启用精讲点的证据引用完整性；返回 (告警, 需人工目检项)。"""
    warnings: list[str] = []
    needs_human_visual: list[str] = []
    for idx, moment in enumerate((m for m in analysis.moments if m.enabled), 1):
        if not moment.manifest_id:
            continue
        manifest = _find_manifest_by_id(cache_round_dir, moment.manifest_id)
        if manifest is None:
            warnings.append(
                f"精讲 {idx}「{moment.title}」引用的 manifest {moment.manifest_id[:12]} "
                f"在 manifests/ 下不存在"
            )
            needs_human_visual.append(f"moment_{idx:02d}:manifest_missing")
            continue
        for ref in moment.evidence_refs:
            match = _EVIDENCE_MANIFEST_REF_RE.match(ref)
            if match is None:
                continue
            ref_manifest_id, alias_csv, start_ms, end_ms = match.groups()
            target = manifest
            if not (
                target.manifest_id == ref_manifest_id
                or target.manifest_id.startswith(ref_manifest_id)
            ):
                target = _find_manifest_by_id(cache_round_dir, ref_manifest_id)
            if target is None:
                warnings.append(
                    f"精讲 {idx}「{moment.title}」证据引用 {ref} 指向的 manifest 不存在"
                )
                needs_human_visual.append(f"moment_{idx:02d}:ref_manifest_missing")
                continue
            known = {rec.alias for rec in target.frames}
            aliases = [a.strip() for a in alias_csv.split(",") if a.strip()]
            missing = [a for a in aliases if a not in known]
            if missing:
                warnings.append(
                    f"精讲 {idx}「{moment.title}」证据引用包含不存在的帧 {', '.join(sorted(missing))}"
                    f"（manifest {target.manifest_id[:12]}）"
                )
                needs_human_visual.append(f"moment_{idx:02d}:frame_missing")
            if int(end_ms) < int(start_ms):
                warnings.append(
                    f"精讲 {idx}「{moment.title}」证据引用区间倒挂：{start_ms}ms > {end_ms}ms"
                )
    return warnings, needs_human_visual
