#!/usr/bin/env python3
"""拳击解读成片自动化技术与音轨体检 + 全段落审核帧抽取脚本。

支持两种调用方式：
1. 三区分离标准布局（推荐）：
   audit_video.py <fight_slug> <round_number>
   例如: audit_video.py 2022-05-07_canelo-vs-bivol 1
   自动定位 fights/<slug>/rounds/round_XX/analysis.json、cache/<slug>/round_XX/、output/<slug>/round_XX.mp4
2. 单目录兼容模式（如单元测试临时目录）：
   audit_video.py <round_dir>
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


def ffprobe_json(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def audio_rms_db(path: Path, hop: float = 1.0, sr: int = 8000) -> np.ndarray:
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


def extract_frame(video: Path, ts: float, out_jpg: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, ts):.2f}", "-i", str(video), "-frames:v", "1", str(out_jpg)],
        check=True,
    )


def resolve_paths(argv: list[str]) -> tuple[Path, Path, Path]:
    """返回 (video_path, cache_round_dir, analysis_json_path)。"""
    if len(argv) >= 3 and argv[2].isdigit():
        slug = argv[1].removeprefix("fights/").strip("/")
        rnum = int(argv[2])
        rtag = f"round_{rnum:02d}"
        suffix = "_vertical" if "--vertical" in argv else ""
        video = Path("output") / slug / f"{rtag}{suffix}.mp4"
        cache_dir = Path("cache") / slug / rtag
        analysis_p = Path("fights") / slug / "rounds" / rtag / "analysis.json"
        return video, cache_dir, analysis_p

    round_dir = Path(argv[1])
    videos = sorted(round_dir.glob("round_*.mp4"))
    if not videos:
        print(f"未在 {round_dir} 下找到 round_*.mp4", file=sys.stderr)
        sys.exit(1)
    return videos[0], round_dir, round_dir / "analysis.json"


def main() -> None:
    if len(sys.argv) < 2:
        print("用法: audit_video.py <fight_slug> <round_num>  或  audit_video.py <round_dir>", file=sys.stderr)
        sys.exit(2)

    video, cache_dir, analysis_p = resolve_paths(sys.argv)
    if not video.exists():
        print(f"成片不存在: {video}", file=sys.stderr)
        sys.exit(1)

    info = ffprobe_json(video)
    fmt = info["format"]
    v_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    a_stream = next((s for s in info["streams"] if s["codec_type"] == "audio"), {})
    total_dur = float(fmt["duration"])
    size_mb = int(fmt["size"]) / (1024 * 1024)

    print("=== 1. 成片基础技术指标 ===")
    print(f"文件: {video}")
    print(f"分辨率: {v_stream.get('width')}x{v_stream.get('height')} @ {v_stream.get('r_frame_rate')} ({v_stream.get('codec_name')})")
    print(f"音频: {a_stream.get('codec_name')} {a_stream.get('sample_rate')}Hz {a_stream.get('channels')}ch")
    print(f"总时长: {total_dur:.2f}s | 大小: {size_mb:.1f} MB")

    warnings: list[str] = []
    if int(v_stream.get("height", 0)) < 720:
        warnings.append(f"输出分辨率偏低: {v_stream.get('width')}x{v_stream.get('height')}")

    if cache_dir.exists():
        for src in sorted(cache_dir.glob("source*.mp4")):
            s_info = ffprobe_json(src)
            sv = next((s for s in s_info["streams"] if s["codec_type"] == "video"), {})
            print(f"源素材: {src.name} -> {sv.get('width')}x{sv.get('height')} @ {sv.get('r_frame_rate')}")

    sys.path.insert(0, str(Path.cwd()))
    from boxing_explain.artifacts import render_work_dir
    from boxing_explain.quality import MAX_CPS_DEVIATION
    layout = "vertical" if v_stream.get("height", 0) > v_stream.get("width", 0) else "landscape"
    work_dir = render_work_dir(cache_dir, layout)
    parts_dir = work_dir / "parts"
    audit_dir = work_dir / "audit_frames"
    audit_dir.mkdir(parents=True, exist_ok=True)
    for old in audit_dir.glob("*.jpg"):
        old.unlink()

    print("\n=== 2. 分段结构、音轨分布与审核帧抽取 ===")
    parts = sorted(parts_dir.glob("*.mp4")) if parts_dir.exists() else []
    from boxing_explain.artifacts import model_fingerprint
    from boxing_explain.evidence import sha256_file
    from boxing_explain.schemas import RoundAnalysis
    record_path = work_dir / "render_manifest.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    current_analysis = RoundAnalysis.model_validate_json(analysis_p.read_text(encoding="utf-8")) if analysis_p.exists() else None
    if (record.get("video_sha256") != sha256_file(video)
            or record.get("analysis_sha256") != (model_fingerprint(current_analysis) if current_analysis else "")
            or record.get("parts") != {p.name: sha256_file(p) for p in parts}):
        warnings.append("分段未通过成片/脚本指纹校验，跳过分段抽帧及 Sync Sheet")
        parts = []
    cursor = 0.0
    for idx, pt in enumerate(parts, 1):
        p_info = ffprobe_json(pt)
        d = float(p_info["format"]["duration"])
        print(f"[{idx:02d}] {pt.name:24s} | {cursor:6.2f}s -> {cursor + d:6.2f}s ({d:5.2f}s)")

        if "live" in pt.name:
            e = audio_rms_db(pt, hop=1.0)
            loud_secs = int(np.sum(e > -24.0))
            quiet_secs = int(np.sum(e <= -24.0))
            first_half = int(np.sum(e[: len(e) // 2] > -24.0)) if len(e) >= 10 else loud_secs
            second_half = int(np.sum(e[len(e) // 2 :] > -24.0)) if len(e) >= 10 else 0
            print(f"     音轨体检: 说话秒数≈{loud_secs}s (前半{first_half}s / 后半{second_half}s), 间隙≈{quiet_secs}s")
            if d > 25 and loud_secs > 0 and second_half == 0:
                warnings.append(f"{pt.name}: 后半段完全无说话声，疑似 adelay 偏移或配音挤压在开头！")
            extract_frame(video, cursor + min(3.5, d * 0.3), audit_dir / f"{idx:02d}_{pt.stem}_start.jpg")
            if d > 15:
                extract_frame(video, cursor + d * 0.55, audit_dir / f"{idx:02d}_{pt.stem}_mid.jpg")
        elif "breakdown" in pt.name or "explain" in pt.name:
            extract_frame(video, cursor + d * 0.25, audit_dir / f"{idx:02d}_{pt.stem}_slow1.jpg")
            extract_frame(video, cursor + d * 0.62, audit_dir / f"{idx:02d}_{pt.stem}_slow2_zoom.jpg")
            extract_frame(video, cursor + max(0.5, d - 1.5), audit_dir / f"{idx:02d}_{pt.stem}_freeze.jpg")
        else:
            extract_frame(video, cursor + d * 0.5, audit_dir / f"{idx:02d}_{pt.stem}.jpg")

        cursor += d

    if parts and abs(cursor - total_dur) > 0.3:
        warnings.append(f"分段累加时长 ({cursor:.2f}s) 与成片总时长 ({total_dur:.2f}s) 偏差超过 0.3s")

    narr_dir = cache_dir / "narration"
    if narr_dir.exists():
        print("\n=== 3. 配音语速、响度与吞尾字一致性体检 ===")
        cps_list: list[tuple[str, int, float, float, float]] = []
        for meta_p in sorted(narr_dir.glob("*.subs.json")):
            mp3 = meta_p.with_name(meta_p.name.replace(".subs.json", ".mp3"))
            if not mp3.exists():
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            txt = meta.get("text", "")
            dur_s = float(meta.get("duration", 0.0))
            chars = len(re.sub(r"[\s，。！？；、：“”\"'（）()·—\-]", "", txt))
            if dur_s > 0.5 and chars > 0:
                fine_e = audio_rms_db(mp3, hop=0.02)
                voiced_mask = fine_e > -40.0
                v_idx = np.where(voiced_mask)[0]
                if len(v_idx) >= 2:
                    bridged = voiced_mask.copy()
                    for a_i, b_i in zip(v_idx[:-1], v_idx[1:]):
                        if b_i - a_i <= 8:
                            bridged[a_i:b_i] = True
                    active_dur = float(np.sum(bridged)) * 0.02
                else:
                    active_dur = dur_s
                cps = chars / max(0.2, active_dur)
                e_db = audio_rms_db(mp3, hop=0.25)
                voiced_db = e_db[e_db > -38.0]
                rms_med = float(np.median(voiced_db)) if len(voiced_db) else (float(np.median(e_db)) if len(e_db) else -20.0)
                tail_e = audio_rms_db(mp3, hop=0.08)
                tail_db = float(tail_e[-1]) if len(tail_e) else -60.0
                cps_list.append((mp3.name, chars, cps, rms_med, tail_db))
        if cps_list:
            med_cps = float(np.median([x[2] for x in cps_list]))
            med_db = float(np.median([x[3] for x in cps_list]))
            print(f"中位发声语速: {med_cps:.2f} 字/秒 | 中位发声响度: {med_db:.1f} dB")
            for name, chars, cps, db, tail_db in cps_list:
                dev = (cps - med_cps) / med_cps
                max_dev = MAX_CPS_DEVIATION
                flag = ""
                if abs(dev) > max_dev:
                    flag += " ⚠️ 语速偏差"
                    warnings.append(f"{name}: 语速 {cps:.2f} 字/秒，偏离中位数 {med_cps:.2f} 达 {dev:+.0%}")
                if abs(db - med_db) > 3.5:
                    flag += " ⚠️ 响度偏差"
                    warnings.append(f"{name}: 响度 {db:.1f} dB，偏离中位数 {med_db:.1f} dB")
                if tail_db > -22.0:
                    flag += " ⚠️ 疑似吞尾字"
                    warnings.append(f"{name}: 末尾 80ms 能量高达 {tail_db:.1f} dB，疑似截断吞尾字")
                print(f"  {name:16s} | {cps:4.2f} 字/秒 ({dev:+5.1%}) | {db:5.1f} dB | 尾音 {tail_db:5.1f} dB{flag}")

    if analysis_p.exists() and narr_dir.exists():
        a_data = json.loads(analysis_p.read_text(encoding="utf-8"))
        comm_lines = a_data.get("commentary") or []
        moments = sorted(
            (m for m in a_data.get("moments", []) if m.get("enabled", True)),
            key=lambda m: float(m["end"]),
        )
        if comm_lines and moments:
            print("\n=== 4. 原速伴随解说排布与精讲前留白体检 ===")
            pre_s = a_data.get("pre_round_start")
            cur_t = float(pre_s) if (pre_s is not None and 0.0 <= float(pre_s) < float(a_data["start"])) else float(a_data["start"])
            r_end = float(a_data["end"])
            line_durs = []
            for i, ln in enumerate(comm_lines, 1):
                mp = narr_dir / f"live_{i:02d}.subs.json"
                d_s = float(json.loads(mp.read_text(encoding="utf-8"))["duration"]) if mp.exists() else 0.0
                line_durs.append((float(ln["start"]), f"live_{i:02d}.mp3", d_s))
            for idx, m in enumerate(moments, 1):
                trig = min(r_end, float(m["end"]) + (0.35 if a_data.get("visual_style") == "clean" else 0.6))
                seg_dur = trig - cur_t
                cursor_rel = 0.0
                last_end = 0.0
                for st, nm, d_s in sorted(line_durs, key=lambda x: x[0]):
                    if not (cur_t - 0.5 <= st < trig - 0.5):
                        continue
                    rel_t = max(cursor_rel, st - cur_t)
                    end_t = rel_t + d_s
                    if end_t > seg_dur - 0.2:
                        warnings.append(f"原速段 {idx} ({nm}): 结束于 {end_t:.2f}s 超过段长 {seg_dur:.2f}s，会被截断！")
                    cursor_rel = end_t + 0.45
                    last_end = end_t
                margin = seg_dur - last_end
                m_flag = ""
                if seg_dur >= 12.0 and margin < 3.5:
                    m_flag = " ⚠️ 精讲前留白偏短"
                    warnings.append(f"原速段 {idx}: 精讲触发前仅剩 {margin:.2f}s 留白（建议 ≥ 3.5s）")
                print(f"  原速段 {idx} [{cur_t:5.1f}s -> {trig:5.1f}s] 段长 {seg_dur:5.2f}s | 精讲前留白 {margin:5.2f}s{m_flag}")
                cur_t = trig

    if analysis_p.exists():
        sys.path.insert(0, str(Path.cwd()))
        try:
            from boxing_explain.schemas import RoundAnalysis
            from boxing_explain.verify import build_sync_sheets, check_analysis_alignment, detect_scene_cuts

            print("\n=== 5. 音画对齐、防剧透、切机位检测与 Sync Sheet 生成 ===")
            ra = RoundAnalysis.model_validate_json(analysis_p.read_text(encoding="utf-8"))
            align_issues = check_analysis_alignment(ra)
            for issue in align_issues:
                print(f"  ⚠️ {issue}")
                warnings.append(issue)
            if not align_issues:
                print("  ✅ 脚本时间轴、定格点位置与防剧透检查全部通过")

            # 检测源视频各精讲区间内是否存在突兀切机位
            src_candidates = sorted(cache_dir.glob("source*.mp4")) if cache_dir.exists() else []
            fight_json_p = analysis_p.parents[2] / "fight.json" if len(analysis_p.parents) >= 3 else Path("")
            offset = 0.0
            if fight_json_p.exists():
                f_data = json.loads(fight_json_p.read_text(encoding="utf-8"))
                r_key = f"round_{ra.number:02d}"
                offset = float(f_data.get("rounds", {}).get(r_key, {}).get("source_clip_offset", 0.0))
            if src_candidates:
                src_v = src_candidates[0]
                for m_idx, m in enumerate([x for x in ra.moments if x.enabled], 1):
                    cuts = detect_scene_cuts(src_v, max(0.0, m.start - offset), max(0.0, m.end - offset))
                    if cuts:
                        msg = f"精讲 {m_idx}「{m.title}」源画面检测到突兀切机位: {cuts}"
                        print(f"  ⚠️ {msg}")
                        warnings.append(msg)

            sheets = build_sync_sheets(parts_dir, audit_dir) if parts else []
            if sheets:
                print(f"  已生成 {len(sheets)} 张带烧录字幕的精讲对照总览图 (sync_*_breakdown_*.jpg)")
        except Exception as exc:
            print(f"  ⚠️ 对齐检查模块加载异常: {exc}")
            warnings.append(f"对齐检查失败: {exc}")

    print(f"\n已抽取 {len(list(audit_dir.glob('*.jpg')))} 张审核截图 → {audit_dir}")
    if warnings:
        print("\n⚠️ 发现以下自动化告警：")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("\n✅ 自动化技术指标与音轨分布检查通过（请继续使用 read_file 逐张目检 audit_frames/）。")

    from boxing_explain.schemas import RoundAnalysis
    from boxing_explain.tts import load_narration_manifest
    from boxing_explain.verify import audit_round_video
    analysis = RoundAnalysis.model_validate_json(analysis_p.read_text(encoding="utf-8")) if analysis_p.exists() else None
    report = audit_round_video(video, cache_dir, analysis,
                               manifest=load_narration_manifest(cache_dir), extract_frames=False)
    report.warnings = list(dict.fromkeys([*report.warnings, *warnings]))
    report.audit_frames = [str(p) for p in sorted(audit_dir.glob("*.jpg")) if not p.name.startswith("sync_")]
    report.sync_sheets = [str(p) for p in sorted(audit_dir.glob("sync_*.jpg"))]
    (work_dir / "audit_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    for message in report.warnings:
        print(f"  [WARN] {message}")
    for issue in report.lint_issues:
        if issue.severity == "error":
            print(f"  [ERR] {issue.code}: {issue.message}")
    print(f"自动检查通过: {report.automated_passed} | 完整验收通过: {report.passed}")
    print(f"待实听: {report.needs_human_listen} | 待目检: {report.needs_human_visual}")
    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
