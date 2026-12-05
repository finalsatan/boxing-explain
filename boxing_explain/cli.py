"""boxing-explain 命令行入口。

支持分步执行与一键批量调度：
  boxing-explain fetch   <url> --slug <slug> [--cookies-from-browser chrome]
  boxing-explain segment <slug>
  boxing-explain analyze <slug> --rounds 1,2 [--prepare-only]
  boxing-explain lint    <slug> --rounds all
  boxing-explain facts   <slug> --rounds 1 [--force]
  boxing-explain tts     <slug> --rounds 1 [--backend qwen3] [--asr-check]
  boxing-explain plan    <slug> --rounds 1
  boxing-explain render  <slug> --rounds 1 [--layout landscape|vertical]
  boxing-explain audit   <slug> --rounds 1
  boxing-explain run     <slug> --rounds 1-3 [--tts-python "uv run ..."]
  boxing-explain eval    [--dataset eval/datasets/v1] [--k 5] [--iou 0.5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import (
    FightPaths,
    load_segmentation,
    parse_round_selector,
    stage_analyze,
    stage_audit,
    stage_facts,
    stage_fetch,
    stage_lint,
    stage_plan,
    stage_render,
    stage_segment,
    stage_tts,
)


def _discover_available_rounds(paths: FightPaths) -> list[int]:
    if paths.segmentation_json.exists():
        seg = load_segmentation(paths)
        return [r.number for r in seg.rounds]
    rounds_root = paths.fight_dir / "rounds"
    if rounds_root.exists():
        nums: list[int] = []
        for d in sorted(rounds_root.glob("round_*")):
            tail = d.name.removeprefix("round_")
            if tail.isdigit():
                nums.append(int(tail))
        return nums
    return []


def _resolve_rounds(paths: FightPaths, spec: str) -> list[int]:
    avail = _discover_available_rounds(paths)
    rounds = parse_round_selector(spec, avail)
    if not rounds:
        raise SystemExit(f"未解析出有效回合号（--rounds={spec!r}，当前可用={avail}）")
    return rounds


ADAPTER_CHOICES = ["claude", "gemini", "qwen", "fake"]


def _add_agentic_args(parser: argparse.ArgumentParser) -> None:
    """analyze / run 共用的受控证据驱动流水线参数。"""
    parser.add_argument("--adapter", default="claude", choices=ADAPTER_CHOICES, help="视觉模型适配器")
    parser.add_argument("--model-id", default=None, help="覆盖默认模型 ID")
    parser.add_argument(
        "--verifier-adapter", default=None, choices=ADAPTER_CHOICES,
        help="P03 独立复核适配器（默认复用主模型；指定即启用异构交叉验证）",
    )
    parser.add_argument("--scan-fps", type=float, default=3.0, help="P01 覆盖滑窗采样帧率")
    parser.add_argument("--max-reobserve", type=int, default=2, help="受控自适应复看上限（0-2）")
    parser.add_argument("--legacy-analyze", action="store_true", help="回退到 legacy 四步 llm.ask 分析")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="boxing-explain", description="拳击单回合伴随式教学解读视频自动化流水线")
    sub = p.add_subparsers(dest="cmd", required=True)

    # fetch
    p_fetch = sub.add_parser("fetch", help="下载比赛视频、元数据与字幕")
    p_fetch.add_argument("url", help="YouTube 链接")
    p_fetch.add_argument("--slug", required=True, help="比赛目录 slug，如 2022-05-07_canelo-vs-bivol")
    p_fetch.add_argument("--root", default=".", help="项目根目录")
    p_fetch.add_argument("--cookies", default=None)
    p_fetch.add_argument("--cookies-from-browser", default=None)
    p_fetch.add_argument("--max-height", type=int, default=1080)

    # segment
    p_seg = sub.add_parser("segment", help="切分各回合边界并识别选手外观")
    p_seg.add_argument("slug")
    p_seg.add_argument("--root", default=".")
    p_seg.add_argument("--force", action="store_true")

    # analyze
    p_ana = sub.add_parser("analyze", help="单回合/多回合分层看片并生成 analysis.json（或准备 bundle）")
    p_ana.add_argument("slug")
    p_ana.add_argument("--rounds", default="all")
    p_ana.add_argument("--root", default=".")
    p_ana.add_argument("--prepare-only", action="store_true", help="仅导出 1fps 网格图与 bundle.json 供 Agent 写稿")
    p_ana.add_argument("--effort", default="high", choices=["low", "medium", "high"])
    p_ana.add_argument("--force", action="store_true")
    _add_agentic_args(p_ana)

    # facts
    p_facts = sub.add_parser("facts", help="运动学/声学事实提取（手性/拳重实测 + 0.125x 尾迹检验视频）")
    p_facts.add_argument("slug")
    p_facts.add_argument("--rounds", default="all")
    p_facts.add_argument("--root", default=".")
    p_facts.add_argument("--force", action="store_true", help="忽略 facts.json 缓存重新实测")

    # lint
    p_lint = sub.add_parser("lint", help="Pre-TTS 文本多音字、手性/拳重与对齐预检")
    p_lint.add_argument("slug")
    p_lint.add_argument("--rounds", default="all")
    p_lint.add_argument("--root", default=".")
    p_lint.add_argument("--no-scene-cuts", action="store_true")

    # tts
    p_tts = sub.add_parser("tts", help="独立 TTS Stage：批量合成配音并产出 narration/manifest.json")
    p_tts.add_argument("slug")
    p_tts.add_argument("--rounds", default="all")
    p_tts.add_argument("--root", default=".")
    p_tts.add_argument("--backend", default=None, choices=["auto", "qwen3", "edge"])
    p_tts.add_argument("--voice", default=None)
    p_tts.add_argument("--asr-check", action="store_true", help="启用本地 mlx-whisper 回译校验防吞尾字")
    p_tts.add_argument("--force", action="store_true")

    # plan
    p_plan = sub.add_parser("plan", help="TimelinePlanner：基于真实 TTS 时长预排布并校验留白/溢出")
    p_plan.add_argument("slug")
    p_plan.add_argument("--rounds", default="all")
    p_plan.add_argument("--root", default=".")

    # render
    p_ren = sub.add_parser("render", help="纯视频渲染 Stage（消费 analysis + manifest + timeline_plan）")
    p_ren.add_argument("slug")
    p_ren.add_argument("--rounds", default="all")
    p_ren.add_argument("--root", default=".")
    p_ren.add_argument("--layout", default="landscape", choices=["landscape", "vertical"])

    # audit
    p_aud = sub.add_parser("audit", help="成片自动化技术体检与异常驱动报告")
    p_aud.add_argument("slug")
    p_aud.add_argument("--rounds", default="all")
    p_aud.add_argument("--root", default=".")
    p_aud.add_argument("--layout", default="landscape", choices=["landscape", "vertical"])

    p_review = sub.add_parser("review", help="记录实际完成的实听/目检并重新审计（绑定成片指纹）")
    p_review.add_argument("slug")
    p_review.add_argument("--root", default=".")
    p_review.add_argument("--rounds", default="all")
    p_review.add_argument("--layout", default="landscape", choices=["landscape", "vertical"])
    p_review.add_argument("--reviewer", required=True)
    p_review.add_argument("--audio-listened", action="store_true")
    p_review.add_argument("--visual-reviewed", action="store_true")

    # run (end-to-end for rounds)
    p_run = sub.add_parser("run", help="批量端到端执行 lint → tts → plan → render → audit（可选前置 analyze）")
    p_run.add_argument("slug")
    p_run.add_argument("--rounds", default="all")
    p_run.add_argument("--root", default=".")
    p_run.add_argument("--with-analyze", action="store_true")
    p_run.add_argument("--backend", default=None, choices=["auto", "qwen3", "edge"])
    p_run.add_argument("--voice", default=None)
    p_run.add_argument("--tts-python", default=None, help="外部 TTS Python 命令前缀（用于桥接 py3.13 MLX）")
    p_run.add_argument("--asr-check", action="store_true")
    p_run.add_argument("--layout", default="landscape", choices=["landscape", "vertical"])
    p_run.add_argument("--force", action="store_true")
    _add_agentic_args(p_run)

    # eval（冻结基准集量化评测；eval_harness 延迟导入，避免无依赖时启动失败）
    p_eval = sub.add_parser("eval", help="运行冻结拳击基准集量化评测")
    p_eval.add_argument("--dataset", "--dataset-dir", dest="dataset", default="eval/datasets/v1")
    p_eval.add_argument("--predictions", default=None)
    p_eval.add_argument("--k", type=int, default=5)
    p_eval.add_argument("--iou", "--iou-threshold", dest="iou", type=float, default=0.5)

    # studio（本地可观测 + 可修正 Web 工作台）
    p_studio = sub.add_parser("studio", help="启动 Boxing Studio 本地 Web 工作台")
    p_studio.add_argument("--root", default=".", help="项目根目录")
    p_studio.add_argument("--host", default="127.0.0.1", help="监听地址")
    p_studio.add_argument("--port", type=int, default=8765, help="监听端口")
    p_studio.add_argument("--tts-python", default=None, help="外部 TTS Python 命令前缀（用于桥接 py3.13 MLX）")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "studio":
        from .studio.server import serve_studio

        serve_studio(Path(args.root), host=args.host, port=args.port, tts_python=args.tts_python)
        return 0

    if args.cmd == "eval":
        from .eval_harness import run_eval_suite

        rep = run_eval_suite(
            Path(args.dataset),
            Path(args.predictions) if args.predictions else None,
            k=args.k,
            iou_threshold=args.iou,
        )
        print(rep.model_dump_json(indent=2))
        return 0 if all(rep.metrics.gates_passed.values()) else 1

    paths = FightPaths(slug=args.slug, root=Path(args.root))

    if args.cmd == "fetch":
        stage_fetch(
            args.url,
            paths,
            cookies=args.cookies,
            cookies_from_browser=args.cookies_from_browser,
            max_height=args.max_height,
        )
        return 0

    if args.cmd == "segment":
        stage_segment(paths, force=args.force)
        return 0

    rounds = _resolve_rounds(paths, args.rounds)

    if args.cmd == "review":
        from .pipeline import load_round_analysis
        from .verify import record_manual_review
        if not (args.audio_listened or args.visual_reviewed):
            raise SystemExit("请仅勾选实际完成的 --audio-listened / --visual-reviewed")
        failed = False
        for r in rounds:
            record_manual_review(paths.round_output(r, args.layout), paths.round_cache(r), load_round_analysis(paths, r),
                                 reviewer=args.reviewer, audio_listened=args.audio_listened, visual_reviewed=args.visual_reviewed)
            failed |= not stage_audit(paths, r, layout=args.layout).passed
        return 1 if failed else 0

    if args.cmd == "analyze":
        for r in rounds:
            stage_analyze(
                paths, r,
                prepare_only=args.prepare_only,
                force=args.force,
                effort=args.effort,
                agentic=not args.legacy_analyze,
                adapter=args.adapter,
                model_id=args.model_id,
                verifier_adapter=args.verifier_adapter,
                scan_fps=args.scan_fps,
                max_reobserve=args.max_reobserve,
            )
        return 0

    if args.cmd == "facts":
        for r in rounds:
            facts = stage_facts(paths, r, force=args.force)
            for m in facts.moments:
                print(f"  moment[{m.moment_index:02d}] {m.title}  0.125x={m.slow8x_video}  1.0x={m.audio_1x}")
                for b in m.beats:
                    print(
                        f"    beat[{b.beat_index:02d}] {b.start:9.2f}->{b.end:9.2f}  "
                        f"speed={b.peak_motion_speed:5.1f}  blur={b.motion_blur_drop:5.1f}  "
                        f"dwell={b.contact_dwell_ms:4d}ms  torso={b.torso_turn_score:5.1f}  "
                        f"recoil={b.target_recoil_score:5.1f}  impact={b.impact_transient_db:+5.1f}dB  "
                        f"-> {b.suggested_power_level}"
                    )
        return 0

    if args.cmd == "lint":
        has_error = False
        for r in rounds:
            issues = stage_lint(paths, r, check_cuts=not args.no_scene_cuts)
            for it in issues:
                tag = "ERR " if it.severity == "error" else "WARN"
                sugg = f" -> {it.suggestion}" if it.suggestion else ""
                print(f"  [{tag}] {it.code} @ {it.location}: {it.message}{sugg}")
                if it.severity == "error":
                    has_error = True
        return 1 if has_error else 0

    if args.cmd == "tts":
        for r in rounds:
            stage_tts(paths, r, backend=args.backend, voice=args.voice, force=args.force, asr_check=args.asr_check)
        return 0

    if args.cmd == "plan":
        has_issue = False
        for r in rounds:
            plan = stage_plan(paths, r)
            if not plan.renderable:
                has_issue = True
            for msg in plan.blocking_errors:
                print(f"  [ERR] {msg}")
            for fx in plan.timing_fixes:
                print(f"  [HOLD] {fx.key}: 定格 {fx.hold_duration}s，建议 <= {fx.suggested_max_chars} 字。{fx.message}")
            for w in plan.warnings:
                print(f"  [WARN] {w}")
            for fx in plan.overflow_fixes:
                has_issue = True
                print(
                    f"  [OVERFLOW] seg={fx.seg_index} {fx.key}: audio={fx.audio_duration}s > "
                    f"avail={fx.available_duration}s (建议精简至 <= {fx.suggested_max_chars} 字)"
                )
        return 1 if has_issue else 0

    if args.cmd == "render":
        for r in rounds:
            out = stage_render(paths, r, layout=args.layout)
            print(f"  -> {out}")
        return 0

    if args.cmd == "audit":
        failed = False
        for r in rounds:
            rep = stage_audit(paths, r, layout=args.layout)
            if not rep.passed:
                failed = True
                for w in rep.warnings:
                    print(f"  [WARN] {w}")
                if rep.needs_human_listen:
                    print(f"  [LISTEN] 需人工复听: {rep.needs_human_listen}")
                if rep.needs_human_visual:
                    print(f"  [VISUAL] 需人工目检: {rep.needs_human_visual}")
        return 1 if failed else 0

    if args.cmd == "run":
        failed = False
        for r in rounds:
            if args.with_analyze:
                stage_analyze(
                    paths, r,
                    force=args.force,
                    agentic=not args.legacy_analyze,
                    adapter=args.adapter,
                    model_id=args.model_id,
                    verifier_adapter=args.verifier_adapter,
                    scan_fps=args.scan_fps,
                    max_reobserve=args.max_reobserve,
                )
            issues = stage_lint(paths, r)
            errs = [i for i in issues if i.severity == "error"]
            if errs:
                for e in errs:
                    print(f"  [ERR] {e.code} @ {e.location}: {e.message}")
                return 1
            stage_tts(
                paths, r,
                backend=args.backend,
                voice=args.voice,
                force=args.force,
                asr_check=args.asr_check,
                tts_python_cmd=args.tts_python,
            )
            plan = stage_plan(paths, r)
            if plan.timing_fixes or plan.blocking_errors:
                for fx in plan.timing_fixes:
                    print(f"  [HOLD] {fx.key}: 定格 {fx.hold_duration}s，建议 <= {fx.suggested_max_chars} 字")
                for msg in plan.blocking_errors:
                    print(f"  [ERR] {msg}")
                return 1
            if plan.overflow_fixes:
                for fx in plan.overflow_fixes:
                    print(f"  [OVERFLOW] {fx.key}: 需精简至 <= {fx.suggested_max_chars} 字")
                return 1
            stage_render(paths, r, layout=args.layout)
            rep = stage_audit(paths, r, layout=args.layout)
            if not rep.passed:
                failed = True
                print(f"  [AUDIT] 第 {r} 回合存在待处理项，详见 {paths.round_render_cache(r, args.layout) / 'audit_report.json'}")
        return 1 if failed else 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
