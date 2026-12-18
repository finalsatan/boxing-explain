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
    stage_perceive,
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

    # perceive（确定性感知层：追踪 → Halpe-26 姿态 → 站架 → 出拳事件）
    p_perc = sub.add_parser("perceive", help="运行确定性感知层并产出 perception.json 与 poses.npz")
    p_perc.add_argument("slug")
    p_perc.add_argument("--rounds", default="all")
    p_perc.add_argument("--root", default=".")
    p_perc.add_argument("--mode", default="balanced", choices=["lightweight", "balanced", "performance"])
    p_perc.add_argument("--device", default="cpu")
    p_perc.add_argument("--action-model", default=None, help="可选已训练骨架分类器权重 (.npz) 路径，与规则融合")
    p_perc.add_argument("--no-cache-poses", action="store_true", help="忽略 poses.npz 缓存强制重跑姿态推理")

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
    p_ren.add_argument("--skeleton-overlay", action="store_true", help="额外渲染叠加 Halpe-26 骨骼与出拳轨迹的版本 (*_skeleton.mp4)")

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

    # eval-v2（逐事件拳击动作识别评测）
    p_ev2 = sub.add_parser("eval-v2", help="运行 v2 逐事件拳击动作识别量化评测")
    p_ev2.add_argument("--gold", required=True, help="v2 标注集 JSONL 路径")
    p_ev2.add_argument("--root", default=".", help="项目根目录（自动读取对应 fights/<slug>/rounds/round_XX/perception.json）")
    p_ev2.add_argument("--tol-frames", type=int, default=2, help="事件峰值时间匹配容差帧数（默认 ±2 帧）")

    # train-action-model（Phase 4 骨架动作分类器训练）
    p_tr = sub.add_parser("train-action-model", help="训练轻量时空骨架动作分类器 (.npz)")
    p_tr.add_argument("--root", default=".")
    p_tr.add_argument("--fights", default="", help="逗号分隔的比赛 slug 列表（留空则自动扫描全部有 perception.json 的比赛）")
    p_tr.add_argument("--out", default="cache/models/skeleton_action_v1.npz", help="模型权重输出路径")
    p_tr.add_argument("--include-unverified", action="store_true", help="冷启动阶段允许纳入尚未人工复核的规则预标注事件")
    p_tr.add_argument("--synthetic-aug", type=int, default=24, help="每类附加物理合成增强样本数（0=纯真实数据）")
    p_tr.add_argument("--epochs", type=int, default=120)
    p_tr.add_argument("--hidden", type=int, default=96)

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

    if args.cmd == "eval-v2":
        from .eval_v2 import evaluate_perception_v2, format_v2_report, load_v2_cases
        from .schemas import RoundPerception

        gold_cases = load_v2_cases(Path(args.gold))
        pred_by_case = {}
        root = Path(args.root)
        for case in gold_cases:
            pp = FightPaths(slug=case.fight_slug, root=root).round_perception(case.round_number)
            if pp.exists():
                perc = RoundPerception.model_validate_json(pp.read_text(encoding="utf-8"))
                pred_by_case[case.case_id] = perc.events
            else:
                pred_by_case[case.case_id] = []
        metrics = evaluate_perception_v2(gold_cases, pred_by_case, tolerance_frames=args.tol_frames)
        print(format_v2_report(metrics))
        return 0 if all(metrics.gates.values()) else 1

    if args.cmd == "train-action-model":
        import numpy as np
        from .perception.action_model import (
            ACTION_CLASSES,
            SkeletonActionClassifier,
            collect_samples_from_perception,
            synthesize_kinematic_dataset,
        )
        from .schemas import RoundPerception

        root = Path(args.root)
        slugs = [s.strip() for s in args.fights.split(",") if s.strip()]
        if not slugs:
            fdir = root / "fights"
            if fdir.exists():
                slugs = sorted(p.name for p in fdir.iterdir() if p.is_dir())

        real_x: list[np.ndarray] = []
        real_y: list[int] = []
        for slug in slugs:
            fp = FightPaths(slug=slug, root=root)
            rdir = fp.fight_dir / "rounds"
            if not rdir.exists():
                continue
            for rsub in sorted(rdir.glob("round_*")):
                pp = rsub / "perception.json"
                if not pp.exists():
                    continue
                rnum = int(rsub.name.split("_")[-1])
                perc = RoundPerception.model_validate_json(pp.read_text(encoding="utf-8"))
                poses_p = fp.round_perception_cache(rnum) / "poses.npz"
                xs, ys = collect_samples_from_perception(
                    perc, poses_p, only_human_verified=not args.include_unverified
                )
                real_x.extend(xs)
                real_y.extend(ys)

        all_x: list[np.ndarray] = list(real_x)
        all_y: list[int] = list(real_y)
        n_real = len(real_y)
        if args.synthetic_aug > 0:
            sx, sy = synthesize_kinematic_dataset(n_per_class=args.synthetic_aug, seed=42)
            all_x.extend(list(sx))
            all_y.extend(sy.tolist())

        if not all_x:
            raise SystemExit("没有可用训练样本；请先在 Studio 复核 perception.json 或启用 --include-unverified / --synthetic-aug")

        X = np.stack(all_x, axis=0)
        y = np.asarray(all_y, dtype=np.int64)
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(y))
        split = max(1, int(0.8 * len(y)))
        X_tr, y_tr = X[perm[:split]], y[perm[:split]]
        X_va, y_va = X[perm[split:]], y[perm[split:]]

        clf = SkeletonActionClassifier(input_dim=X.shape[1], hidden_dim=args.hidden, num_classes=len(ACTION_CLASSES))
        m = clf.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, epochs=args.epochs)
        out_p = Path(args.out)
        clf.save(out_p)
        print(
            f"[train-action-model] 保存至 {out_p} | real={n_real} total={len(y)} "
            f"| train_acc={m.train_acc:.3f} val_acc={m.val_acc:.3f} val_macro_f1={m.val_macro_f1:.3f}"
        )
        print(f"  class_counts: {m.class_counts}")
        return 0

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

    if args.cmd == "perceive":
        for r in rounds:
            perc = stage_perceive(
                paths,
                r,
                pose_mode=args.mode,
                device=args.device,
                action_model_path=Path(args.action_model) if args.action_model else None,
                use_cache_poses=not args.no_cache_poses,
            )
            print(f"  -> round_{r:02d}: {len(perc.events)} 个事件 ({paths.round_perception(r)})")
        return 0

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
            out = stage_render(paths, r, layout=args.layout, skeleton_overlay=args.skeleton_overlay)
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
