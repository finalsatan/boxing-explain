"""确定性状态机流水线编排模块（三区分离布局 + 幂等断点续跑 + 批量回合调度）。"""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .analyze import analyze_round
from .download import download, load_subtitles
from .fact_extractor import extract_round_facts, load_round_facts
from .linter import lint_analysis
from .planner import plan_round_timeline, save_timeline_plan
from .render import render_round
from .schemas import (
    AuditReport,
    NarrationManifest,
    Round,
    RoundAnalysis,
    RoundPhysicalFacts,
    Segmentation,
    TimelinePlan,
)
from .segment import segment as run_segment
from .tts import build_manifest_from_cache, load_narration_manifest, synthesize_round, collect_round_narration_tasks
from .artifacts import render_work_dir
from .verify import audit_round_video, check_scene_cuts_for_analysis


@dataclass(frozen=True)
class FightPaths:
    slug: str
    root: Path = Path(".")

    @property
    def fight_dir(self) -> Path:
        return self.root / "fights" / self.slug

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache" / self.slug

    @property
    def output_dir(self) -> Path:
        return self.root / "output" / self.slug

    @property
    def fight_meta(self) -> Path:
        return self.fight_dir / "fight.json"

    @property
    def context_json(self) -> Path:
        return self.fight_dir / "context.json"

    @property
    def segmentation_json(self) -> Path:
        return self.fight_dir / "segmentation.json"

    def round_dir_meta(self, round_num: int) -> Path:
        return self.fight_dir / "rounds" / f"round_{round_num:02d}"

    def round_analysis(self, round_num: int) -> Path:
        return self.round_dir_meta(round_num) / "analysis.json"

    def round_commentary_notes(self, round_num: int) -> Path:
        return self.round_dir_meta(round_num) / "commentary_notes.json"

    def round_cache(self, round_num: int) -> Path:
        return self.cache_dir / f"round_{round_num:02d}"

    def round_output(self, round_num: int, layout: str = "landscape") -> Path:
        suffix = "_vertical" if layout == "vertical" else ""
        return self.output_dir / f"round_{round_num:02d}{suffix}.mp4"

    def round_render_cache(self, round_num: int, layout: str = "landscape") -> Path:
        return render_work_dir(self.round_cache(round_num), layout)

    def resolve_round_video(self, round_num: int) -> tuple[Path, float]:
        """定位某回合的源视频与 time_offset（切片起点秒数）。"""
        rc = self.round_cache(round_num)
        for name in ("source_1080p.mp4", "source_720p.mp4", "source.mp4"):
            p = rc / name
            if p.exists():
                offset = self._read_time_offset(round_num, rc)
                return p, offset
        full = self.cache_dir / "video.mp4"
        if full.exists():
            return full, 0.0
        raise FileNotFoundError(
            f"未找到第 {round_num} 回合源视频（已检查 {rc}/source_*.mp4 与 {full}）"
        )

    def _read_time_offset(self, round_num: int, round_cache: Path) -> float:
        meta = round_cache / "source_meta.json"
        if meta.exists():
            data = json.loads(meta.read_text(encoding="utf-8"))
            if "time_offset" in data:
                return float(data["time_offset"])
        if self.fight_meta.exists():
            fdata = json.loads(self.fight_meta.read_text(encoding="utf-8"))
            rkey = f"round_{round_num:02d}"
            rinfo = fdata.get("rounds", {}).get(rkey, {})
            if isinstance(rinfo, dict):
                if "time_offset" in rinfo:
                    return float(rinfo["time_offset"])
                if "source_clip_offset" in rinfo:
                    return float(rinfo["source_clip_offset"])
        return 0.0

    def match_title(self) -> str:
        if self.fight_meta.exists():
            fdata = json.loads(self.fight_meta.read_text(encoding="utf-8"))
            if fdata.get("title"):
                return str(fdata["title"])
        if self.context_json.exists():
            cdata = json.loads(self.context_json.read_text(encoding="utf-8"))
            if cdata.get("match_title"):
                return str(cdata["match_title"])
        return self.slug

    def resolve_voice_clone(self, round_num: int) -> tuple[Path | None, str | None, str | None]:
        """若 fight.json 配置了克隆音色（如 qwen3_base:funny_uncle_clone），自动解析 ref_audio 与 ref_text。"""
        if not self.fight_meta.exists():
            return None, None, None
        fdata = json.loads(self.fight_meta.read_text(encoding="utf-8"))
        rinfo = fdata.get("rounds", {}).get(f"round_{round_num:02d}", {})
        voice_spec = (rinfo.get("tts_voice") if isinstance(rinfo, dict) else None) or fdata.get("tts_voice") or ""
        voice_spec = str(voice_spec)
        if "clone" in voice_spec:
            voices_dir = self.fight_dir / "voices"
            wavs = sorted(voices_dir.glob("*_ref.wav")) if voices_dir.exists() else []
            if wavs:
                wav = wavs[0]
                txt_p = wav.with_suffix(".txt")
                ref_txt = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else None
                return wav, ref_txt, voice_spec.split(":")[-1]
        if ":" in voice_spec:
            return None, None, voice_spec.split(":")[-1]
        return None, None, None


def parse_round_selector(spec: str, available: list[int]) -> list[int]:
    """解析回合选择器：'all'、'1,3,5' 或 '1-4'。"""
    s = spec.strip().lower()
    if s == "all":
        return sorted(set(available))
    chosen: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s), int(b_s)
            chosen.extend(range(min(a, b), max(a, b) + 1))
        else:
            chosen.append(int(part))
    return sorted(set(chosen))


def load_segmentation(paths: FightPaths) -> Segmentation:
    if not paths.segmentation_json.exists():
        raise FileNotFoundError(f"缺少回合切分文件: {paths.segmentation_json}")
    return Segmentation.model_validate_json(paths.segmentation_json.read_text(encoding="utf-8"))


def load_round_analysis(paths: FightPaths, round_num: int) -> RoundAnalysis:
    p = paths.round_analysis(round_num)
    if not p.exists():
        raise FileNotFoundError(f"缺少第 {round_num} 回合脚本: {p}")
    return RoundAnalysis.model_validate_json(p.read_text(encoding="utf-8"))


def stage_fetch(
    url: str,
    paths: FightPaths,
    *,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    max_height: int = 1080,
    log: Callable[[str], None] = print,
) -> dict:
    paths.fight_dir.mkdir(parents=True, exist_ok=True)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    log(f"[fetch] 下载视频与字幕到 {paths.cache_dir}")
    info = download(
        url,
        paths.cache_dir,
        cookies=cookies,
        cookies_from_browser=cookies_from_browser,
        max_height=max_height,
    )
    # 同步轻量元数据与字幕到 fights/<slug>/
    (paths.fight_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    for vtt in paths.cache_dir.glob("subs*.vtt"):
        dst = paths.fight_dir / vtt.name
        if not dst.exists():
            dst.write_bytes(vtt.read_bytes())
    return info


def stage_segment(paths: FightPaths, *, force: bool = False, log: Callable[[str], None] = print) -> Segmentation:
    if paths.segmentation_json.exists() and not force:
        log(f"[segment] 命中缓存 → {paths.segmentation_json}")
        return load_segmentation(paths)
    video = paths.cache_dir / "video.mp4"
    if not video.exists():
        raise FileNotFoundError(f"请先执行 fetch，未找到 {video}")
    cues = load_subtitles(paths.fight_dir) or load_subtitles(paths.cache_dir)
    info = json.loads((paths.fight_dir / "info.json").read_text(encoding="utf-8")) if (paths.fight_dir / "info.json").exists() else {}
    seg = run_segment(video, cues, paths.cache_dir, title=info.get("title", paths.slug), log=log)
    paths.segmentation_json.parent.mkdir(parents=True, exist_ok=True)
    paths.segmentation_json.write_text(seg.model_dump_json(indent=2), encoding="utf-8")
    return seg


def stage_analyze(
    paths: FightPaths,
    round_num: int,
    *,
    prepare_only: bool = False,
    force: bool = False,
    effort: str = "high",
    adapter: str = "claude",
    model_id: str | None = None,
    verifier_adapter: str | None = None,
    verifier_model_id: str | None = None,
    scan_fps: float = 3.0,
    max_reobserve: int = 2,
    agentic: bool = True,
    log: Callable[[str], None] = print,
) -> RoundAnalysis | Path:
    out_p = paths.round_analysis(round_num)
    if out_p.exists() and not force and not prepare_only:
        log(f"[analyze] 第 {round_num} 回合已存在 → {out_p}")
        return load_round_analysis(paths, round_num)
    seg = load_segmentation(paths)
    r_obj = next((r for r in seg.rounds if r.number == round_num), None)
    if r_obj is None:
        raise ValueError(f"segmentation.json 中不存在第 {round_num} 回合")
    video, time_offset = paths.resolve_round_video(round_num)
    cues = load_subtitles(paths.fight_dir) or load_subtitles(paths.cache_dir)
    return analyze_round(
        video,
        r_obj,
        seg.fighters,
        cues,
        paths.round_cache(round_num),
        out_p,
        time_offset=time_offset,
        context_path=paths.context_json,
        commentary_notes_path=paths.round_commentary_notes(round_num),
        prepare_only=prepare_only,
        effort=effort,
        agentic=agentic,
        adapter=adapter,  # type: ignore[arg-type]
        model_id=model_id,
        verifier_adapter=verifier_adapter,  # type: ignore[arg-type]
        verifier_model_id=verifier_model_id,
        scan_fps=scan_fps,
        max_reobserve=max_reobserve,
        log=log,
    )


def stage_facts(
    paths: FightPaths,
    round_num: int,
    *,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> RoundPhysicalFacts:
    """运动学/声学事实提取 Stage：产出 facts/facts.json + 0.125x 尾迹检验视频 + 1.0x 原声切片。"""
    rc = paths.round_cache(round_num)
    if not force:
        cached = load_round_facts(rc)
        if cached is not None:
            log(f"[facts] 命中缓存 → {rc / 'facts' / 'facts.json'}")
            return cached
    analysis = load_round_analysis(paths, round_num)
    video, time_offset = paths.resolve_round_video(round_num)
    log(f"[facts] 第 {round_num} 回合实测运动学/声学物理量 → {rc / 'facts'}")
    facts = extract_round_facts(video, analysis, rc, time_offset=time_offset)
    beats = [b for m in facts.moments for b in m.beats]
    log(
        f"[facts] 完成：{len(facts.moments)} 个精讲点 / {len(beats)} 拍实测"
        f"（建议等级：{', '.join(sorted({b.suggested_power_level for b in beats})) or '无'}）"
    )
    return facts


def stage_lint(
    paths: FightPaths,
    round_num: int,
    *,
    check_cuts: bool = True,
    log: Callable[[str], None] = print,
) -> list:
    analysis = load_round_analysis(paths, round_num)
    facts = load_round_facts(paths.round_cache(round_num))
    issues = lint_analysis(analysis, facts=facts)
    if facts is not None:
        log(f"[lint] 已加载实测物理事实 → {paths.round_cache(round_num) / 'facts' / 'facts.json'}")
    if check_cuts:
        try:
            video, time_offset = paths.resolve_round_video(round_num)
            for msg in check_scene_cuts_for_analysis(video, analysis, time_offset=time_offset):
                from .schemas import LintIssue
                issues.append(LintIssue(severity="warning", code="SCENE_CUT", location=f"round_{round_num:02d}", message=msg))
        except FileNotFoundError:
            pass
    log(f"[lint] 第 {round_num} 回合预检完成：{len(issues)} 条提示")
    return issues


def stage_tts(
    paths: FightPaths,
    round_num: int,
    *,
    backend: str | None = None,
    voice: str | None = None,
    force: bool = False,
    asr_check: bool = False,
    tts_python_cmd: str | None = None,
    log: Callable[[str], None] = print,
) -> NarrationManifest:
    """执行独立 TTS Stage；若指定 tts_python_cmd（如 py3.13 MLX 环境命令前缀），自动子进程桥接执行。"""
    _require_lint(paths, round_num)
    if tts_python_cmd:
        cmd = [
            *shlex.split(tts_python_cmd),
            "-m", "boxing_explain.cli", "tts", paths.slug,
            "--rounds", str(round_num),
            "--root", str(paths.root),
        ]
        if backend:
            cmd.extend(["--backend", backend])
        if voice:
            cmd.extend(["--voice", voice])
        if force:
            cmd.append("--force")
        if asr_check:
            cmd.append("--asr-check")
        log(f"[tts] 桥接外部环境执行: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        manifest = load_narration_manifest(paths.round_cache(round_num))
        if manifest is None:
            raise RuntimeError("外部 TTS Stage 执行完毕但未生成 narration/manifest.json")
        return manifest

    analysis = load_round_analysis(paths, round_num)
    ref_audio, ref_text, cfg_voice = (None, None, None) if voice else paths.resolve_voice_clone(round_num)
    eff_voice = voice or cfg_voice
    log(
        f"[tts] 批量合成第 {round_num} 回合配音（voice={eff_voice or 'auto'}"
        f"{', clone=' + ref_audio.name if ref_audio else ''}）→ {paths.round_cache(round_num) / 'narration'}"
    )
    return synthesize_round(
        analysis,
        paths.round_cache(round_num),
        backend=backend,
        voice=eff_voice,
        ref_audio=ref_audio,
        ref_text=ref_text,
        force=force,
        asr_check=asr_check,
    )


def stage_plan(
    paths: FightPaths,
    round_num: int,
    *,
    log: Callable[[str], None] = print,
) -> TimelinePlan:
    analysis = load_round_analysis(paths, round_num)
    rc = paths.round_cache(round_num)
    manifest = load_narration_manifest(rc) or build_manifest_from_cache(analysis, rc)
    if manifest is None:
        raise FileNotFoundError(f"请先执行 tts stage，未找到 {rc / 'narration' / 'manifest.json'}")
    _validate_manifest(analysis, manifest, rc)
    plan = plan_round_timeline(analysis, manifest)
    save_timeline_plan(plan, rc)
    status = "通过" if plan.ok else f"{len(plan.overflow_fixes)} 溢出 / {len(plan.timing_fixes)} 长定格 / {len(plan.blocking_errors)} 阻断 / {len(plan.warnings)} 告警"
    log(f"[plan] 第 {round_num} 回合时间轴规划完成（{status}）→ {rc / 'timeline_plan.json'}")
    return plan


def stage_render(
    paths: FightPaths,
    round_num: int,
    *,
    layout: str = "landscape",
    log: Callable[[str], None] = print,
) -> Path:
    _require_lint(paths, round_num)
    analysis = load_round_analysis(paths, round_num)
    video, time_offset = paths.resolve_round_video(round_num)
    rc = paths.round_cache(round_num)
    manifest = load_narration_manifest(rc)
    if manifest is None:
        raise FileNotFoundError("请先执行 tts，再执行 plan/render")
    _validate_manifest(analysis, manifest, rc)
    # 规划很轻；每次从当前脚本及配音重算，禁止复用过期 timeline_plan。
    plan = plan_round_timeline(analysis, manifest)
    save_timeline_plan(plan, rc)
    if not plan.renderable:
        keys = [f.key for f in [*plan.overflow_fixes, *plan.timing_fixes]]
        raise RuntimeError(f"渲染前时间轴门禁失败：{', '.join(keys + plan.blocking_errors)}；请精简台词并重跑 tts/plan")
    out_mp4 = paths.round_output(round_num, layout=layout)
    return render_round(
        video=video,
        analysis=analysis,
        round_dir=rc,
        out_video=out_mp4,
        match_title=paths.match_title(),
        layout=layout,
        time_offset=time_offset,
        manifest=manifest,
        plan=plan,
        log=log,
    )


def stage_audit(
    paths: FightPaths,
    round_num: int,
    *,
    layout: str = "landscape",
    log: Callable[[str], None] = print,
) -> AuditReport:
    analysis = load_round_analysis(paths, round_num)
    rc = paths.round_cache(round_num)
    out_mp4 = paths.round_output(round_num, layout=layout)
    if not out_mp4.exists():
        raise FileNotFoundError(f"成片不存在: {out_mp4}")
    manifest = load_narration_manifest(rc)
    report = audit_round_video(out_mp4, rc, analysis, manifest=manifest)
    log(
        f"[audit] 第 {round_num} 回合审计{'通过' if report.passed else '存在待处理项'}："
        f"warnings={len(report.warnings)}, listen={len(report.needs_human_listen)}, visual={len(report.needs_human_visual)}"
    )
    return report


def _require_lint(paths: FightPaths, round_num: int) -> None:
    errors = [i for i in stage_lint(paths, round_num, check_cuts=False, log=lambda _: None) if i.severity == "error"]
    if errors:
        raise RuntimeError("Pre-TTS/Render 门禁失败：" + "; ".join(f"{i.code} {i.location}: {i.message}" for i in errors))


def _validate_manifest(analysis: RoundAnalysis, manifest: NarrationManifest, rc: Path) -> None:
    for key, text, _ in collect_round_narration_tasks(analysis, rc):
        item = manifest.items.get(key)
        if item is None or item.text != text:
            raise RuntimeError(f"配音清单缺失或文本已过期：{key}，请重跑 tts")
        p = Path(item.audio_path)
        if not (p if p.is_absolute() else rc / p).exists():
            raise FileNotFoundError(f"配音文件不存在：{key}，请重跑 tts")
