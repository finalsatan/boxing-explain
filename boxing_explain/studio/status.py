"""Boxing Studio 纯函数状态引擎：句子索引、Lint 位置映射、阶段注册表与回合视图聚合。

无 HTTP、无子进程副作用；所有状态判定基于落盘文件内容与内容指纹（SHA-256），不以 mtime 为真值。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from ..artifacts import model_fingerprint
from ..evidence import EditMap, load_edit_map, map_source_to_output_ms, sha256_file
from ..fact_extractor import load_round_facts
from ..linter import lint_analysis
from ..pipeline import FightPaths, load_segmentation
from ..planner import plan_round_timeline
from ..pose_chirality import pose_backend_available
from ..schemas import (
    AuditReport,
    BeatPhysicalFacts,
    LintIssue,
    MomentBeat,
    MomentPhysicalFacts,
    NarrationManifest,
    RoundAnalysis,
    RoundPhysicalFacts,
    TimelinePlan,
)
from ..tts import collect_round_narration_tasks, load_narration_manifest

StageId = Literal["script", "facts", "lint", "tts", "plan", "render", "audit", "review"]
Status = Literal["missing", "waiting", "stale", "blocked", "warn", "ok"]
LineKind = Literal["live", "beat", "moment", "intro", "outro"]

_CONF_RANK = {"low": 0, "medium": 1, "high": 2}

_COMMENTARY_LOC_RE = re.compile(r"^commentary\[(\d+)\](?:@|$)")
_MOMENT_BEAT_LOC_RE = re.compile(r"^moment\[(\d+)\](?:\([^)]*\))?\.beat\[(\d+)\]$")
_MOMENT_LOC_RE = re.compile(r"^moment\[(\d+)\](?:\([^)]*\))?$")
_SEMANTIC_KEY_RE = re.compile(r"\b(live_\d+|moment_\d+(?:_b\d+)?|intro|outro)\b")

# 大文件（200MB+ mp4）SHA-256 缓存：仅以 (resolved_path, size, mtime_ns) 作缓存键，不以 mtime 作状态真值。
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}

# /api/fights 轮询用的回合摘要轻量 stat 签名缓存：任意关键产物增删或 size/mtime_ns 变更即自动失效。
_ROUND_SUMMARY_CACHE: dict[tuple[str, str, int, str], tuple[tuple, dict]] = {}


def cached_sha256_file(path: Path) -> str:
    st = path.stat()
    cache_key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    digest = _SHA256_CACHE.get(cache_key)
    if digest is None:
        digest = sha256_file(path)
        _SHA256_CACHE[cache_key] = digest
    return digest


def _rel_to_root(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _media_url(path: Path, root: Path) -> str:
    return "/media/" + _rel_to_root(path, root)


def _spoken_char_count(text: str) -> int:
    return len(re.sub(r"[\s，。！？；、：“”\"'（）()·—\-,.!?;:]", "", text))


# ---------- 核心数据模型 ----------


@dataclass(frozen=True)
class LineRef:
    key: str
    path: tuple[str | int, ...]
    kind: LineKind
    text: str
    source_start: float | None
    source_end: float | None
    moment_title: str | None = None
    beat_mode: str | None = None


class Issue(BaseModel):
    severity: Literal["error", "warning", "info"]
    stage: StageId
    code: str
    message: str
    key: str | None = None
    location: str = ""
    suggestion: str = ""


class StageState(BaseModel):
    stage: StageId
    status: Status
    summary: str
    issues: list[Issue] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    command: list[str] | None = None


class AudioFacts(BaseModel):
    url: str
    audio_path: str
    duration: float
    cps: float = 0.0
    tail_db: float | None = None
    asr_cer: float | None = None
    asr_tail_ok: bool | None = None
    needs_human_listen: bool = False


class LineView(BaseModel):
    key: str
    kind: LineKind
    path: list[str | int]
    text: str
    chars: int
    source_start: float | None = None
    source_end: float | None = None
    moment_title: str | None = None
    beat_mode: str | None = None
    audio: AudioFacts | None = None
    tts_fresh: bool = False
    schedule: dict | None = None
    max_chars: int | None = None
    output_ms: int | None = None
    issues: list[Issue] = Field(default_factory=list)
    actor: str | None = None
    hand: str | None = None
    power_level: str | None = None
    torso_view: str | None = None
    stationary_guard_hand: str | None = None
    hand_verified: bool | None = None
    play_speed: float | None = None
    claim_kind: str | None = None
    feet_visible: str | None = None
    physics: dict | None = None
    moment_slow8x_url: str | None = None
    moment_audio_1x_url: str | None = None


# ---------- 句子索引与位置映射 ----------


def _active_moments_indexed(
    analysis: RoundAnalysis, *, min_confidence: str = "medium"
) -> list[tuple[int, int]]:
    """返回 [(raw_moment_0based_idx, narration_1based_idx), ...]，顺序与 collect_round_narration_tasks 一致。"""
    min_rank = _CONF_RANK.get(min_confidence, 1)
    eligible = [
        (raw_idx, m)
        for raw_idx, m in enumerate(analysis.moments)
        if m.enabled and _CONF_RANK.get(m.confidence, 0) >= min_rank
    ]
    eligible.sort(key=lambda pair: pair[1].end)
    return [(raw_idx, n_idx) for n_idx, (raw_idx, _) in enumerate(eligible, 1)]


def line_index(analysis: RoundAnalysis, *, min_confidence: str = "medium") -> list[LineRef]:
    """构建全系统唯一句子索引，直接复用 tts.collect_round_narration_tasks 的键规则与顺序。"""
    tasks = collect_round_narration_tasks(analysis, Path("."), min_confidence=min_confidence)
    meta: dict[str, tuple[tuple[str | int, ...], LineKind, float | None, float | None, str | None, str | None]] = {}

    if analysis.commentary:
        for i, line in enumerate(analysis.commentary, 1):
            meta[f"live_{i:02d}"] = (("commentary", i - 1), "live", line.start, None, None, None)
    else:
        meta["intro"] = (("intro_narration",), "intro", analysis.start, None, None, None)

    for raw_idx, n_idx in _active_moments_indexed(analysis, min_confidence=min_confidence):
        m = analysis.moments[raw_idx]
        if m.beats:
            for b_idx, b in enumerate(m.beats, 1):
                meta[f"moment_{n_idx:02d}_b{b_idx:02d}"] = (
                    ("moments", raw_idx, "beats", b_idx - 1),
                    "beat",
                    b.start,
                    b.end,
                    m.title,
                    b.mode,
                )
        else:
            meta[f"moment_{n_idx:02d}"] = (
                ("moments", raw_idx, "narration"),
                "moment",
                m.start,
                m.end,
                m.title,
                None,
            )

    if analysis.outro_narration and analysis.outro_narration.strip():
        meta["outro"] = (("outro_narration",), "outro", analysis.end, None, None, None)

    refs: list[LineRef] = []
    for key, text, _ in tasks:
        path, kind, s_start, s_end, m_title, b_mode = meta[key]
        refs.append(
            LineRef(
                key=key,
                path=path,
                kind=kind,
                text=text,
                source_start=s_start,
                source_end=s_end,
                moment_title=m_title,
                beat_mode=b_mode,
            )
        )
    return refs


def lint_location_to_key(
    location: str, analysis: RoundAnalysis, *, min_confidence: str = "medium"
) -> str | None:
    """将 linter.py 产出的 location 字符串映射为语义键（或 None 表示回合级）。"""
    loc = location.strip()
    if not loc or loc.startswith("round_"):
        return None
    if loc == "outro":
        return "outro"
    if loc == "intro":
        return "intro"

    m_comm = _COMMENTARY_LOC_RE.match(loc)
    if m_comm:
        idx = int(m_comm.group(1))
        if 1 <= idx <= len(analysis.commentary):
            return f"live_{idx:02d}"
        return None

    raw_to_narr = dict(_active_moments_indexed(analysis, min_confidence=min_confidence))

    m_beat = _MOMENT_BEAT_LOC_RE.match(loc)
    if m_beat:
        raw_1based = int(m_beat.group(1))
        beat_1based = int(m_beat.group(2))
        n_idx = raw_to_narr.get(raw_1based - 1)
        if n_idx is None:
            return None
        return f"moment_{n_idx:02d}_b{beat_1based:02d}"

    m_mom = _MOMENT_LOC_RE.match(loc)
    if m_mom:
        raw_1based = int(m_mom.group(1))
        n_idx = raw_to_narr.get(raw_1based - 1)
        if n_idx is None:
            return None
        return f"moment_{n_idx:02d}"

    return None


def _extract_semantic_key(text: str, valid_keys: set[str] | None = None) -> str | None:
    for m in _SEMANTIC_KEY_RE.finditer(text):
        k = m.group(1)
        if valid_keys is None or k in valid_keys:
            return k
    return None


# ---------- 回合上下文加载 ----------


@dataclass
class RoundCtx:
    paths: FightPaths
    round_num: int
    layout: str = "landscape"
    analysis: RoundAnalysis | None = None
    analysis_error: str | None = None
    analysis_sha256: str | None = None
    lines: list[LineRef] = field(default_factory=list)
    facts: RoundPhysicalFacts | None = None
    facts_error: str | None = None
    manifest: NarrationManifest | None = None
    manifest_error: str | None = None
    lint_issues: list[LintIssue] = field(default_factory=list)
    plan: TimelinePlan | None = None
    render_manifest: dict | None = None
    video_sha256: str | None = None
    edit_map: EditMap | None = None
    audit_report: AuditReport | None = None
    review_completion: dict | None = None
    tts_stale_keys: list[str] = field(default_factory=list)
    tts_ready: bool = False
    render_fresh: bool = False

    @property
    def root(self) -> Path:
        return self.paths.root

    @property
    def round_cache(self) -> Path:
        return self.paths.round_cache(self.round_num)

    @property
    def render_cache(self) -> Path:
        return self.paths.round_render_cache(self.round_num, self.layout)

    @property
    def output_video(self) -> Path:
        return self.paths.round_output(self.round_num, self.layout)


def _compute_tts_staleness(
    analysis: RoundAnalysis, manifest: NarrationManifest | None, round_cache: Path
) -> list[str]:
    if manifest is None:
        return [k for k, _, _ in collect_round_narration_tasks(analysis, round_cache)]
    stale: list[str] = []
    for key, text, _ in collect_round_narration_tasks(analysis, round_cache):
        item = manifest.items.get(key)
        if item is None or item.text != text:
            stale.append(key)
            continue
        ap = Path(item.audio_path)
        full_ap = ap if ap.is_absolute() else round_cache / ap
        if not full_ap.exists():
            stale.append(key)
    return stale


def load_round_ctx(
    paths: FightPaths,
    round_num: int,
    *,
    layout: str = "landscape",
    analysis_override: RoundAnalysis | None = None,
) -> RoundCtx:
    """一次性加载单回合所有落盘产物并计算实时派生状态（lint / plan）。"""
    ctx = RoundCtx(paths=paths, round_num=round_num, layout=layout)
    rc = ctx.round_cache
    wc = ctx.render_cache

    if analysis_override is not None:
        ctx.analysis = analysis_override
    else:
        ap = paths.round_analysis(round_num)
        if ap.exists():
            try:
                ctx.analysis = RoundAnalysis.model_validate_json(ap.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                ctx.analysis_error = f"{type(exc).__name__}: {exc}"

    if ctx.analysis is not None:
        ctx.analysis_sha256 = model_fingerprint(ctx.analysis)
        ctx.lines = line_index(ctx.analysis)

    # facts
    facts_p = rc / "facts" / "facts.json"
    if facts_p.exists():
        try:
            ctx.facts = load_round_facts(rc)
        except Exception as exc:  # noqa: BLE001
            ctx.facts_error = f"{type(exc).__name__}: {exc}"

    # lint (实时计算)
    if ctx.analysis is not None:
        ctx.lint_issues = lint_analysis(ctx.analysis, facts=ctx.facts)

    # tts manifest
    manifest_p = rc / "narration" / "manifest.json"
    if manifest_p.exists():
        try:
            ctx.manifest = load_narration_manifest(rc)
        except Exception as exc:  # noqa: BLE001
            ctx.manifest_error = f"{type(exc).__name__}: {exc}"

    if ctx.analysis is not None and ctx.manifest is not None:
        ctx.tts_stale_keys = _compute_tts_staleness(ctx.analysis, ctx.manifest, rc)
        ctx.tts_ready = len(ctx.tts_stale_keys) == 0

    # plan (实时计算，当 tts 就绪时)
    if ctx.analysis is not None and ctx.manifest is not None and ctx.tts_ready:
        ctx.plan = plan_round_timeline(ctx.analysis, ctx.manifest)

    # render output + render_manifest + edit_map
    if ctx.output_video.exists():
        ctx.video_sha256 = cached_sha256_file(ctx.output_video)

    rm_p = wc / "render_manifest.json"
    if rm_p.exists():
        try:
            ctx.render_manifest = json.loads(rm_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            ctx.render_manifest = None

    ctx.render_fresh = (
        ctx.output_video.exists()
        and ctx.render_manifest is not None
        and ctx.analysis_sha256 is not None
        and ctx.video_sha256 is not None
        and ctx.tts_ready
        and ctx.render_manifest.get("analysis_sha256") == ctx.analysis_sha256
        and ctx.render_manifest.get("video_sha256") == ctx.video_sha256
    )

    em_p = wc / "edit_map.json"
    if em_p.exists():
        try:
            ctx.edit_map = load_edit_map(em_p)
        except Exception:  # noqa: BLE001
            ctx.edit_map = None

    # audit_report
    ar_p = wc / "audit_report.json"
    if ar_p.exists():
        try:
            ctx.audit_report = AuditReport.model_validate_json(ar_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            ctx.audit_report = None

    # review_completion
    rev_p = wc / "review_completion.json"
    if rev_p.exists():
        try:
            ctx.review_completion = json.loads(rev_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            ctx.review_completion = None

    return ctx


# ---------- 阶段注册表（STAGES） ----------


def _stage_script(ctx: RoundCtx) -> StageState:
    ap = ctx.paths.round_analysis(ctx.round_num)
    artifacts = [_rel_to_root(ap, ctx.root)] if ap.exists() else []
    if not ap.exists():
        return StageState(stage="script", status="missing", summary="缺少 analysis.json", artifacts=artifacts)
    if ctx.analysis_error is not None or ctx.analysis is None:
        return StageState(
            stage="script",
            status="blocked",
            summary="analysis.json 解析失败",
            issues=[Issue(severity="error", stage="script", code="PARSE_ERROR", message=ctx.analysis_error or "解析失败")],
            artifacts=artifacts,
        )
    active_m = _active_moments_indexed(ctx.analysis)
    return StageState(
        stage="script",
        status="ok",
        summary=f"已就绪（{len(ctx.analysis.commentary)} 句伴随 / {len(active_m)} 个精讲 / {len(ctx.lines)} 条配音）",
        artifacts=artifacts,
    )


def _facts_matches_analysis(analysis: RoundAnalysis, facts: RoundPhysicalFacts) -> bool:
    enabled = [m for m in analysis.moments if m.enabled]
    if len(enabled) != len(facts.moments):
        return False
    for m, fm in zip(enabled, facts.moments):
        if abs(m.start - fm.start) > 0.05 or abs(m.end - fm.end) > 0.05:
            return False
        if len(m.beats) != len(fm.beats):
            return False
        for b, fb in zip(m.beats, fm.beats):
            b_end = b.end if b.end is not None else b.start
            if abs(b.start - fb.start) > 0.05 or abs(b_end - fb.end) > 0.05:
                return False
    return True


def _stage_facts(ctx: RoundCtx) -> StageState:
    cmd = ["facts", ctx.paths.slug, "--rounds", str(ctx.round_num), "--force"]
    facts_p = ctx.round_cache / "facts" / "facts.json"
    artifacts = [_rel_to_root(facts_p, ctx.root)] if facts_p.exists() else []
    if ctx.analysis is None:
        return StageState(stage="facts", status="waiting", summary="等待脚本就绪", command=cmd)
    if ctx.facts_error is not None:
        return StageState(
            stage="facts",
            status="blocked",
            summary="facts.json 解析失败",
            issues=[Issue(severity="error", stage="facts", code="PARSE_ERROR", message=ctx.facts_error)],
            artifacts=artifacts,
            command=cmd,
        )
    if ctx.facts is None:
        return StageState(stage="facts", status="missing", summary="未提取物理事实（可选）", command=cmd)
    if not _facts_matches_analysis(ctx.analysis, ctx.facts):
        return StageState(
            stage="facts",
            status="stale",
            summary="精讲时间窗与当前脚本不一致，需重新提取",
            artifacts=artifacts,
            command=cmd,
        )
    beats_n = sum(len(m.beats) for m in ctx.facts.moments)
    return StageState(
        stage="facts",
        status="ok",
        summary=f"已实测 {len(ctx.facts.moments)} 个精讲 / {beats_n} 拍",
        artifacts=artifacts,
        command=cmd,
    )


def _stage_lint(ctx: RoundCtx) -> StageState:
    cmd = ["lint", ctx.paths.slug, "--rounds", str(ctx.round_num)]
    if ctx.analysis is None:
        return StageState(stage="lint", status="waiting", summary="等待脚本就绪", command=cmd)
    issues: list[Issue] = []
    for li in ctx.lint_issues:
        issues.append(
            Issue(
                severity=li.severity,
                stage="lint",
                code=li.code,
                message=li.message,
                key=lint_location_to_key(li.location, ctx.analysis),
                location=li.location,
                suggestion=li.suggestion,
            )
        )
    n_err = sum(1 for i in issues if i.severity == "error")
    n_warn = sum(1 for i in issues if i.severity == "warning")
    if n_err:
        return StageState(
            stage="lint",
            status="blocked",
            summary=f"{n_err} 个错误，{n_warn} 个警告",
            issues=issues,
            command=cmd,
        )
    if n_warn:
        return StageState(
            stage="lint",
            status="warn",
            summary=f"{n_warn} 个警告",
            issues=issues,
            command=cmd,
        )
    return StageState(stage="lint", status="ok", summary="预检通过", command=cmd)


def _stage_tts(ctx: RoundCtx) -> StageState:
    cmd = ["tts", ctx.paths.slug, "--rounds", str(ctx.round_num)]
    manifest_p = ctx.round_cache / "narration" / "manifest.json"
    artifacts = [_rel_to_root(manifest_p, ctx.root)] if manifest_p.exists() else []
    if ctx.analysis is None:
        return StageState(stage="tts", status="waiting", summary="等待脚本就绪", command=cmd)
    if ctx.manifest_error is not None:
        return StageState(
            stage="tts",
            status="blocked",
            summary="narration/manifest.json 解析失败",
            issues=[Issue(severity="error", stage="tts", code="PARSE_ERROR", message=ctx.manifest_error)],
            artifacts=artifacts,
            command=cmd,
        )
    if ctx.manifest is None:
        return StageState(stage="tts", status="missing", summary="尚未合成配音", command=cmd)

    if ctx.tts_stale_keys:
        preview = ", ".join(ctx.tts_stale_keys[:5])
        if len(ctx.tts_stale_keys) > 5:
            preview += f" 等 {len(ctx.tts_stale_keys)} 句"
        issues = [
            Issue(
                severity="warning",
                stage="tts",
                code="TTS_STALE",
                key=k,
                location=k,
                message=f"配音 {k} 文本已变更或音频文件缺失，需增量重合成",
            )
            for k in ctx.tts_stale_keys
        ]
        return StageState(
            stage="tts",
            status="stale",
            summary=f"{len(ctx.tts_stale_keys)} 句配音已过期：{preview}",
            issues=issues,
            artifacts=artifacts,
            command=cmd,
        )

    issues = []
    for ref in ctx.lines:
        item = ctx.manifest.items.get(ref.key)
        if item is None:
            continue
        if item.needs_human_listen:
            detail = f"tail_db={item.tail_db:.1f}dB" if item.tail_db is not None else "需人工复听"
            issues.append(
                Issue(
                    severity="warning",
                    stage="tts",
                    code="NEEDS_HUMAN_LISTEN",
                    key=ref.key,
                    location=ref.key,
                    message=f"配音 {ref.key} 标记需人工复听（{detail}）",
                )
            )
        if item.asr_tail_ok is False:
            issues.append(
                Issue(
                    severity="warning",
                    stage="tts",
                    code="ASR_TAIL_FAIL",
                    key=ref.key,
                    location=ref.key,
                    message=f"配音 {ref.key} ASR 尾字校验未通过（CER={item.asr_cer}）",
                )
            )
    if issues:
        return StageState(
            stage="tts",
            status="warn",
            summary=f"{len(issues)} 句配音存在复听/尾字告警",
            issues=issues,
            artifacts=artifacts,
            command=cmd,
        )
    return StageState(
        stage="tts",
        status="ok",
        summary=f"{len(ctx.lines)} 句配音就绪（{ctx.manifest.backend}/{ctx.manifest.voice}）",
        artifacts=artifacts,
        command=cmd,
    )


def _stage_plan(ctx: RoundCtx) -> StageState:
    cmd = ["plan", ctx.paths.slug, "--rounds", str(ctx.round_num)]
    plan_p = ctx.round_cache / "timeline_plan.json"
    artifacts = [_rel_to_root(plan_p, ctx.root)] if plan_p.exists() else []
    if ctx.analysis is None or not ctx.tts_ready or ctx.plan is None:
        return StageState(stage="plan", status="waiting", summary="等待配音就绪", artifacts=artifacts, command=cmd)

    plan = ctx.plan
    valid_keys = {r.key for r in ctx.lines}
    issues: list[Issue] = []

    for fx in plan.overflow_fixes:
        issues.append(
            Issue(
                severity="error",
                stage="plan",
                code="OVERFLOW",
                key=fx.key,
                location=fx.key,
                message=f"原速段 {fx.seg_index} 配音 {fx.audio_duration:.2f}s > 可用 {fx.available_duration:.2f}s",
                suggestion=f"建议精简至 ≤{fx.suggested_max_chars} 字",
            )
        )
    for fx in plan.timing_fixes:
        issues.append(
            Issue(
                severity="error",
                stage="plan",
                code="LONG_HOLD",
                key=fx.key,
                location=fx.key,
                message=f"定格 {fx.hold_duration:.2f}s > 上限 {fx.max_hold_duration:.2f}s：{fx.message}",
                suggestion=f"建议精简至 ≤{fx.suggested_max_chars} 字",
            )
        )
    for msg in plan.blocking_errors:
        issues.append(
            Issue(
                severity="error",
                stage="plan",
                code="PLAN_BLOCKED",
                key=_extract_semantic_key(msg, valid_keys),
                message=msg,
            )
        )
    for msg in plan.warnings:
        issues.append(
            Issue(
                severity="warning",
                stage="plan",
                code="PLAN_WARN",
                key=_extract_semantic_key(msg, valid_keys),
                message=msg,
            )
        )

    if not plan.renderable:
        parts = []
        if plan.overflow_fixes:
            parts.append(f"{len(plan.overflow_fixes)} 溢出")
        if plan.timing_fixes:
            parts.append(f"{len(plan.timing_fixes)} 长定格")
        if plan.blocking_errors:
            parts.append(f"{len(plan.blocking_errors)} 阻断")
        return StageState(
            stage="plan",
            status="blocked",
            summary="排轴阻断：" + " / ".join(parts),
            issues=issues,
            artifacts=artifacts,
            command=cmd,
        )
    if plan.warnings:
        return StageState(
            stage="plan",
            status="warn",
            summary=f"可渲染，{len(plan.warnings)} 条节奏警告",
            issues=issues,
            artifacts=artifacts,
            command=cmd,
        )
    return StageState(
        stage="plan",
        status="ok",
        summary=f"排轴通过（{len(plan.live_segments)} 原速段 / {len(plan.moments)} 精讲）",
        artifacts=artifacts,
        command=cmd,
    )


def _stage_render(ctx: RoundCtx) -> StageState:
    cmd = ["render", ctx.paths.slug, "--rounds", str(ctx.round_num), "--layout", ctx.layout]
    artifacts: list[str] = []
    if ctx.output_video.exists():
        artifacts.append(_rel_to_root(ctx.output_video, ctx.root))
    rm_p = ctx.render_cache / "render_manifest.json"
    if rm_p.exists():
        artifacts.append(_rel_to_root(rm_p, ctx.root))

    if ctx.analysis is None:
        return StageState(stage="render", status="waiting", summary="等待脚本就绪", artifacts=artifacts, command=cmd)
    if not ctx.output_video.exists():
        return StageState(stage="render", status="missing", summary="尚未渲染成片", artifacts=artifacts, command=cmd)
    if ctx.render_manifest is None:
        return StageState(
            stage="render",
            status="stale",
            summary="缺少 render_manifest.json，无法确认成片与脚本一致",
            artifacts=artifacts,
            command=cmd,
        )
    reasons: list[str] = []
    if ctx.render_manifest.get("analysis_sha256") != ctx.analysis_sha256:
        reasons.append("脚本已修改")
    if ctx.render_manifest.get("video_sha256") != ctx.video_sha256:
        reasons.append("成片文件与渲染记录指纹不符")
    if not ctx.tts_ready:
        reasons.append("配音已过期")
    if reasons:
        return StageState(
            stage="render",
            status="stale",
            summary="成片已过期：" + "、".join(reasons),
            artifacts=artifacts,
            command=cmd,
        )
    size_mb = ctx.output_video.stat().st_size / (1024 * 1024)
    return StageState(
        stage="render",
        status="ok",
        summary=f"成片已最新（{size_mb:.1f} MB）",
        artifacts=artifacts,
        command=cmd,
    )


def _stage_audit(ctx: RoundCtx) -> StageState:
    cmd = ["audit", ctx.paths.slug, "--rounds", str(ctx.round_num), "--layout", ctx.layout]
    ar_p = ctx.render_cache / "audit_report.json"
    artifacts = [_rel_to_root(ar_p, ctx.root)] if ar_p.exists() else []
    if not ctx.output_video.exists():
        return StageState(stage="audit", status="waiting", summary="等待成片渲染", artifacts=artifacts, command=cmd)
    if ctx.audit_report is None:
        return StageState(stage="audit", status="missing", summary="尚未执行成片审计", artifacts=artifacts, command=cmd)

    rep = ctx.audit_report
    stale_reasons: list[str] = []
    if rep.video_sha256 != (ctx.video_sha256 or ""):
        stale_reasons.append("成片指纹不一致")
    if ctx.analysis_sha256 and rep.analysis_sha256 != ctx.analysis_sha256:
        stale_reasons.append("脚本指纹不一致")
    if stale_reasons:
        return StageState(
            stage="audit",
            status="stale",
            summary="审计报告已过期：" + "、".join(stale_reasons),
            artifacts=artifacts,
            command=cmd,
        )

    valid_keys = {r.key for r in ctx.lines}
    issues: list[Issue] = []
    for w in rep.warnings:
        issues.append(
            Issue(
                severity="warning",
                stage="audit",
                code="AUDIT_WARN",
                key=_extract_semantic_key(w, valid_keys),
                message=w,
            )
        )
    if issues or any(i.severity == "error" for i in rep.lint_issues):
        return StageState(
            stage="audit",
            status="warn",
            summary=f"{len(issues)} 条自动审计告警（{rep.width}x{rep.height}, {rep.duration:.1f}s）",
            issues=issues,
            artifacts=artifacts,
            command=cmd,
        )
    return StageState(
        stage="audit",
        status="ok",
        summary=f"自动审计通过（{rep.width}x{rep.height}, {rep.duration:.1f}s）",
        artifacts=artifacts,
        command=cmd,
    )


def _stage_review(ctx: RoundCtx) -> StageState:
    rev_p = ctx.render_cache / "review_completion.json"
    artifacts = [_rel_to_root(rev_p, ctx.root)] if rev_p.exists() else []
    if not ctx.output_video.exists():
        return StageState(stage="review", status="waiting", summary="等待成片渲染", artifacts=artifacts)
    if ctx.review_completion is None:
        return StageState(stage="review", status="missing", summary="尚未登记人工审核", artifacts=artifacts)

    rec = ctx.review_completion
    if (
        rec.get("video_sha256") != ctx.video_sha256
        or (ctx.analysis_sha256 and rec.get("analysis_sha256") != ctx.analysis_sha256)
    ):
        return StageState(
            stage="review",
            status="stale",
            summary="人工审核记录指纹已过期，需重新实听/目检",
            artifacts=artifacts,
        )

    audio_ok = bool(rec.get("audio_listened"))
    visual_ok = bool(rec.get("visual_reviewed"))
    reviewer = str(rec.get("reviewer") or "").strip()
    if audio_ok and visual_ok and reviewer:
        return StageState(
            stage="review",
            status="ok",
            summary=f"已完成人工审核（{reviewer}）",
            artifacts=artifacts,
        )
    missing_items = []
    if not audio_ok:
        missing_items.append("实听")
    if not visual_ok:
        missing_items.append("目检")
    return StageState(
        stage="review",
        status="waiting",
        summary="待完成：" + "、".join(missing_items),
        artifacts=artifacts,
    )


STAGES: list[tuple[StageId, Callable[[RoundCtx], StageState]]] = [
    ("script", _stage_script),
    ("facts", _stage_facts),
    ("lint", _stage_lint),
    ("tts", _stage_tts),
    ("plan", _stage_plan),
    ("render", _stage_render),
    ("audit", _stage_audit),
    ("review", _stage_review),
]


def evaluate_stages(ctx: RoundCtx) -> list[StageState]:
    return [fn(ctx) for _, fn in STAGES]


# ---------- 回合详情与预检聚合 ----------


def _resolve_output_ms(
    ref: LineRef,
    edit_map: EditMap | None,
    schedule_entry: dict | None,
    seg_start: float | None,
) -> int | None:
    if edit_map is None:
        return None
    if ref.kind == "outro":
        for seg in edit_map.segments:
            if seg.kind == "outro":
                return seg.output_start_ms
        return None
    if ref.kind == "intro":
        for seg in edit_map.segments:
            if seg.kind == "intro":
                return seg.output_start_ms
        return None
    if ref.source_start is None:
        return None

    if ref.kind == "live":
        src_s = ref.source_start
        if schedule_entry is not None and seg_start is not None:
            src_s = seg_start + float(schedule_entry["rel_start"])
        src_ms = int(round(src_s * 1000))
        hits = map_source_to_output_ms(edit_map, src_ms, prefer_kind="live")
        if not hits:
            hits = map_source_to_output_ms(edit_map, src_ms)
        return hits[0] if hits else None

    src_ms = int(round(ref.source_start * 1000))
    if ref.kind == "beat" and ref.beat_mode in ("slow", "step", "freeze"):
        hits = map_source_to_output_ms(edit_map, src_ms, prefer_kind=ref.beat_mode)
        if hits:
            return hits[0]
    hits = map_source_to_output_ms(edit_map, src_ms)
    if hits:
        # 优先选择非 live 段（即精讲回放位置）
        live_hits = set(map_source_to_output_ms(edit_map, src_ms, prefer_kind="live"))
        non_live = [h for h in hits if h not in live_hits]
        return non_live[0] if non_live else hits[0]
    return None


def _match_moment_facts(
    analysis: RoundAnalysis, raw_idx: int, facts: RoundPhysicalFacts | None
) -> MomentPhysicalFacts | None:
    """按 (start, end) 容差 <= 0.05s 匹配 MomentPhysicalFacts，未命中则按原始 enabled 序号回退。"""
    if facts is None or raw_idx < 0 or raw_idx >= len(analysis.moments):
        return None
    m = analysis.moments[raw_idx]
    for fm in facts.moments:
        if abs(fm.start - m.start) <= 0.05 and abs(fm.end - m.end) <= 0.05:
            return fm
    if m.enabled:
        enabled_raw_idx = sum(1 for mm in analysis.moments[: raw_idx + 1] if mm.enabled)
        for fm in facts.moments:
            if fm.moment_index == enabled_raw_idx:
                return fm
    return None


def _match_beat_facts(
    beat: MomentBeat, beat_1based: int, mf: MomentPhysicalFacts | None
) -> BeatPhysicalFacts | None:
    if mf is None or beat.mode == "freeze":
        return None
    by_idx: BeatPhysicalFacts | None = None
    for fb in mf.beats:
        if fb.beat_index == beat_1based:
            by_idx = fb
            if beat.end is None or (abs(fb.start - beat.start) <= 0.05 and abs(fb.end - beat.end) <= 0.05):
                return fb
    if beat.end is not None:
        for fb in mf.beats:
            if abs(fb.start - beat.start) <= 0.05 and abs(fb.end - beat.end) <= 0.05:
                return fb
    return by_idx


def _beat_physics_dict(beat: MomentBeat, bf: BeatPhysicalFacts | None) -> dict | None:
    if bf is None:
        return None
    data = bf.model_dump(mode="json")
    data["dwell_conflict"] = bool(
        bf.contact_dwell_ms >= 200
        and bf.impact_transient_db < 5.5
        and beat.power_level == "heavy_power"
    )
    data["hand_conflict"] = bool(
        bf.dominant_hand in ("left", "right")
        and beat.hand in ("left", "right")
        and bf.dominant_hand != beat.hand
    )
    return data


def _resolve_moment_fact_urls(
    mf: MomentPhysicalFacts | None, round_cache: Path, root: Path
) -> tuple[str | None, str | None]:
    if mf is None:
        return None, None
    slow8x_url: str | None = None
    audio_1x_url: str | None = None
    if mf.slow8x_video:
        sp = Path(mf.slow8x_video)
        full_sp = sp if sp.is_absolute() else round_cache / sp
        if full_sp.is_file():
            slow8x_url = _media_url(full_sp, root)
    if mf.audio_1x:
        ap = Path(mf.audio_1x)
        full_ap = ap if ap.is_absolute() else round_cache / ap
        if full_ap.is_file():
            audio_1x_url = _media_url(full_ap, root)
    return slow8x_url, audio_1x_url


def _build_line_views(ctx: RoundCtx, stages: list[StageState]) -> list[LineView]:
    if ctx.analysis is None:
        return []
    rc = ctx.round_cache
    stale_set = set(ctx.tts_stale_keys)

    # schedule & max_chars from plan
    schedule_by_key: dict[str, tuple[dict, float | None]] = {}
    max_chars_by_key: dict[str, int] = {}
    if ctx.plan is not None:
        for seg in ctx.plan.live_segments:
            for sc in seg.scheduled:
                schedule_by_key[sc.key] = (sc.model_dump(mode="json"), seg.start)
        for mp in ctx.plan.moments:
            for bt in mp.beats:
                schedule_by_key[bt.key] = (bt.model_dump(mode="json"), None)
        for fx in ctx.plan.overflow_fixes:
            max_chars_by_key[fx.key] = fx.suggested_max_chars
        for fx in ctx.plan.timing_fixes:
            max_chars_by_key[fx.key] = min(max_chars_by_key.get(fx.key, fx.suggested_max_chars), fx.suggested_max_chars)

    # collect issues by key
    issues_by_key: dict[str, list[Issue]] = {r.key: [] for r in ctx.lines}
    for st in stages:
        for iss in st.issues:
            if iss.key is None:
                continue
            if iss.key in issues_by_key:
                issues_by_key[iss.key].append(iss)
            elif f"{iss.key}_b01" in issues_by_key:
                issues_by_key[f"{iss.key}_b01"].append(iss)

    moment_facts_cache: dict[int, tuple[MomentPhysicalFacts | None, str | None, str | None]] = {}

    def _moment_facts_info(raw_idx: int) -> tuple[MomentPhysicalFacts | None, str | None, str | None]:
        cached = moment_facts_cache.get(raw_idx)
        if cached is None:
            mf = _match_moment_facts(ctx.analysis, raw_idx, ctx.facts)  # type: ignore[arg-type]
            slow_u, aud_u = _resolve_moment_fact_urls(mf, rc, ctx.root)
            cached = (mf, slow_u, aud_u)
            moment_facts_cache[raw_idx] = cached
        return cached

    edit_map = ctx.edit_map if ctx.render_fresh else None
    views: list[LineView] = []
    for ref in ctx.lines:
        audio_facts: AudioFacts | None = None
        if ctx.manifest is not None and ref.key in ctx.manifest.items:
            item = ctx.manifest.items[ref.key]
            ap = Path(item.audio_path)
            full_ap = ap if ap.is_absolute() else rc / ap
            if full_ap.exists():
                audio_facts = AudioFacts(
                    url=_media_url(full_ap, ctx.root),
                    audio_path=_rel_to_root(full_ap, ctx.root),
                    duration=item.duration,
                    cps=item.cps,
                    tail_db=item.tail_db,
                    asr_cer=item.asr_cer,
                    asr_tail_ok=item.asr_tail_ok,
                    needs_human_listen=item.needs_human_listen,
                )

        sched_pair = schedule_by_key.get(ref.key)
        sched_dict = sched_pair[0] if sched_pair else None
        seg_start = sched_pair[1] if sched_pair else None

        extra: dict = {}
        if ref.kind == "beat" and len(ref.path) == 4 and ref.path[0] == "moments":
            raw_idx = int(ref.path[1])
            b_idx0 = int(ref.path[3])
            m = ctx.analysis.moments[raw_idx]
            b = m.beats[b_idx0]
            mf, slow_u, aud_u = _moment_facts_info(raw_idx)
            bf = _match_beat_facts(b, b_idx0 + 1, mf)
            extra = {
                "actor": b.actor or m.actor,
                "hand": b.hand,
                "power_level": b.power_level,
                "torso_view": b.torso_view,
                "stationary_guard_hand": b.stationary_guard_hand,
                "hand_verified": b.hand_verified,
                "play_speed": b.play_speed,
                "claim_kind": b.claim_kind,
                "feet_visible": b.feet_visible,
                "physics": _beat_physics_dict(b, bf),
                "moment_slow8x_url": slow_u,
                "moment_audio_1x_url": aud_u,
            }
        elif ref.kind == "moment" and len(ref.path) >= 2 and ref.path[0] == "moments":
            raw_idx = int(ref.path[1])
            m = ctx.analysis.moments[raw_idx]
            _, slow_u, aud_u = _moment_facts_info(raw_idx)
            extra = {
                "actor": m.actor,
                "moment_slow8x_url": slow_u,
                "moment_audio_1x_url": aud_u,
            }

        views.append(
            LineView(
                key=ref.key,
                kind=ref.kind,
                path=list(ref.path),
                text=ref.text,
                chars=_spoken_char_count(ref.text),
                source_start=ref.source_start,
                source_end=ref.source_end,
                moment_title=ref.moment_title,
                beat_mode=ref.beat_mode,
                audio=audio_facts,
                tts_fresh=(ctx.manifest is not None and ref.key not in stale_set),
                schedule=sched_dict,
                max_chars=max_chars_by_key.get(ref.key),
                output_ms=_resolve_output_ms(ref, edit_map, sched_dict, seg_start),
                issues=issues_by_key.get(ref.key, []),
                **extra,
            )
        )
    return views


def _build_timeline(ctx: RoundCtx) -> dict | None:
    if ctx.analysis is None:
        return None
    a = ctx.analysis
    active = _active_moments_indexed(a)
    trigger_pad = 0.35 if a.visual_style == "clean" else 0.60
    overflow_keys = {fx.key for fx in ctx.plan.overflow_fixes} if ctx.plan else set()

    moments_out = []
    for raw_idx, n_idx in active:
        m = a.moments[raw_idx]
        moments_out.append(
            {
                "index": n_idx,
                "raw_index": raw_idx,
                "title": m.title,
                "start": m.start,
                "end": m.end,
                "trigger_t": round(min(a.end, m.end + trigger_pad), 3),
                "beats": len(m.beats),
            }
        )

    if ctx.plan is not None:
        live_segs = [
            {
                "seg_index": seg.seg_index,
                "start": seg.start,
                "end": seg.end,
                "duration": seg.duration,
                "silence_ratio": seg.silence_ratio,
                "pre_moment_gap": seg.pre_moment_gap,
            }
            for seg in ctx.plan.live_segments
        ]
    else:
        live_segs = []
        cur_t = a.start
        seg_idx = 0
        for m_info in moments_out:
            tt = m_info["trigger_t"]
            if tt > cur_t + 0.4:
                seg_idx += 1
                live_segs.append({"seg_index": seg_idx, "start": cur_t, "end": tt, "duration": round(tt - cur_t, 3)})
            cur_t = max(cur_t, tt)
        if a.end - cur_t > 0.6:
            seg_idx += 1
            live_segs.append({"seg_index": seg_idx, "start": cur_t, "end": a.end, "duration": round(a.end - cur_t, 3)})

    comm_blocks = []
    for i, line in enumerate(a.commentary, 1):
        key = f"live_{i:02d}"
        dur = None
        if ctx.manifest is not None and key in ctx.manifest.items:
            dur = ctx.manifest.items[key].duration
        if dur is None:
            dur = round(max(1.2, _spoken_char_count(line.text) / 4.6), 2)
        comm_blocks.append(
            {
                "key": key,
                "start": line.start,
                "duration": dur,
                "overflow": key in overflow_keys,
            }
        )

    return {
        "start": a.start,
        "end": a.end,
        "duration": round(max(0.1, a.end - a.start), 3),
        "live_segments": live_segs,
        "moments": moments_out,
        "commentary": comm_blocks,
    }


def _collect_gallery(ctx: RoundCtx) -> dict[str, list[dict[str, str]]]:
    audit_frames: list[dict[str, str]] = []
    sync_sheets: list[dict[str, str]] = []
    ruler_frames: list[dict[str, str]] = []
    audit_dir = ctx.render_cache / "audit_frames"
    if audit_dir.exists():
        for jpg in sorted(audit_dir.glob("*.jpg")):
            entry = {"name": jpg.name, "url": _media_url(jpg, ctx.root), "path": _rel_to_root(jpg, ctx.root)}
            if jpg.name.startswith("sync_"):
                sync_sheets.append(entry)
            else:
                audit_frames.append(entry)
    rulers_dir = ctx.round_cache / "frames" / "rulers"
    if rulers_dir.exists():
        img_paths = sorted(
            p for p in rulers_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".png")
        )
        for img in img_paths:
            ruler_frames.append(
                {"name": img.name, "url": _media_url(img, ctx.root), "path": _rel_to_root(img, ctx.root)}
            )
    return {"audit_frames": audit_frames, "sync_sheets": sync_sheets, "ruler_frames": ruler_frames}


def build_round_detail(
    paths: FightPaths, round_num: int, *, layout: str = "landscape"
) -> dict:
    """组装 GET /api/fights/{slug}/rounds/{n} 完整响应体。"""
    ctx = load_round_ctx(paths, round_num, layout=layout)
    stages = evaluate_stages(ctx)
    lines = _build_line_views(ctx, stages)
    timeline = _build_timeline(ctx)

    source_video_url: str | None = None
    source_time_offset: float = 0.0
    try:
        src_path, offset = paths.resolve_round_video(round_num)
        source_video_url = _media_url(src_path, ctx.root)
        source_time_offset = offset
    except FileNotFoundError:
        pass

    output_video_url = _media_url(ctx.output_video, ctx.root) if ctx.output_video.exists() else None
    gallery = _collect_gallery(ctx)
    round_meta = (
        {
            "round_theme": ctx.analysis.round_theme,
            "summary": ctx.analysis.summary,
            "edge": ctx.analysis.edge,
            "lessons": list(ctx.analysis.lessons),
        }
        if ctx.analysis is not None
        else None
    )

    return {
        "slug": paths.slug,
        "title": paths.match_title(),
        "round": round_num,
        "layout": layout,
        "analysis_sha256": ctx.analysis_sha256,
        "analysis": ctx.analysis.model_dump(mode="json") if ctx.analysis is not None else None,
        "round_meta": round_meta,
        "pose_backend_available": bool(pose_backend_available()),
        "stages": [s.model_dump(mode="json") for s in stages],
        "lines": [lv.model_dump(mode="json") for lv in lines],
        "timeline": timeline,
        "media": {
            "source_video_url": source_video_url,
            "source_time_offset": source_time_offset,
            "output_video_url": output_video_url,
            "render_fresh": ctx.render_fresh,
        },
        "gallery": gallery,
        "review": ctx.review_completion,
    }


def preview_analysis(
    paths: FightPaths, round_num: int, draft: RoundAnalysis, *, layout: str = "landscape"
) -> dict:
    """不落盘，实时对草稿 analysis 执行 lint + tts 过期检测 + 排轴预检。"""
    ctx = load_round_ctx(paths, round_num, layout=layout, analysis_override=draft)
    stages = evaluate_stages(ctx)
    lines = _build_line_views(ctx, stages)
    return {
        "analysis_sha256": ctx.analysis_sha256,
        "stages": [s.model_dump(mode="json") for s in stages],
        "lines": [lv.model_dump(mode="json") for lv in lines],
        "timeline": _build_timeline(ctx),
    }


def _discover_rounds_for_fight(paths: FightPaths) -> list[int]:
    nums: set[int] = set()
    if paths.segmentation_json.exists():
        try:
            seg = load_segmentation(paths)
            nums.update(r.number for r in seg.rounds)
        except Exception:  # noqa: BLE001
            pass
    rounds_root = paths.fight_dir / "rounds"
    if rounds_root.exists():
        for d in rounds_root.glob("round_*"):
            tail = d.name.removeprefix("round_")
            if tail.isdigit():
                nums.add(int(tail))
    if paths.fight_meta.exists():
        try:
            fdata = json.loads(paths.fight_meta.read_text(encoding="utf-8"))
            for rkey in fdata.get("rounds", {}):
                tail = str(rkey).removeprefix("round_")
                if tail.isdigit():
                    nums.add(int(tail))
        except Exception:  # noqa: BLE001
            pass
    return sorted(nums)


def _stat_tuple(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _round_summary_stat_sig(paths: FightPaths, round_num: int, layout: str) -> tuple:
    rc = paths.round_cache(round_num)
    wc = paths.round_render_cache(round_num, layout)
    watched = (
        paths.round_analysis(round_num),
        rc / "facts" / "facts.json",
        rc / "narration" / "manifest.json",
        rc / "narration",
        wc / "render_manifest.json",
        wc / "audit_report.json",
        wc / "review_completion.json",
        paths.round_output(round_num, layout),
    )
    return tuple(_stat_tuple(p) for p in watched)


def list_fights_summary(root: Path, *, layout: str = "landscape") -> list[dict]:
    """扫描 <root>/fights/*，返回比赛列表与每回合各阶段状态矩阵。"""
    fights_dir = root / "fights"
    if not fights_dir.exists():
        return []
    resolved_root = str(root.resolve())
    out: list[dict] = []
    for d in sorted(p for p in fights_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        paths = FightPaths(slug=d.name, root=root)
        round_nums = _discover_rounds_for_fight(paths)
        rounds_summary = []
        for r in round_nums:
            cache_key = (resolved_root, d.name, r, layout)
            sig = _round_summary_stat_sig(paths, r, layout)
            cached = _ROUND_SUMMARY_CACHE.get(cache_key)
            if cached is not None and cached[0] == sig:
                rounds_summary.append(cached[1])
                continue
            ctx = load_round_ctx(paths, r, layout=layout)
            stages = evaluate_stages(ctx)
            entry = {
                "round": r,
                "stages": [
                    {"stage": s.stage, "status": s.status, "summary": s.summary}
                    for s in stages
                ],
            }
            _ROUND_SUMMARY_CACHE[cache_key] = (sig, entry)
            rounds_summary.append(entry)
        out.append(
            {
                "slug": d.name,
                "title": paths.match_title(),
                "rounds": rounds_summary,
            }
        )
    return out
