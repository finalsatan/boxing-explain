"""全链路离线集成测试：P01→P02→受控复看→P03 复核/弃权→P04 教学生成 + EditMap 渲染/审计闭环。

零网络、零付费 API：视觉模型全部用 ``FakeVisionModel`` 规则函数重放，源视频由 ffmpeg
``lavfi`` 合成，配音使用离线编制好的 ``NarrationManifest`` 测试音。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from boxing_explain.analyze import (
    AnnotationSpec,
    ConstrainedMomentSpec,
    FullRoundScriptSpec,
    ScriptGroundingReview,
    analyze_round,
)
from boxing_explain.download import Cue
from boxing_explain.evidence import (
    EditMap,
    load_edit_map,
    load_evidence_manifest,
    map_output_to_source_ms,
    map_source_to_output_ms,
)
from boxing_explain.knowledge import (
    CandidateDraft,
    FactVerificationItem,
    ObservationResult,
    ObservedFact,
    SuggestedReobserve,
    VerificationResult,
    WindowDiscoveryResult,
)
from boxing_explain.media import duration
from boxing_explain.render import render_round
from boxing_explain.schemas import (
    CommentaryLine,
    Fighter,
    MomentBeat,
    NarrationItem,
    NarrationManifest,
    Round,
    RoundAnalysis,
    SubtitleSpanModel,
)
from boxing_explain.verify import audit_round_video
from boxing_explain.artifacts import render_work_dir
from boxing_explain.vision_adapter import BudgetLedger, FakeVisionModel
from boxing_explain.evidence import probe_video_timeline

# 只在解说字幕里出现的“剧透特征词”：绝不允许出现在 P01/P02/P03/P04 视觉请求里
SPOILER_TOKEN = "BIG_HOOK_SPOILER_TOKEN"

_WINDOW_RE = re.compile(r"窗口：(\d+)\.\.(\d+)")
_CAND_ID_RE = re.compile(r"候选片段：(\S+?)(?:\s|$)")
_KB_ID_RE = re.compile(r"^- (kb-[\w\-]+) \|", re.MULTILINE)
_FACT_LINE_RE = re.compile(r"^- (\S+) \| ", re.MULTILINE)


# --------------------------------------------------------------------------------------
# 合成素材
# --------------------------------------------------------------------------------------
def _make_source_video(path: Path, seconds: float = 10.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=25:duration={seconds}",
            "-f", "lavfi", "-i", f"anoisesrc=color=pink:amplitude=0.005:sample_rate=44100:duration={seconds}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "30",
            "-c:a", "aac", "-b:a", "128k",
            str(path),
        ],
        check=True,
    )
    return path


def _make_tone(path: Path, freq: int, dur: float) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={dur:.2f}",
            "-af", "volume=0.2,apad=pad_dur=0.25",
            "-b:a", "192k", str(path),
        ],
        check=True,
    )
    return duration(path)


def _span_ms(images) -> tuple[int, int]:
    stamps = [im.source_ms for im in images if im.source_ms is not None]
    assert stamps, "视觉请求必须携带带源时间戳的真实证据帧"
    return min(stamps), max(stamps)


class _ScriptedRule:
    """按 schema/stage 重放的确定性“模型”：刻意区分支持、矛盾与遮挡看不清三种结局。"""

    def __init__(self) -> None:
        self.p02_calls: dict[str, int] = {}
        self.first_candidate: str | None = None
        self.stages: list[str] = []

    def __call__(self, req, schema):
        self.stages.append(req.stage)
        if schema is WindowDiscoveryResult:
            match = _WINDOW_RE.search(req.user_text)
            assert match, "P01 提示词必须显式给出窗口范围"
            w0, w1 = int(match.group(1)), int(match.group(2))
            aliases = [im.alias for im in req.images]
            span = max(1000, (w1 - w0) // 8)
            a0, a1 = w0 + span, min(w1 - 250, w0 + span + 2000)
            b0 = min(w1 - 1500, a1 + 2500)
            b1 = min(w1 - 100, b0 + 2000)
            return WindowDiscoveryResult(
                candidates=[
                    CandidateDraft(
                        start_ms=a0,
                        end_ms=max(a0 + 800, a1),
                        topic_tags=["punch"],
                        potential="high",
                        visibility="clear",
                        evidence_aliases=[aliases[0], aliases[-1]],
                        reason="可见前手出击后完整回收，具有教学价值",
                    ),
                    CandidateDraft(
                        start_ms=b0,
                        end_ms=max(b0 + 800, b1),
                        topic_tags=["defense"],
                        potential="medium",
                        visibility="partial",
                        evidence_aliases=[aliases[len(aliases) // 2], aliases[-1]],
                        reason="贴身缠抱区域两名选手重叠，需复看确认",
                    ),
                ]
            )

        if schema is ObservationResult:
            cid = _CAND_ID_RE.search(req.user_text).group(1)
            call = self.p02_calls.get(cid, 0)
            self.p02_calls[cid] = call + 1
            if self.first_candidate is None:
                self.first_candidate = cid
            lo, hi = _span_ms(req.images)
            first, last = req.images[0], req.images[-1]
            if cid == self.first_candidate:
                if call == 0:
                    # 首轮 8fps：高速动作看不清 → 请求一次受控复看
                    return ObservationResult(
                        facts=[
                            ObservedFact(
                                fact_id="local-f1",
                                start_ms=lo,
                                end_ms=hi,
                                actor_label="boxer_A",
                                hand="left",
                                action="punch_unspecified",
                                description="可见拳手A手臂前伸后收回，拳种看不清。",
                                visibility="partial",
                                certainty="uncertain",
                                evidence_aliases=[first.alias, last.alias],
                            )
                        ],
                        limitations=["手部被前臂遮挡，拳种无法确认"],
                        suggested_reobserve=SuggestedReobserve(
                            reason="FAST_MOTION",
                            start_ms=lo,
                            end_ms=hi,
                            target_fps=20,
                        ),
                    )
                # 复看后（高帧率）：给出两条待复核事实（一条真、一条编造）
                return ObservationResult(
                    facts=[
                        ObservedFact(
                            fact_id="local-f1",
                            start_ms=lo,
                            end_ms=hi,
                            actor_label="boxer_A",
                            hand="left",
                            action="jab",
                            description="可见拳手A前手快速伸出后回到护架。",
                            visibility="clear",
                            certainty="supported",
                            evidence_aliases=[first.alias, last.alias],
                        ),
                        ObservedFact(
                            fact_id="local-f2",
                            start_ms=lo,
                            end_ms=lo + 120,
                            actor_label="boxer_A",
                            hand="right",
                            action="rear_hook",
                            description="据说后手摆拳打中了对手下巴。",
                            visibility="clear",
                            certainty="supported",
                            evidence_aliases=[first.alias],
                        ),
                    ],
                    limitations=["对手上半身略微出框，接触点不可见"],
                )
            # 遮挡候选：一直看不清，并请求局部裁剪复看
            return ObservationResult(
                facts=[
                    ObservedFact(
                        fact_id="local-f1",
                        start_ms=lo,
                        end_ms=hi,
                        actor_label="unknown",
                        hand="unknown",
                        action="punch_unspecified",
                        description="两名选手在近身区域重叠，看不清出拳轨迹。",
                        visibility="poor",
                        certainty="uncertain",
                        evidence_aliases=[first.alias, last.alias],
                    )
                ],
                limitations=["近身缠抱遮挡，接触点完全不可见"],
                suggested_reobserve=SuggestedReobserve(
                    reason="OCCLUSION",
                    start_ms=lo,
                    end_ms=hi,
                    target_fps=24,
                    crop_norm_bbox=(0.25, 0.25, 0.5, 0.5),
                ),
            )

        if schema is VerificationResult:
            cid = _CAND_ID_RE.search(req.user_text).group(1)
            fact_ids = _FACT_LINE_RE.findall(req.user_text)
            assert fact_ids, "P03 必须逐条列出待核查事实"
            if cid == self.first_candidate:
                verdicts = ["supported", "contradicted"]
                return VerificationResult(
                    items=[
                        FactVerificationItem(
                            fact_id=fid,
                            verdict=verdicts[idx] if idx < len(verdicts) else "insufficient",
                            rationale="对照输入帧逐帧核对",
                        )
                        for idx, fid in enumerate(fact_ids)
                    ]
                )
            return VerificationResult(
                items=[
                    FactVerificationItem(
                        fact_id=fid, verdict="insufficient", rationale="画面遮挡，无法确认"
                    )
                    for fid in fact_ids
                ]
            )

        if schema is ConstrainedMomentSpec:
            lo, hi = _span_ms(req.images)
            slow_end = min(hi / 1000.0, lo / 1000.0 + 0.8)
            freeze_at = max(slow_end, hi / 1000.0 - 0.04)
            kb_ids = _KB_ID_RE.findall(req.user_text)
            return ConstrainedMomentSpec(
                title="前手刺拳控距",
                category="offense",
                key_time=freeze_at,
                actor="boxer_A",
                techniques=["刺拳", "收拳护架"],
                setup_cause="前手先出手占住中线，随后立刻收拳回护架",
                practical_drill="打靶时前手刺拳出手即回收，落点在鼻尖高度",
                teaching_point="出手即回收护架",
                beats=[
                    MomentBeat(
                        mode="slow",
                        start=lo / 1000.0,
                        end=slow_end,
                        text="慢看这次前手出击。",
                    ),
                    MomentBeat(
                        mode="freeze",
                        start=freeze_at,
                        text="定格看收拳回到护架。",
                        show_teaching_point=True,
                    ),
                ],
                referenced_fact_ids=["local-f1"],
                referenced_knowledge_ids=kb_ids[:1] + ["kb-forged-999"],
            )

        if schema is AnnotationSpec:
            return AnnotationSpec(annotations=[])

        if schema is ScriptGroundingReview:
            return ScriptGroundingReview(supported=True, reason="测试夹具的完整刺拳区间已展示")

        if schema is FullRoundScriptSpec:
            return FullRoundScriptSpec(
                round_theme=f"第 1 回合：前手控距 {SPOILER_TOKEN}".replace(SPOILER_TOKEN, "与收拳护架"),
                intro_narration="这一回合先看前手怎么用，再谈收拳回护架。",
                outro_narration="这一回合就复盘到这里，重点是出手之后立刻收拳。",
                lessons=["前手出手后立刻回收护架", "先看脚下再谈手上", "慢放两遍再谈发力细节"],
                commentary=[
                    CommentaryLine(start=5.0, text="原解说席提到他一直在用前手量距离。"),
                    CommentaryLine(start=7.0, text="这一段先留白，让现场原声把节奏讲完。"),
                ],
            )

        raise AssertionError(f"未预期的 Schema：{schema}")


@pytest.fixture(scope="module")
def agentic_run(tmp_path_factory: pytest.TempPathFactory):
    """只跑一次完整 agentic 流水线，供隔离断言 / 复看断言 / 渲染闭环复用。"""
    base = tmp_path_factory.mktemp("agentic")
    video = _make_source_video(base / "source.mp4", seconds=10.0)
    round_dir = base / "round_01"
    out_analysis = base / "analysis.json"
    cues = [
        Cue(start=1.0, end=3.0, text=f"oh he lands a huge left hook {SPOILER_TOKEN}"),
        Cue(start=6.0, end=8.0, text="both men trade in close range"),
    ]
    fighters = [
        Fighter(name="boxer_A", appearance="红短裤，蓝色拳套"),
        Fighter(name="boxer_B", appearance="黑短裤，红色拳套"),
    ]
    rule = _ScriptedRule()
    model = FakeVisionModel(rule=rule, model_id="fake-vision-test")
    analysis = analyze_round(
        video,
        Round(number=1, start=0.0, end=10.0),
        fighters,
        cues,
        round_dir,
        out_analysis,
        vision_model=model,
        verifier_model=model,
        log=lambda _msg: None,
    )
    assert isinstance(analysis, RoundAnalysis)
    return {
        "video": video,
        "round_dir": round_dir,
        "analysis_path": out_analysis,
        "analysis": analysis,
        "model": model,
        "rule": rule,
        "cues": cues,
    }


# --------------------------------------------------------------------------------------
# 1. 字幕物理隔离 + 流水线阶段覆盖
# --------------------------------------------------------------------------------------
def test_commentary_isolation_and_stage_coverage(agentic_run) -> None:
    model: FakeVisionModel = agentic_run["model"]
    stages = {req.stage for req in model.requests}

    assert {
        "P01_discover",
        "P02_observe",
        "P03_verify",
        "P04_explain",
        "P04_round_narrative",
    } <= stages

    visual_requests = [r for r in model.requests if r.stage != "P04_round_narrative"]
    leaked = [
        r.stage
        for r in visual_requests
        if SPOILER_TOKEN in r.user_text or SPOILER_TOKEN in r.system_prompt
    ]
    assert leaked == [], f"解说字幕泄漏进视觉阶段：{sorted(set(leaked))}"

    narrative = [r for r in model.requests if r.stage == "P04_round_narrative"]
    assert narrative, "整回合伴随叙事阶段必须存在"
    assert any(SPOILER_TOKEN in r.user_text for r in narrative), (
        "P04_round_narrative 必须拿到英文转播字幕摘要（孤立地层唯一允许注入文本上下文的地方）"
    )

    # 复盘可追溯：agentic_trace.json 落盘并含预算账本
    import json

    trace = json.loads((agentic_run["round_dir"] / "agentic_trace.json").read_text(encoding="utf-8"))
    assert trace["covering_windows"] >= 1
    assert trace["mode"] == "agentic"
    assert trace["reobserve_total"] >= 1
    assert trace["abstained_candidates"] >= 1
    assert "max_model_calls" in trace["ledger"]


# --------------------------------------------------------------------------------------
# 2. 受控复看 + 独立复核过滤 + 遮挡弃权
# --------------------------------------------------------------------------------------
def test_reobserve_verification_and_abstain(agentic_run) -> None:
    analysis: RoundAnalysis = agentic_run["analysis"]
    round_dir: Path = agentic_run["round_dir"]

    # 遮挡看不清的候选被确定性 abstain，绝不硬编
    enabled = [m for m in analysis.moments if m.enabled]
    assert len(enabled) == 1, f"应只保留 1 个通过复核的精讲点，实际 {len(enabled)}"
    moment = enabled[0]

    # 只保留 P03 复核为 supported 的事实
    assert len(moment.verified_facts) == 1
    assert moment.verified_facts[0]["fact_id"] == "local-f1"
    assert moment.verified_facts[0]["action"] == "jab"
    assert all(f["fact_id"] != "local-f2" for f in moment.verified_facts)

    # 受控复看恰好 1 次（首轮建议 FAST_MOTION → 高帧率复看）
    assert moment.reobserve_count == 1
    # 观察阶段如实记录的限制说明必须传递到成片脚本（不隐藏不确定性）
    assert moment.limitations == ["对手上半身略微出框，接触点不可见"]

    # manifest 可追溯且证据引用合法
    assert moment.manifest_id and len(moment.manifest_id) == 64
    manifests = [
        load_evidence_manifest(p)
        for p in sorted((round_dir / "manifests").glob("*/manifest.json"))
    ]
    assert manifests, "manifests/ 下必须有真实证据清单"
    assert any(m.manifest_id == moment.manifest_id for m in manifests)
    known = {rec.alias for m in manifests for rec in m.frames}
    manifest_refs = [r for r in moment.evidence_refs if r.startswith("manifest:")]
    assert manifest_refs, "必须包含 manifest 证据引用"
    for ref in manifest_refs:
        aliases = re.match(r"^manifest:([0-9a-f]+):([^@]*)@(-?\d+)-(-?\d+)ms$", ref)
        assert aliases, f"证据引用格式不合法：{ref}"
        for alias in aliases.group(2).split(","):
            assert alias in known, f"证据引用使用了不存在的帧 {alias}"
    assert any(r.startswith("kb:") for r in moment.evidence_refs), "必须携带已审阅的知识条目引用"

    # 未入选候选（遮挡）不得残留精讲点
    assert all("缠抱" not in m.title for m in analysis.moments)
    assert analysis.visual_style == "classic"


# --------------------------------------------------------------------------------------
# 3. 预算耗尽优雅降级
# --------------------------------------------------------------------------------------
def test_budget_exhaustion_degrades_gracefully(tmp_path: Path) -> None:
    video = _make_source_video(tmp_path / "source.mp4", seconds=8.0)
    round_dir = tmp_path / "round_02"
    out_analysis = tmp_path / "analysis_budget.json"
    ledger = BudgetLedger(max_model_calls=2, max_submitted_frames=6000, max_total_tokens=2_000_000)
    rule = _ScriptedRule()
    model = FakeVisionModel(rule=rule, budget=ledger)

    analysis = analyze_round(
        video,
        Round(number=2, start=0.0, end=8.0),
        [Fighter(name="boxer_A", appearance="红短裤")],
        [Cue(start=1.0, end=2.0, text="he is pumping the jab")],
        round_dir,
        out_analysis,
        vision_model=model,
        budget=ledger,
        log=lambda _msg: None,
    )
    assert isinstance(analysis, RoundAnalysis)
    # 预算耗尽 → 不得崩溃，也不得硬编未复核事实
    assert [m for m in analysis.moments if m.enabled] == []
    assert analysis.intro_narration.strip()
    assert analysis.outro_narration.strip()
    assert analysis.lessons
    # 确定性兜底叙事不编造事实
    assert "留白" in analysis.outro_narration or "如实" in analysis.intro_narration
    assert out_analysis.exists()

    import json

    trace = json.loads((round_dir / "agentic_trace.json").read_text(encoding="utf-8"))
    assert trace["ledger"]["calls_used"] == ledger.max_model_calls
    assert trace["final_moments"] == 0
    assert trace["abstained_candidates"] >= 1


# --------------------------------------------------------------------------------------
# 4. EditMap 落盘 + 成片审计闭环
# --------------------------------------------------------------------------------------
def _build_manifest(analysis: RoundAnalysis, round_dir: Path) -> NarrationManifest:
    items: dict[str, NarrationItem] = {}
    narr_dir = round_dir / "narration"
    spec: list[tuple[str, str, float, int]] = []
    for i, line in enumerate(analysis.commentary, 1):
        spec.append((f"live_{i:02d}", line.text, 1.6, 440 + 20 * i))
    for i, m in enumerate(sorted((m for m in analysis.moments if m.enabled), key=lambda m: m.end), 1):
        if m.beats:
            for j, b in enumerate(m.beats, 1):
                spec.append((f"moment_{i:02d}_b{j:02d}", b.text, 2.0, 520 + 15 * j))
        else:
            spec.append((f"moment_{i:02d}", m.narration, 2.4, 560))
    if analysis.outro_narration.strip():
        spec.append(("outro", analysis.outro_narration, 1.8, 500))

    for key, text, dur_s, freq in spec:
        mp3 = narr_dir / f"{key}.mp3"
        real = _make_tone(mp3, freq=freq, dur=dur_s)
        items[key] = NarrationItem(
            key=key,
            text=text,
            audio_path=f"narration/{key}.mp3",
            duration=round(real, 3),
            cps=4.5,
            tail_db=-45.0,
            subtitles=[SubtitleSpanModel(start=0.1, end=round(real - 0.1, 2), text=text[:12])],
        )
    manifest = NarrationManifest(round_number=analysis.number, backend="mock", voice="mock", items=items)
    (narr_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def test_render_edit_map_and_audit_closed_loop(agentic_run, tmp_path: Path) -> None:
    video: Path = agentic_run["video"]
    round_dir: Path = agentic_run["round_dir"]
    analysis: RoundAnalysis = agentic_run["analysis"]
    manifest = _build_manifest(analysis, round_dir)

    out_video = render_round(
        video=video,
        analysis=analysis,
        round_dir=round_dir,
        match_title="离线集成测试",
        manifest=manifest,
        log=lambda _msg: None,
    )
    assert out_video.exists()

    edit_map_file = render_work_dir(round_dir, "landscape") / "edit_map.json"
    assert edit_map_file.exists(), "渲染必须落盘 edit_map.json"
    edit_map: EditMap = load_edit_map(edit_map_file)
    kinds = {seg.kind for seg in edit_map.segments}
    assert {"live", "outro"} <= kinds
    assert {"slow", "step"} & kinds
    assert "freeze" in kinds

    # 输出时间轴连续且总时长与成片一致
    for prev, cur in zip(edit_map.segments, edit_map.segments[1:]):
        assert prev.output_end_ms == cur.output_start_ms
    assert abs(edit_map.total_output_ms / 1000.0 - duration(out_video)) <= 0.40

    # 定格帧可被精确映射到成品毫秒位置
    freeze = next(seg for seg in edit_map.segments if seg.kind == "freeze")
    assert freeze.source_start_ms == freeze.source_end_ms
    assert freeze.speed == 0.0
    mapped = map_source_to_output_ms(edit_map, freeze.source_start_ms)
    assert freeze.output_start_ms in mapped
    back = map_output_to_source_ms(edit_map, freeze.output_start_ms)
    assert back is not None and back[0] == freeze.source_start_ms and back[1].seg_id == freeze.seg_id

    # 慢放拍按线性比例映射
    slow = next(seg for seg in edit_map.segments if seg.kind == "slow")
    assert slow.speed > 0
    slow_hits = map_source_to_output_ms(edit_map, slow.source_end_ms, prefer_kind="slow")
    assert slow_hits and slow_hits[0] <= slow.output_end_ms

    # 成片审计闭环：edit_map 路径回填 + 0 告警
    report = audit_round_video(out_video, round_dir, analysis, manifest=manifest)
    assert report.edit_map_path == str(edit_map_file)
    assert report.automated_passed, f"自动审计未通过：{report.warnings} / {report.lint_issues}"
    assert not report.passed, "自动测试不能冒充人工实听与目检"
    assert report.warnings == []

    # 篡改证据引用 → 必须报出伪造帧
    tampered = analysis.model_copy(deep=True)
    tampered.moments[0].evidence_refs = [
        *tampered.moments[0].evidence_refs,
        f"manifest:{tampered.moments[0].manifest_id[:12]}:F999@0-100ms",
    ]
    report2 = audit_round_video(out_video, round_dir, tampered, manifest=manifest)
    assert not report2.passed
    assert any("F999" in w for w in report2.warnings), report2.warnings
    assert any("frame_missing" in v for v in report2.needs_human_visual)


def test_audit_flags_edit_map_duration_mismatch(agentic_run) -> None:
    """edit_map 总时长与成片明显不符时，审计必须告警（而不是静默通过）。"""
    round_dir: Path = agentic_run["round_dir"]
    out_video = round_dir / "round_01.mp4"
    # 依赖同模块上一个用例产出的成片（module 级 fixture + 定义顺序确定）
    assert out_video.exists(), "需要先跑 test_render_edit_map_and_audit_closed_loop 产出成片"
    edit_map_path = render_work_dir(round_dir, "landscape") / "edit_map.json"
    edit_map = load_edit_map(edit_map_path)
    skewed = edit_map.model_copy(update={"total_output_ms": edit_map.total_output_ms + 5_000})
    edit_map_path.write_text(skewed.model_dump_json(indent=2), encoding="utf-8")
    try:
        report = audit_round_video(
            out_video, round_dir, agentic_run["analysis"], extract_frames=False
        )
        assert any("edit_map 总时长" in w for w in report.warnings), report.warnings
        assert report.edit_map_path == str(edit_map_path)
        assert not report.passed
    finally:
        edit_map_path.write_text(
            edit_map.model_dump_json(indent=2), encoding="utf-8"
        )


def test_script_rejection_is_excluded_from_narrative(agentic_run, tmp_path: Path) -> None:
    import json

    base_rule = _ScriptedRule()
    narrative_prompts = []

    def reject_script(req, schema):
        if schema is ScriptGroundingReview:
            return ScriptGroundingReview(supported=False, reason="未展示完整反击")
        if schema is FullRoundScriptSpec:
            narrative_prompts.append(req.user_text)
        return base_rule(req, schema)

    model = FakeVisionModel(rule=reject_script)
    result = analyze_round(
        agentic_run["video"], Round(number=1, start=0, end=10),
        [Fighter(name="boxer_A", appearance="红"), Fighter(name="boxer_B", appearance="蓝")],
        [], tmp_path / "cache", tmp_path / "analysis.json", vision_model=model,
        verifier_model=model, enable_ruler_annotations=False, log=lambda _: None,
    )
    assert not result.moments
    assert narrative_prompts and all("local-f1" not in p for p in narrative_prompts)
    trace = json.loads((tmp_path / "cache" / "agentic_trace.json").read_text())
    assert trace["script_rejected_candidates"]


def test_probe_video_timeline_is_used_for_round_bounds(tmp_path: Path) -> None:
    """sanity：集成测试的源视频能被真实 PTS 探测（保证上面的时间轴断言有意义）。"""
    video = _make_source_video(tmp_path / "probe.mp4", seconds=3.0)
    probe = probe_video_timeline(video)
    assert probe.width > 0 and probe.height > 0
    assert probe.time_base_den > 0
    assert probe.duration_ms >= 2900


def test_narrow_reobserve_preserves_setup_facts_and_injects_physics_in_p03(tmp_path: Path) -> None:
    """验证两点实战修复：
    1. 窄窗 25fps 复看后，初始 8fps 里的前置铺垫事实（落在窄窗外）仍会被保留并独立核查；
    2. P03 独立复核提示中对出拳类事实自动附带 `[物理实测: ... dwell=...ms]` 提示。
    """
    video = _make_source_video(tmp_path / "setup_phys.mp4", seconds=8.0)
    p03_prompts: list[str] = []
    p02_count = 0

    def rule(req, schema):
        nonlocal p02_count
        if schema is WindowDiscoveryResult:
            aliases = [im.alias for im in req.images]
            return WindowDiscoveryResult(
                candidates=[
                    CandidateDraft(
                        start_ms=1000,
                        end_ms=5000,
                        topic_tags=["combination", "defense"],
                        potential="high",
                        visibility="clear",
                        evidence_aliases=[aliases[0], aliases[-1]],
                        reason="前置下潜铺垫接末段快攻",
                    )
                ]
            )
        if schema is ObservationResult:
            p02_count += 1
            first, last = req.images[0], req.images[-1]
            if p02_count == 1:
                # 首次 8fps 看到前置下潜铺垫 (1000..2200ms) + 末段快拳 (3500..4800ms)，仅请求复看末段窄窗
                return ObservationResult(
                    facts=[
                        ObservedFact(
                            fact_id="setup-duck",
                            start_ms=int(first.source_ms),
                            end_ms=min(int(last.source_ms), int(first.source_ms) + 900),
                            actor_label="boxer_A",
                            hand="none",
                            action="duck",
                            description="前置大幅俯身下潜铺垫。",
                            visibility="clear",
                            certainty="supported",
                            evidence_aliases=[first.alias, req.images[min(3, len(req.images) - 1)].alias],
                        ),
                        ObservedFact(
                            fact_id="late-fast-punch",
                            start_ms=max(int(first.source_ms), int(last.source_ms) - 1200),
                            end_ms=int(last.source_ms),
                            actor_label="boxer_B",
                            hand="left",
                            action="punch_unspecified",
                            description="末段高速出拳，需高帧率复看。",
                            visibility="partial",
                            certainty="uncertain",
                            evidence_aliases=[req.images[-2].alias, last.alias],
                        ),
                    ],
                    suggested_reobserve=SuggestedReobserve(
                        reason="FAST_MOTION",
                        start_ms=3400,
                        end_ms=4900,
                        target_fps=25,
                    ),
                )
            # 窄窗 25fps 复看：只看清末段刺拳
            lo, hi = _span_ms(req.images)
            return ObservationResult(
                facts=[
                    ObservedFact(
                        fact_id="late-jab",
                        start_ms=lo,
                        end_ms=hi,
                        actor_label="boxer_B",
                        hand="left",
                        action="jab",
                        description="25fps 确认前手左刺拳。",
                        visibility="clear",
                        certainty="supported",
                        evidence_aliases=[first.alias, last.alias],
                    )
                ]
            )
        if schema is VerificationResult:
            p03_prompts.append(req.user_text)
            fids = _FACT_LINE_RE.findall(req.user_text)
            return VerificationResult(
                items=[
                    FactVerificationItem(fact_id=fid, verdict="supported", rationale="画面支持")
                    for fid in fids
                ]
            )
        if schema is ConstrainedMomentSpec:
            lo, hi = _span_ms(req.images)
            return ConstrainedMomentSpec(
                title="铺垫接左刺",
                category="combination",
                key_time=hi / 1000.0,
                actor="boxer_B",
                techniques=["下潜铺垫", "左刺拳"],
                setup_cause="先下潜再点刺",
                practical_drill="练习下潜起身接刺拳",
                teaching_point="下潜后立刻点刺",
                beats=[
                    MomentBeat(mode="slow", start=lo / 1000.0, end=hi / 1000.0, text="慢看铺垫与刺拳。"),
                    MomentBeat(mode="freeze", start=hi / 1000.0, text="定格看收拳。", show_teaching_point=True),
                ],
                referenced_fact_ids=["setup-duck", "late-jab"],
                referenced_knowledge_ids=[],
            )
        if schema is ScriptGroundingReview:
            return ScriptGroundingReview(supported=True, reason="测试夹具事实支持")
        if schema is FullRoundScriptSpec:
            return FullRoundScriptSpec(
                round_theme="铺垫接刺拳",
                intro_narration="开场。",
                outro_narration="收尾。",
                lessons=["下潜后立刻点刺"],
                commentary=[],
            )
        return AnnotationSpec(annotations=[])

    model = FakeVisionModel(rule=rule, budget=BudgetLedger(max_model_calls=40, max_submitted_frames=2000))
    analysis = analyze_round(
        video,
        Round(number=1, start=0.0, end=7.0),
        [Fighter(name="boxer_A", appearance="A"), Fighter(name="boxer_B", appearance="B")],
        [],
        tmp_path / "cache",
        tmp_path / "analysis.json",
        vision_model=model,
        verifier_model=model,
        scan_fps=2.0,
        scan_window_ms=7_000,
        scan_stride_ms=7_000,
        max_reobserve=1,
        max_clips=1,
        enable_ruler_annotations=False,
        log=lambda _m: None,
    )
    assert isinstance(analysis, RoundAnalysis)
    assert len(analysis.moments) == 1
    fact_ids = [f["fact_id"] for f in analysis.moments[0].verified_facts]
    assert "setup-duck" in fact_ids, "窄窗复看不得丢失落在窄窗外的初始 8fps 前置铺垫事实"
    assert "late-jab" in fact_ids
    assert any("[物理实测:" in p and "dwell=" in p for p in p03_prompts), "P03 出拳核查必须注入离线物理实测提示"
    # 两个不同 manifest（复看 25fps + 初始 8fps 铺垫）的证据引用均应保留
    manifest_refs = [r for r in analysis.moments[0].evidence_refs if r.startswith("manifest:")]
    assert len(manifest_refs) >= 2, f"应同时保留复看清单与初始铺垫清单引用: {manifest_refs}"
