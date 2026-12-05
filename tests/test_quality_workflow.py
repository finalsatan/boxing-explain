"""第九回合审核问题的流程回归：证据、停帧、缓存和人工验收。"""

import json

import numpy as np
import pytest

from boxing_explain import cli, verify
from boxing_explain.artifacts import model_fingerprint, render_work_dir
from boxing_explain.evidence import sha256_file
from boxing_explain.pipeline import _validate_manifest
from boxing_explain.planner import plan_round_timeline
from boxing_explain.quality import beat_evidence_issues
from boxing_explain.schemas import (
    AuditReport, Moment, MomentBeat, NarrationItem, NarrationManifest, RoundAnalysis,
    TimelinePlan,
)


def analysis_for(beats=()):
    return RoundAnalysis(number=9, start=0, end=30, summary="测试", edge="待复核",
        intro_narration="", outro_narration="", lessons=[],
        moments=[Moment(category="offense", title="观察刺拳", start=5, end=8,
            key_time=7.8, actor="A", techniques=["刺拳"], narration="观察刺拳。",
            teaching_point="收拳回护架", confidence="high", beats=list(beats))])


def codes(beat, facts):
    return {i.code for i in beat_evidence_issues(beat, facts, "b1", strict=True)}


FACTS = [
    {"fact_id": "jab", "start_ms": 5000, "end_ms": 5500, "feet_visible": "visible"},
    {"fact_id": "return", "start_ms": 5600, "end_ms": 6200, "feet_visible": "visible"},
]


def test_entire_action_must_be_inside_beat():
    beat = MomentBeat(mode="slow", start=5, end=5.2, text="看刺拳回收。", fact_ids=["jab"])
    assert "BEAT_FACT_OUTSIDE" in codes(beat, FACTS)
    assert not codes(beat.model_copy(update={"end": 5.5}), FACTS)
    assert "UNKNOWN_BEAT_FACT" in codes(beat.model_copy(update={"fact_ids": ["invented"]}), FACTS)


def test_source_closeup_cannot_support_footwork_even_without_zoom():
    beat = MomentBeat(mode="slow", start=5, end=5.5, text="看他撤步。",
                      feet_visible="not_visible", fact_ids=["jab"])
    assert "FEET_NOT_VISIBLE" in codes(beat, FACTS)
    assert not codes(beat.model_copy(update={"feet_visible": "visible"}), FACTS)
    assert "FOOTWORK_EVIDENCE_MISSING" in codes(
        beat.model_copy(update={"feet_visible": "visible"}), [{**FACTS[0], "feet_visible": "unknown"}])


def test_counter_requires_ordered_complete_sequence():
    beat = MomentBeat(mode="slow", start=5, end=6.2, text="防守后立即反击。", fact_ids=["jab"])
    assert "SEQUENCE_EVIDENCE_MISSING" in codes(beat, FACTS)
    complete = beat.model_copy(update={"fact_ids": ["jab", "return"]})
    assert not codes(complete, FACTS)
    assert "SEQUENCE_ORDER_UNCLEAR" in codes(complete, [FACTS[0], {**FACTS[1], "start_ms": 5400}])
    assert "SEQUENCE_EVIDENCE_MISSING" in codes(complete.model_copy(update={"mode": "freeze"}), FACTS)


@pytest.mark.parametrize("end", ["bad", float("nan"), 4000])
def test_invalid_fact_times_fail_closed(end):
    beat = MomentBeat(mode="slow", start=5, end=6.2, text="随后反击。", fact_ids=["jab", "return"])
    assert "INVALID_BEAT_FACT" in codes(beat, [FACTS[0], {**FACTS[1], "end_ms": end}])


def test_theory_label_cannot_hide_event_claim():
    beat = MomentBeat(mode="freeze", start=5, text="这次假动作骗出下潜。", claim_kind="theory")
    assert "UNSCOPED_THEORY" in codes(beat, [])
    assert not codes(beat.model_copy(update={"text": "练习时保持护架。"}), [])


def test_long_hold_blocks_before_render_and_missing_audio_is_error():
    beat = MomentBeat(mode="step", start=5, end=5.24, text="左刺拳收回。")
    analysis = analysis_for([beat])
    item = NarrationItem(key="moment_01_b01", text=beat.text, audio_path="test.mp3", duration=8)
    manifest = NarrationManifest(round_number=9, backend="test", voice="test", items={item.key: item})
    plan = plan_round_timeline(analysis, manifest)
    assert not plan.renderable
    assert plan.timing_fixes[0].hold_duration > 7
    assert plan.blocking_errors  # 总时长超过 8s 且定格占比过高
    item.duration = 1
    assert plan_round_timeline(analysis, manifest).renderable
    manifest.items.clear()
    assert not plan_round_timeline(analysis, manifest).renderable


def test_stale_narration_cannot_be_reused(tmp_path):
    analysis = analysis_for([MomentBeat(mode="slow", start=5, end=6, text="新台词。")])
    item = NarrationItem(key="moment_01_b01", text="旧台词。", audio_path="a.mp3", duration=1)
    (tmp_path / "intro.mp3").write_bytes(b"audio")
    intro = NarrationItem(key="intro", text="", audio_path="intro.mp3", duration=1)
    manifest = NarrationManifest(round_number=9, backend="test", voice="test", items={item.key: item, "intro": intro})
    with pytest.raises(RuntimeError, match="moment_01_b01"):
        _validate_manifest(analysis, manifest, tmp_path)


def test_review_binds_content_and_does_not_override_failed_automation(tmp_path, monkeypatch):
    video = tmp_path / "round_09.mp4"
    video.write_bytes(b"video-v1")
    analysis = analysis_for()
    work = render_work_dir(tmp_path, "landscape")
    assert work != render_work_dir(tmp_path, "vertical")
    parts = work / "parts"
    parts.mkdir(parents=True)
    part = parts / "01_breakdown_01.mp4"
    part.write_bytes(b"part-v1")
    (work / "render_manifest.json").write_text(json.dumps({
        "video_sha256": sha256_file(video), "analysis_sha256": model_fingerprint(analysis),
        "parts": {part.name: sha256_file(part)},
    }))
    monkeypatch.setattr(verify, "_ffprobe_json", lambda _: {
        "format": {"duration": "3", "size": "100"},
        "streams": [{"codec_type": "video", "width": 1920, "height": 1080}],
    })
    monkeypatch.setattr(verify, "_audio_rms_db", lambda *a, **kw: np.array([]))
    monkeypatch.setattr(verify, "audit_moment_evidence", lambda *a: ([], ["待确认动作顺序"]))
    audit = lambda: verify.audit_round_video(video, tmp_path, analysis, extract_frames=False)
    assert audit().automated_passed
    assert not audit().passed
    verify.record_manual_review(video, tmp_path, analysis, reviewer="测试审核者", audio_listened=True, visual_reviewed=False)
    assert not audit().needs_human_listen
    assert not audit().passed
    verify.record_manual_review(video, tmp_path, analysis, reviewer="测试审核者", audio_listened=False, visual_reviewed=True)
    assert audit().passed
    part.write_bytes(b"changed-part")
    assert not audit().automated_passed
    video.write_bytes(b"video-v2")
    assert audit().needs_human_listen and audit().needs_human_visual


def test_cli_run_returns_failure_when_review_pending(monkeypatch):
    monkeypatch.setattr(cli, "_resolve_rounds", lambda *a: [9])
    monkeypatch.setattr(cli, "stage_lint", lambda *a, **kw: [])
    monkeypatch.setattr(cli, "stage_tts", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "stage_plan", lambda *a, **kw: TimelinePlan(round_number=9, full_mode=True))
    monkeypatch.setattr(cli, "stage_render", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "stage_audit", lambda *a, **kw: AuditReport(
        round_number=9, video_path="test", width=1920, height=1080, duration=3, size_mb=1,
        needs_human_listen=["pending"]))
    assert cli.main(["run", "test", "--rounds", "9"]) == 1


def test_audit_round_video_enforces_physical_facts(tmp_path, monkeypatch):
    from boxing_explain.schemas import BeatPhysicalFacts, MomentPhysicalFacts, RoundPhysicalFacts

    video = tmp_path / "round_09.mp4"
    video.write_bytes(b"video-v1")
    beat = MomentBeat(
        mode="step", start=5.0, end=5.5, text="右手重拳轰在对手前臂上。",
        actor="A", hand="right", power_level="heavy_power",
    )
    analysis = analysis_for([beat])
    facts_dir = tmp_path / "facts"
    facts_dir.mkdir(parents=True)
    facts = RoundPhysicalFacts(
        round_number=9,
        moments=[
            MomentPhysicalFacts(
                moment_index=1, title="观察刺拳", start=5.0, end=8.0,
                slow8x_video="s.mp4", audio_1x="a.mp3",
                beats=[
                    BeatPhysicalFacts(
                        moment_index=1, beat_index=1, start=5.0, end=5.5,
                        contact_dwell_ms=260, impact_transient_db=2.0,
                        peak_motion_speed=10.0, motion_blur_drop=0.0,
                        torso_turn_score=0.0, target_recoil_score=0.0,
                        suggested_power_level="feint_post",
                    )
                ],
            )
        ],
    )
    (facts_dir / "facts.json").write_text(facts.model_dump_json(indent=2), encoding="utf-8")

    monkeypatch.setattr(verify, "_ffprobe_json", lambda _: {
        "format": {"duration": "3", "size": "100"},
        "streams": [{"codec_type": "video", "width": 1920, "height": 1080}],
    })
    monkeypatch.setattr(verify, "_audio_rms_db", lambda *a, **kw: np.array([]))
    monkeypatch.setattr(verify, "audit_moment_evidence", lambda *a: ([], []))

    report = verify.audit_round_video(video, tmp_path, analysis, extract_frames=False)
    codes_seen = {i.code for i in report.lint_issues}
    assert "FACT_DWELL_CONFLICT" in codes_seen
    assert not report.automated_passed
