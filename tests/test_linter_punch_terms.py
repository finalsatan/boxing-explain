"""离线单元测试：taxonomy@2 前手子类术语规范与感知事件 Linter 门禁。"""

from __future__ import annotations

from boxing_explain.knowledge import (
    ACTION_CODES,
    ACTION_PARENT,
    LEAD_NON_PUNCH_CODES,
    TAXONOMY_VERSION,
    get_knowledge_by_id,
    search_knowledge,
)
from boxing_explain.linter import lint_analysis
from boxing_explain.punch_terms import detect_terms, subtype_conflicts, unclassified_heavy_phrases
from boxing_explain.schemas import (
    Moment,
    MomentBeat,
    PunchEvent,
    RoundAnalysis,
    RoundPerception,
)


def _round_with_beat(beat: MomentBeat) -> RoundAnalysis:
    return RoundAnalysis(
        number=1,
        start=45.0,
        end=112.0,
        summary="测试回合",
        edge="boxer_A 占优",
        intro_narration="测试开场。",
        outro_narration="测试总结。",
        lessons=["分清刺拳与直拳"],
        moments=[
            Moment(
                category="offense",
                title="前手控距测试",
                start=60.0,
                end=63.0,
                key_time=61.0,
                actor="boxer_A",
                techniques=["刺拳控距"],
                narration=beat.text,
                teaching_point="分清刺拳与直拳控距",
                confidence="high",
                beats=[beat],
            )
        ],
    )


def _event(**overrides) -> PunchEvent:
    base = dict(
        event_id="R01-E0001",
        actor="boxer_A",
        hand_side="left",
        hand_role="lead",
        punch_type="straight",
        lead_subtype="jab_flick",
        target="guard",
        outcome="blocked",
        onset_ms=60500,
        peak_ms=60700,
        end_ms=60900,
        extension_dwell_ms=40,
        confidence={"actor": 0.95, "hand_role": 0.92, "punch_type": 0.9, "lead_subtype": 0.85},
        visibility="clear",
    )
    base.update(overrides)
    return PunchEvent(**base)


def test_taxonomy_v2_and_new_knowledge_entries() -> None:
    assert TAXONOMY_VERSION == "boxing-taxonomy@2"
    for code in ("jab_flick", "jab_power", "jab_double", "lead_post", "lead_paw", "lead_feint"):
        assert code in ACTION_CODES
        assert ACTION_PARENT[code] == "jab"
    assert {"lead_post", "lead_paw", "lead_feint"} == LEAD_NON_PUNCH_CODES

    for kid in ("kb-power-jab-001", "kb-jab-distance-001", "kb-cross-distance-001", "kb-lead-post-001"):
        entry = get_knowledge_by_id(kid)
        assert entry is not None and entry.reviewed

    assert search_knowledge(["刺拳控距"], limit=1)[0].knowledge_id == "kb-jab-distance-001"
    assert search_knowledge(["后手直拳控距"], limit=1)[0].knowledge_id == "kb-cross-distance-001"
    assert search_knowledge(["伸臂顶架"], limit=1)[0].knowledge_id == "kb-lead-post-001"


def test_punch_terms_detection_and_conflicts() -> None:
    hits = detect_terms("先用前手直拳打开抱架，再接伸臂顶架控距")
    assert ("前手直拳", "jab_power") in hits
    assert ("伸臂顶架", "post") in hits
    assert unclassified_heavy_phrases("左手一记又快又准的重拳") == ["左手一记又快又准的重拳"]
    assert unclassified_heavy_phrases("左手一记前手勾拳") == []

    assert subtype_conflicts("前手刺拳点一下", lead_subtype="post")
    assert not subtype_conflicts("前手伸臂顶架卡住距离", lead_subtype="post")
    assert subtype_conflicts("一记后手直拳追击", hand_role="lead")


def test_linter_blocks_ambiguous_and_unclassified_heavy() -> None:
    beat = MomentBeat(
        mode="slow",
        start=60.3,
        end=61.8,
        text="比沃尔左手一记又快又准的重拳直接抽过去。",
        hand="left",
        hand_verified=True,
    )
    issues = lint_analysis(_round_with_beat(beat))
    assert any(i.code == "AMBIGUOUS_TERM" and i.severity == "error" for i in issues)


def test_linter_perception_gates_cover_all_cases() -> None:
    # 1) PUNCH_CLAIM_UNBOUND: 有具体拳种词但未绑定 event_ids
    ev_flick = _event(event_id="R01-E0001", lead_subtype="jab_flick")
    ev_post = _event(event_id="R01-E0002", lead_subtype="post", extension_dwell_ms=320)
    ev_cross = _event(
        event_id="R01-E0003",
        hand_side="right",
        hand_role="rear",
        punch_type="straight",
        lead_subtype="none",
        outcome="landed",
    )
    ev_low = _event(
        event_id="R01-E0004",
        lead_subtype="jab_power",
        confidence={"lead_subtype": 0.55},
    )
    perc = RoundPerception(round_number=1, events=[ev_flick, ev_post, ev_cross, ev_low])

    b_unbound = MomentBeat(mode="slow", start=60.3, end=61.5, text="前手轻刺试探一下。")
    codes = {i.code for i in lint_analysis(_round_with_beat(b_unbound), perception=perc)}
    assert "PUNCH_CLAIM_UNBOUND" in codes

    # 2) LEAD_SUBTYPE_MISMATCH: post 写成刺拳
    b_post_bad = MomentBeat(
        mode="slow", start=60.3, end=61.5, text="左手刺拳点在拳套上。", event_ids=["R01-E0002"]
    )
    codes = {i.code for i in lint_analysis(_round_with_beat(b_post_bad), perception=perc)}
    assert "LEAD_SUBTYPE_MISMATCH" in codes

    # 3) PUNCH_TYPE_MISMATCH: 后手直拳写成刺拳
    b_cross_bad = MomentBeat(
        mode="slow", start=60.3, end=61.5, text="前手刺拳抢先手。", event_ids=["R01-E0003"]
    )
    codes = {i.code for i in lint_analysis(_round_with_beat(b_cross_bad), perception=perc)}
    assert "PUNCH_TYPE_MISMATCH" in codes

    # 4) OUTCOME_UNVERIFIED: blocked 事件说命中
    b_hit_bad = MomentBeat(
        mode="slow", start=60.3, end=61.5, text="前手轻刺直接打中下巴。", event_ids=["R01-E0001"]
    )
    codes = {i.code for i in lint_analysis(_round_with_beat(b_hit_bad), perception=perc)}
    assert "OUTCOME_UNVERIFIED" in codes

    # 5) LOW_CONFIDENCE_CLAIM: 置信度 0.55 用细分词
    b_low = MomentBeat(
        mode="slow", start=60.3, end=61.5, text="一记前手直拳顶住距离。", event_ids=["R01-E0004"]
    )
    issues_low = lint_analysis(_round_with_beat(b_low), perception=perc)
    assert any(i.code == "LOW_CONFIDENCE_CLAIM" and i.severity == "warning" for i in issues_low)

    # 6) 合法绑定：零报错
    b_ok = MomentBeat(
        mode="slow",
        start=60.3,
        end=61.5,
        text="后手直拳直接命中对手。",
        hand="right",
        hand_verified=True,
        event_ids=["R01-E0003"],
    )
    errs = [i for i in lint_analysis(_round_with_beat(b_ok), perception=perc) if i.severity == "error"]
    assert errs == []
