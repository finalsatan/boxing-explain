"""离线单元测试：eval v2 逐事件评测、Studio 感知复核 API、以及 discovery/analyze 感知层融合。"""

from __future__ import annotations

import json
from pathlib import Path

from boxing_explain.analyze import bind_perception_to_beats, format_perception_events_table
from boxing_explain.discovery import MergeProvenance, MergedCandidate, rank_and_select_candidates
from boxing_explain.eval_v2 import (
    compute_v2_bundle_hash,
    evaluate_perception_v2,
    export_perception_to_eval_v2_case,
    format_v2_report,
    load_v2_cases,
    save_v2_cases,
)
from boxing_explain.pipeline import FightPaths
from boxing_explain.schemas import (
    Moment,
    MomentBeat,
    PunchEvent,
    RoundAnalysis,
    RoundPerception,
)
from boxing_explain.studio.readers import load_round_perception_payload
from boxing_explain.studio.server import StudioContext, StudioRequestHandler


def _ev(
    eid: str,
    peak_ms: int,
    *,
    actor: str = "boxer_A",
    hand_side: str = "left",
    hand_role: str = "lead",
    punch_type: str = "straight",
    lead_subtype: str = "jab_flick",
    outcome: str = "blocked",
    visibility: str = "clear",
) -> PunchEvent:
    return PunchEvent(
        event_id=eid,
        actor=actor,  # type: ignore[arg-type]
        hand_side=hand_side,  # type: ignore[arg-type]
        hand_role=hand_role,  # type: ignore[arg-type]
        punch_type=punch_type,  # type: ignore[arg-type]
        lead_subtype=lead_subtype,  # type: ignore[arg-type]
        outcome=outcome,  # type: ignore[arg-type]
        onset_ms=peak_ms - 120,
        peak_ms=peak_ms,
        end_ms=peak_ms + 140,
        confidence={"punch_type": 0.85, "lead_subtype": 0.82},
        visibility=visibility,  # type: ignore[arg-type]
    )


def test_eval_v2_metrics_confusion_and_bundle_hash(tmp_path: Path) -> None:
    gold_perc = RoundPerception(
        round_number=1,
        fps=25.0,
        start_ms=45000,
        end_ms=112000,
        events=[
            _ev("E1", 50000, lead_subtype="jab_flick"),
            _ev("E2", 52000, lead_subtype="post"),
            _ev("E3", 54000, hand_side="right", hand_role="rear", punch_type="straight", lead_subtype="none", outcome="landed"),
            _ev("E4", 56000, punch_type="hook", lead_subtype="none", visibility="partial"),
        ],
    )
    case = export_perception_to_eval_v2_case(gold_perc, fight_slug="demo-fight", split="dev")
    p_jsonl = save_v2_cases([case], tmp_path / "dev.jsonl")
    reloaded = load_v2_cases(p_jsonl)
    assert compute_v2_bundle_hash([case]) == compute_v2_bundle_hash(reloaded)

    # 预测：E2 误判成 jab_flick（模拟旧模型把顶架叫成刺拳）
    preds = [
        _ev("P1", 50020, lead_subtype="jab_flick"),
        _ev("P2", 52030, lead_subtype="jab_flick"),
        _ev("P3", 54010, hand_side="right", hand_role="rear", punch_type="straight", lead_subtype="none", outcome="landed"),
        _ev("P4", 56000, punch_type="hook", lead_subtype="none", visibility="partial"),
    ]
    m = evaluate_perception_v2(reloaded, {case.case_id: preds}, tolerance_frames=2)
    assert m.num_matched_events == 4
    assert m.event_f1 == 1.0
    assert m.actor_accuracy == 1.0
    assert m.lead_subtype_accuracy == 0.5
    assert m.lead_subtype_confusion["post"]["jab_flick"] == 1
    assert "Eval v2" in format_v2_report(m)


def test_discovery_and_analyze_perception_binding() -> None:
    perc = RoundPerception(
        round_number=1,
        boxer_names={"boxer_A": "泰森", "boxer_B": "辛格尔顿"},
        events=[
            _ev("R01-E0001", 61000, lead_subtype="jab_flick"),
            _ev("R01-E0002", 61800, lead_subtype="post"),
            _ev("R01-E0003", 62500, actor="boxer_B", hand_side="right", hand_role="rear", punch_type="straight", lead_subtype="none"),
        ],
    )
    table = format_perception_events_table(perc, 60000, 63000)
    assert "R01-E0001" in table and "R01-E0002" in table and "subtype=post" in table

    # discovery 加权测试：同一基础分，有丰富前手子类的窗口得分更高
    c1 = MergedCandidate(
        candidate_id="c1",
        start_ms=50000,
        end_ms=53000,
        topic_tags=["distance"],
        potential="medium",
        visibility="clear",
        evidence_aliases=["F001"],
        reasons=["无动作窗口"],
        merge_provenance=MergeProvenance(draft_indices=[0], spans=[(50000, 53000)], merge_iou=0.5, max_span_ms=15000),
    )
    c2 = MergedCandidate(
        candidate_id="c2",
        start_ms=60500,
        end_ms=63000,
        topic_tags=["distance"],
        potential="medium",
        visibility="clear",
        evidence_aliases=["F002"],
        reasons=["含轻刺与顶架交锋窗口"],
        merge_provenance=MergeProvenance(draft_indices=[1], spans=[(60500, 63000)], merge_iou=0.5, max_span_ms=15000),
    )
    ranked = rank_and_select_candidates([c1, c2], max_clips=2, perception=perc)
    assert ranked[0].candidate_id == "c2"

    # bind_perception_to_beats 自动绑定 event_ids 与拳型/子类
    ana = RoundAnalysis(
        number=1,
        start=45.0,
        end=112.0,
        summary="s",
        edge="e",
        intro_narration="i",
        outro_narration="o",
        lessons=["l"],
        moments=[
            Moment(
                category="offense",
                title="t",
                start=60.5,
                end=62.2,
                key_time=61.0,
                actor="泰森",
                techniques=["刺拳"],
                narration="前手轻刺。",
                teaching_point="tp",
                confidence="high",
                beats=[MomentBeat(mode="slow", start=60.8, end=61.3, text="前手轻刺试探。")],
            )
        ],
    )
    bound = bind_perception_to_beats(ana, perc)
    b0 = bound.moments[0].beats[0]
    assert b0.event_ids == ["R01-E0001"]
    assert b0.hand_role == "lead"
    assert b0.punch_type == "straight"
    assert b0.lead_subtype == "jab_flick"


def test_studio_perception_reader_and_http_roundtrip(tmp_path: Path) -> None:
    slug = "1985-04-10_demo"
    paths = FightPaths(slug=slug, root=tmp_path)
    pp = paths.round_perception(1)
    pp.parent.mkdir(parents=True, exist_ok=True)
    perc = RoundPerception(
        round_number=1,
        events=[_ev("R01-E0001", 61000, lead_subtype="jab_power")],
    )
    pp.write_text(perc.model_dump_json(indent=2), encoding="utf-8")

    payload = load_round_perception_payload(paths, 1)
    assert payload["exists"] is True
    assert payload["summary"]["total"] == 1
    assert payload["summary"]["verified"] == 0

    # 通过 StudioRequestHandler 内部 HTTP 逻辑验证 GET / PUT / export-eval
    import io

    ctx = StudioContext(root=tmp_path)

    class _DummyServer:
        def __init__(self, c: StudioContext) -> None:
            self.studio_ctx = c

    def _call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        handler = StudioRequestHandler.__new__(StudioRequestHandler)
        handler.server = _DummyServer(ctx)  # type: ignore[assignment]
        handler.path = path
        handler.command = method
        handler.headers = {"Content-Length": str(len(raw))}  # type: ignore[assignment]
        handler.rfile = io.BytesIO(raw)
        out_buf = io.BytesIO()
        handler.wfile = out_buf
        status_box: list[int] = []

        def _send_resp(code: int, _msg=None):
            status_box.append(int(code))

        handler.send_response = _send_resp  # type: ignore[method-assign]
        handler.send_header = lambda k, v: None  # type: ignore[method-assign]
        handler.end_headers = lambda: None  # type: ignore[method-assign]
        getattr(handler, f"do_{method}")()
        return status_box[0], json.loads(out_buf.getvalue().decode("utf-8"))

    st, data = _call("GET", f"/api/fights/{slug}/rounds/1/perception")
    assert st == 200 and data["summary"]["total"] == 1

    # 人工核验并 PUT 保存
    data["perception"]["events"][0]["human_verified"] = True
    data["perception"]["events"][0]["source"] = "human"
    st2, data2 = _call("PUT", f"/api/fights/{slug}/rounds/1/perception", {"perception": data["perception"]})
    assert st2 == 200 and data2["summary"]["verified"] == 1

    # 导出 Eval v2
    st3, data3 = _call("POST", f"/api/fights/{slug}/rounds/1/perception/export-eval", {"split": "dev", "only_verified": True})
    assert st3 == 200 and data3["ok"] is True and data3["num_events"] == 1
    assert (tmp_path / data3["path"]).is_file()
