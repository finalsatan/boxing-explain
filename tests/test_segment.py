"""测试回合切分规则 merge_rounds。"""

from pathlib import Path

from boxing_explain.schemas import TimelineSpan
from boxing_explain.segment import merge_rounds


def test_merge_rounds_bridges_short_replay_and_splits_on_break():
    spans = [
        TimelineSpan(start=0.0, end=25.0, state="other"),
        # 回合 1 中间夹了一段 10 秒回放（< 30s），应合并为同一回合
        TimelineSpan(start=30.0, end=120.0, state="live", round_hint=1),
        TimelineSpan(start=120.0, end=130.0, state="replay"),
        TimelineSpan(start=130.0, end=210.0, state="live", round_hint=1),
        # 回合间休息 60 秒（> 30s），应切开
        TimelineSpan(start=210.0, end=270.0, state="break"),
        # 回合 2
        TimelineSpan(start=270.0, end=450.0, state="live", round_hint=2),
    ]
    rounds = merge_rounds(spans)
    assert len(rounds) == 2
    assert (rounds[0].number, rounds[0].start, rounds[0].end) == (1, 30.0, 210.0)
    assert (rounds[1].number, rounds[1].start, rounds[1].end) == (2, 270.0, 450.0)


def test_merge_rounds_drops_short_false_positives():
    spans = [
        TimelineSpan(start=10.0, end=35.0, state="live"),  # 仅 25s < MIN_ROUND(45s)，应丢弃
        TimelineSpan(start=100.0, end=280.0, state="live", round_hint=1),
    ]
    rounds = merge_rounds(spans)
    assert len(rounds) == 1
    assert rounds[0].start == 100.0


def test_merge_rounds_fallback_sequential_on_bad_hints():
    spans = [
        TimelineSpan(start=0.0, end=180.0, state="live", round_hint=3),
        TimelineSpan(start=240.0, end=420.0, state="live", round_hint=3),  # 重复回合号，不严格递增
        TimelineSpan(start=480.0, end=660.0, state="live", round_hint=None),
    ]
    rounds = merge_rounds(spans)
    assert [r.number for r in rounds] == [1, 2, 3]


def test_merge_rounds_keeps_valid_partial_fight_hints():
    spans = [
        TimelineSpan(start=0.0, end=180.0, state="live", round_hint=5),
        TimelineSpan(start=240.0, end=420.0, state="live", round_hint=6),
    ]
    rounds = merge_rounds(spans)
    assert [r.number for r in rounds] == [5, 6]


def test_stage_segment_wires_arguments_and_respects_force(tmp_path: Path, monkeypatch):
    from PIL import Image
    from boxing_explain import segment as segment_mod
    from boxing_explain.pipeline import FightPaths, stage_segment
    from boxing_explain.schemas import Fighter, TimelineBatch

    paths = FightPaths(slug="2026-01-01_a-vs-b", root=tmp_path)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    (paths.cache_dir / "video.mp4").write_bytes(b"fake-mp4")
    paths.fight_dir.mkdir(parents=True, exist_ok=True)
    (paths.fight_dir / "info.json").write_text('{"title": "A vs B"}', encoding="utf-8")

    llm_calls = {"count": 0}
    tiny_img = Image.new("RGB", (4, 4))
    monkeypatch.setattr(segment_mod, "duration", lambda _p: 90.0)
    monkeypatch.setattr(segment_mod, "extract_frames", lambda *a, **kw: [(0.0, tiny_img)])
    monkeypatch.setattr(segment_mod, "contact_sheets", lambda *a, **kw: [(tiny_img, 0.0, 90.0)])

    def fake_ask(_sys, _content, _schema, **_kw):
        llm_calls["count"] += 1
        return TimelineBatch(
            fighters=[Fighter(name="A", appearance="red"), Fighter(name="B", appearance="blue")],
            spans=[TimelineSpan(start=10.0, end=80.0, state="live", round_hint=1)],
        )

    monkeypatch.setattr(segment_mod.llm, "ask", fake_ask)

    seg = stage_segment(paths, log=lambda _msg: None)
    assert llm_calls["count"] == 1
    assert paths.segmentation_json.exists()
    assert len(seg.rounds) == 1
    assert seg.rounds[0].number == 1

    # force=True 时必须重新切分，不能被 segment() 内部缓存短路
    seg_forced = stage_segment(paths, force=True, log=lambda _msg: None)
    assert llm_calls["count"] == 2
    assert len(seg_forced.rounds) == 1
