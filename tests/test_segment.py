"""测试回合切分规则 merge_rounds。"""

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
