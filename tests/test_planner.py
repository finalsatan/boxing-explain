"""测试 P0 TimelinePlanner：真实时长排布、留白校验、atempo 局部自愈与严重溢出修复请求。"""

from pathlib import Path

import pytest

from boxing_explain.planner import load_timeline_plan, plan_round_timeline, save_timeline_plan
from boxing_explain.schemas import (
    CommentaryLine,
    Moment,
    MomentBeat,
    NarrationItem,
    NarrationManifest,
    RoundAnalysis,
)


def _make_manifest(durations: dict[str, float]) -> NarrationManifest:
    return NarrationManifest(
        round_number=1,
        backend="mock",
        voice="mock",
        items={
            k: NarrationItem(key=k, text="测试解说词内容" * 3, audio_path=f"narration/{k}.mp3", duration=d)
            for k, d in durations.items()
        },
    )


def _base_analysis(commentary: list[CommentaryLine]) -> RoundAnalysis:
    return RoundAnalysis(
        number=1,
        start=0.0,
        end=40.0,
        summary="测试总结",
        edge="红方占优",
        intro_narration="开场",
        outro_narration="片尾",
        lessons=["要点一"],
        commentary=commentary,
        moments=[
            Moment(
                category="counter",
                title="拉反击",
                start=20.0,
                end=23.0,
                key_time=21.5,
                actor="红方",
                techniques=["后仰", "右直拳"],
                narration="精讲总词",
                teaching_point="后仰同时蓄力反击",
                confidence="high",
                beats=[
                    MomentBeat(mode="slow", start=20.0, end=21.5, text="先看他后仰让过刺拳。"),
                    MomentBeat(mode="freeze", start=21.5, text="停在这里看重心压在后腿。", show_teaching_point=True),
                ],
            )
        ],
    )


def test_planner_ok_with_proper_gap_and_beats(tmp_path: Path):
    analysis = _base_analysis([
        CommentaryLine(start=1.0, text="开局双方先用刺拳测距。"),
        CommentaryLine(start=10.0, text="注意红方开始悄悄压缩步伐。"),
    ])
    manifest = _make_manifest({
        "live_01": 4.0,
        "live_02": 4.5,
        "moment_01_b01": 3.0,
        "moment_01_b02": 2.5,
        "outro": 4.0,
    })
    plan = plan_round_timeline(analysis, manifest)
    assert plan.ok
    assert not plan.overflow_fixes
    assert len(plan.live_segments) == 2
    assert plan.live_segments[0].pre_moment_gap >= 3.5
    assert len(plan.moments) == 1
    assert len(plan.moments[0].beats) == 2
    assert plan.moments[0].beats[1].speed == 0.0

    saved = save_timeline_plan(plan, tmp_path)
    assert saved.exists()
    reloaded = load_timeline_plan(tmp_path)
    assert reloaded is not None
    assert reloaded.round_number == 1


def test_planner_heals_mild_overflow_with_atempo():
    # 原速段 [0, 23.6]，hard_limit=23.25，两句共 22.8s 放不下 0.45s 间隔，轻微超窗约 5% -> 应触发 atempo 自愈
    analysis = _base_analysis([
        CommentaryLine(start=0.0, text="第一句比较长的伴随解说"),
        CommentaryLine(start=12.0, text="第二句稍微超了一点点时间"),
    ])
    manifest = _make_manifest({
        "live_01": 12.0,
        "live_02": 11.4,  # 12.0 + 0.45 + 11.4 = 23.85 > 23.25，avail_hard = 10.8 -> needed_tempo ≈ 1.056 <= 1.12
        "moment_01_b01": 2.5,
        "moment_01_b02": 2.5,
        "outro": 3.0,
    })
    plan = plan_round_timeline(analysis, manifest, min_silence_ratio=0.0)
    assert not plan.overflow_fixes
    assert len(plan.live_segments[0].scheduled) == 2
    assert 1.01 < plan.live_segments[0].scheduled[1].recommended_atempo <= 1.12


def test_planner_emits_overflow_fix_request_on_severe_overflow():
    analysis = _base_analysis([
        CommentaryLine(start=0.0, text="第一句非常长的解说词"),
        CommentaryLine(start=15.0, text="第二句严重超长根本塞不进这个原速段里面去"),
    ])
    manifest = _make_manifest({
        "live_01": 15.0,
        "live_02": 15.0,
        "moment_01_b01": 2.5,
        "moment_01_b02": 2.5,
        "outro": 3.0,
    })
    plan = plan_round_timeline(analysis, manifest)
    assert not plan.ok
    assert len(plan.overflow_fixes) == 1
    fx = plan.overflow_fixes[0]
    assert fx.key == "live_02"
    assert fx.suggested_max_chars >= 8


def test_step_mode_play_and_hold_timing():
    from boxing_explain.planner import plan_beat_timing

    b_step = MomentBeat(mode="step", start=1600.76, end=1600.96, play_speed=0.50, text="右手直拳开路。")
    p = plan_beat_timing(b_step, clip_dur=1.2, is_last=False)
    # 0.20s / 0.50 = 0.40s 推进到触点，剩余 ~0.88s 原地定格
    assert p["speed"] == pytest.approx(0.50)
    assert p["play_dur"] == pytest.approx(0.40)
    assert p["hold_dur"] > 0.70
    assert p["total_dur"] == pytest.approx(1.28)


def test_planner_covers_boundary_commentary_without_dead_zone():
    # moment [20.0, 23.0] -> trigger_t = 23.6; 23.05 落在旧逻辑 [22.4, 23.1) 盲区，39.2 落在收尾段 < 38.8 盲区
    analysis = _base_analysis([
        CommentaryLine(start=23.05, text="刚打完这一拳马上观察站位。"),
        CommentaryLine(start=39.2, text="回合收尾前最后一句观察。"),
    ])
    manifest = _make_manifest({
        "live_01": 1.8,
        "live_02": 0.4,
        "moment_01_b01": 2.5,
        "moment_01_b02": 2.5,
        "outro": 3.0,
    })
    plan = plan_round_timeline(analysis, manifest, min_pre_moment_gap=0.0, min_silence_ratio=0.0)
    scheduled_keys = [sc.key for seg in plan.live_segments for sc in seg.scheduled]
    assert scheduled_keys == ["live_01", "live_02"]
    assert plan.ok
