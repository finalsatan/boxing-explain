"""Behavior tests for commentary visual grounding, chirality gates, stat cards, and live sync sheets."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from boxing_explain.linter import lint_analysis
from boxing_explain.planner import plan_round_timeline
from boxing_explain.schemas import (
    BeatPhysicalFacts,
    CommentaryLine,
    LiveSegmentPlan,
    Moment,
    MomentBeat,
    MomentPhysicalFacts,
    NarrationItem,
    NarrationManifest,
    RoundAnalysis,
    RoundPhysicalFacts,
    ScheduledCommentary,
    StatCardSpec,
    TimelinePlan,
)
from boxing_explain.ui_overlay import render_stat_card_png
from boxing_explain.verify import build_live_sync_sheets


def _base_moment(*, start: float = 120.0, end: float = 123.0, beats: list[MomentBeat] | None = None) -> Moment:
    return Moment(
        category="combination",
        title="试探后接直拳",
        start=start,
        end=end,
        key_time=round((start + end) / 2, 2),
        actor="Bivol",
        techniques=["刺拳", "直拳"],
        narration="先刺拳测距再接直拳",
        teaching_point="节奏变化打破防守",
        confidence="high",
        beats=beats or [],
    )


def _base_analysis(
    *,
    start: float = 100.0,
    end: float = 160.0,
    commentary: list[CommentaryLine] | None = None,
    moments: list[Moment] | None = None,
) -> RoundAnalysis:
    return RoundAnalysis(
        number=10,
        start=start,
        end=end,
        summary="第十回合节奏控制",
        edge="比沃尔控距占优",
        intro_narration="第十回合开局",
        outro_narration="这一回合节奏清晰",
        lessons=["保持前手测距"],
        moments=moments if moments is not None else [_base_moment()],
        commentary=commentary or [],
    )


def _codes(issues) -> set[str]:
    return {i.code for i in issues}


def test_spatial_deixis_requires_in_range_visual_anchor() -> None:
    unanchored = _base_analysis(
        commentary=[CommentaryLine(start=105.0, text="屏幕右下角亮出前九回合统计，双方命中数拉开了。")]
    )
    assert "UNANCHORED_SPATIAL_DEIXIS" in _codes(lint_analysis(unanchored))

    anchored_ok = _base_analysis(
        commentary=[
            CommentaryLine(
                start=105.0,
                text="屏幕右下角亮出前九回合统计，双方命中数拉开了。",
                visual_anchor_ms=(105000, 113000),
            )
        ]
    )
    ok_codes = _codes(lint_analysis(anchored_ok))
    assert "UNANCHORED_SPATIAL_DEIXIS" not in ok_codes
    assert "ANCHOR_OUT_OF_RANGE" not in ok_codes

    out_of_range = _base_analysis(
        commentary=[
            CommentaryLine(
                start=102.0,
                text="屏幕右下角亮出前九回合统计，双方命中数拉开了。",
                visual_anchor_ms=(105000, 113000),
            )
        ]
    )
    assert "ANCHOR_OUT_OF_RANGE" in _codes(lint_analysis(out_of_range))


def test_planner_blocks_instead_of_shifting_anchored_line_out_of_window() -> None:
    # Live segment [100.0, 123.6], dur=23.6s, soft_limit = 23.6 - 3.5 = 20.1s (orig 120.1s).
    # Anchored line starts at 118.0s (rel 18.0s) with 4.0s audio; without anchor it would be
    # silently shifted back to rel 16.1s, which violates anchor_rel_start - 0.5 = 17.5s.
    squeezed = _base_analysis(
        commentary=[
            CommentaryLine(
                start=118.0,
                text="屏幕右下角亮出前九回合统计，比沃尔命中领先。",
                visual_anchor_ms=(118000, 123000),
            )
        ],
        moments=[_base_moment(start=120.0, end=123.0)],
    )
    manifest = NarrationManifest(
        round_number=10,
        backend="fake",
        voice="test",
        items={
            "live_01": NarrationItem(
                key="live_01",
                text=squeezed.commentary[0].text,
                audio_path="narration/live_01.mp3",
                duration=4.0,
            )
        },
    )
    plan = plan_round_timeline(squeezed, manifest)
    assert not plan.renderable
    assert plan.blocking_errors

    # Pair with a shorter line that fits inside the anchor window without leaving it.
    manifest_ok = NarrationManifest(
        round_number=10,
        backend="fake",
        voice="test",
        items={
            "live_01": NarrationItem(
                key="live_01",
                text=squeezed.commentary[0].text,
                audio_path="narration/live_01.mp3",
                duration=2.0,
            )
        },
    )
    plan_ok = plan_round_timeline(squeezed, manifest_ok)
    assert plan_ok.renderable
    assert not plan_ok.blocking_errors
    assert len(plan_ok.live_segments[0].scheduled) == 1
    assert plan_ok.live_segments[0].scheduled[0].rel_start >= 17.5


def test_unverified_hand_blocks_explicit_chirality_and_allows_neutral_wording() -> None:
    beat_unknown_specific = MomentBeat(
        mode="step",
        start=120.2,
        end=120.8,
        text="左手直拳探进内线",
        actor="Bivol",
        hand="unknown",
        power_level="crisp_snap",
    )
    assert "UNVERIFIED_HAND_SPECIFICITY" in _codes(
        lint_analysis(_base_analysis(moments=[_base_moment(beats=[beat_unknown_specific])]))
    )

    beat_unverified_specific = MomentBeat(
        mode="step",
        start=120.2,
        end=120.8,
        text="后手追击补一拳",
        actor="Bivol",
        hand="right",
        hand_verified=False,
        power_level="crisp_snap",
    )
    assert "UNVERIFIED_HAND_SPECIFICITY" in _codes(
        lint_analysis(_base_analysis(moments=[_base_moment(beats=[beat_unverified_specific])]))
    )

    beat_neutral = MomentBeat(
        mode="step",
        start=120.2,
        end=120.8,
        text="直拳试探再接摆拳",
        actor="Bivol",
        hand="unknown",
        hand_verified=False,
        power_level="crisp_snap",
    )
    assert "UNVERIFIED_HAND_SPECIFICITY" not in _codes(
        lint_analysis(_base_analysis(moments=[_base_moment(beats=[beat_neutral])]))
    )


def test_fact_hand_conflict_blocks_mismatched_dominant_hand() -> None:
    beat = MomentBeat(
        mode="step",
        start=120.2,
        end=120.8,
        text="右手直拳打穿中路",
        actor="Bivol",
        hand="right",
        hand_verified=True,
        power_level="crisp_snap",
    )
    analysis = _base_analysis(moments=[_base_moment(beats=[beat])])
    facts_conflict = RoundPhysicalFacts(
        round_number=10,
        moments=[
            MomentPhysicalFacts(
                moment_index=1,
                title="试探后接直拳",
                start=120.0,
                end=123.0,
                slow8x_video="facts/moment_01_slow8x.mp4",
                audio_1x="facts/moment_01_audio_1x.mp3",
                beats=[
                    BeatPhysicalFacts(
                        beat_index=1,
                        start=120.2,
                        end=120.8,
                        peak_motion_speed=26.0,
                        motion_blur_drop=12.0,
                        contact_dwell_ms=40,
                        torso_turn_score=10.0,
                        target_recoil_score=9.0,
                        impact_transient_db=6.0,
                        suggested_power_level="crisp_snap",
                        dominant_hand="left",
                    )
                ],
            )
        ],
    )
    assert "FACT_HAND_CONFLICT" in _codes(lint_analysis(analysis, facts=facts_conflict))

    facts_match = facts_conflict.model_copy(deep=True)
    facts_match.moments[0].beats[0].dominant_hand = "right"
    assert "FACT_HAND_CONFLICT" not in _codes(lint_analysis(analysis, facts=facts_match))


def test_render_stat_card_png_landscape_and_vertical(tmp_path: Path) -> None:
    card = StatCardSpec(
        title="前九回合有效命中",
        left_label="卡内洛",
        left_value="72 / 390",
        right_label="比沃尔",
        right_value="128 / 540",
        subtitle="CompuBox 统计",
    )
    for layout, expected_size in (("landscape", (1920, 1080)), ("vertical", (1080, 1920))):
        out_png = render_stat_card_png(tmp_path / f"card_{layout}.png", card, layout=layout)
        assert out_png.exists()
        with Image.open(out_png) as img:
            assert img.mode == "RGBA"
            assert img.size == expected_size
            alpha = img.getchannel("A")
            assert alpha.getextrema()[1] > 0
            if layout == "vertical":
                bbox = alpha.getbbox()
                assert bbox is not None
                # 竖屏数据卡必须位于字幕区（y=1300..1520）之下，不与顶部标题/状态胶囊叠加
                assert bbox[1] >= 1520
                assert bbox[3] <= 1760


def test_build_live_sync_sheets_generates_contact_sheet(tmp_path: Path) -> None:
    parts_dir = tmp_path / "parts"
    out_dir = tmp_path / "audit_frames"
    parts_dir.mkdir()
    live_mp4 = parts_dir / "01a_live.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=6",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(live_mp4),
        ],
        check=True,
    )
    timeline = TimelinePlan(
        round_number=10,
        full_mode=True,
        live_segments=[
            LiveSegmentPlan(
                seg_index=1,
                start=100.0,
                end=106.0,
                duration=6.0,
                speech_duration=4.0,
                silence_ratio=0.333,
                scheduled=[
                    ScheduledCommentary(key="live_01", orig_start=100.5, rel_start=0.5, duration=2.0),
                    ScheduledCommentary(key="live_02", orig_start=103.5, rel_start=3.5, duration=2.0),
                ],
            )
        ],
    )
    sheets = build_live_sync_sheets(parts_dir, out_dir, timeline)
    assert len(sheets) == 1
    assert sheets[0].name == "sync_live_commentary.jpg"
    assert sheets[0].exists()
    with Image.open(sheets[0]) as img:
        assert img.size == (1280, 360)


def test_chirality_flip_probe_and_c2_degradation() -> None:
    from boxing_explain.analyze import (
        ChiralityProbeResult,
        apply_chirality_degradation,
        verify_hand_chirality_flip,
    )
    from boxing_explain.vision_adapter import FakeVisionModel, ImageInput

    img = Image.new("RGB", (120, 80), color=(40, 80, 140))
    frames = [ImageInput(alias="F001", image=img, source_ms=1000, sha256="abc")]

    consistent_model = FakeVisionModel(
        rule=lambda req, _schema: ChiralityProbeResult(
            torso_view="back_visible",
            stationary_guard_hand="right" if req.stage == "P03_chirality_orig" else "left",
            punching_hand="left" if req.stage == "P03_chirality_orig" else "right",
        )
    )
    ok, reason = verify_hand_chirality_flip(
        consistent_model,
        frames,
        actor_desc="比沃尔（黑短裤）",
        claimed_hand="left",
        stance="orthodox",
    )
    assert ok is True
    assert reason == "flip_consistent"

    # 模拟语言先验脑补：原图与镜像图都输出 right，不满足反演律
    prior_biased_model = FakeVisionModel(
        rule=lambda _req, _schema: ChiralityProbeResult(
            torso_view="back_visible",
            stationary_guard_hand="left",
            punching_hand="right",
        )
    )
    ok2, reason2 = verify_hand_chirality_flip(
        prior_biased_model,
        frames,
        actor_desc="比沃尔（黑短裤）",
        claimed_hand="right",
        stance="orthodox",
    )
    assert ok2 is False
    assert "flip_inconsistent" in reason2

    beat = MomentBeat(
        mode="step",
        start=120.2,
        end=120.8,
        text="顺势打出右直拳，打完一步撤离。",
        actor="比沃尔",
        hand="right",
        power_level="crisp_snap",
    )
    degraded = apply_chirality_degradation(beat)
    assert degraded.hand == "unknown"
    assert degraded.hand_verified is False
    assert "右" not in degraded.text
    analysis = _base_analysis(moments=[_base_moment(beats=[degraded])])
    assert "UNVERIFIED_HAND_SPECIFICITY" not in _codes(lint_analysis(analysis))


def test_eval_harness_ac09_hand_chirality_gate() -> None:
    from boxing_explain.eval_harness import (
        CandidateSpanPred,
        CasePrediction,
        EvalCase,
        GoldResolution,
        compute_metrics,
    )

    case = EvalCase(
        case_id="c1",
        fight_slug="2022-05-07_canelo-vs-bivol",
        round_number=10,
        window_start_ms=0,
        window_end_ms=10_000,
        topic="punch",
        scenario_tag="clear_exchange",
    )
    gold = GoldResolution(
        case_id="c1",
        gold_intervals=[(1000, 3000)],
        acceptable_actions=["jab"],
        hand="left",
    )
    wrong_hand_pred = CasePrediction(
        case_id="c1",
        candidates=[CandidateSpanPred(start_ms=1000, end_ms=3000, topic_tags=["punch"], score=0.9)],
        predicted_action="jab",
        predicted_hand="right",
        verdicts=["supported"],
        evidence_refs_valid=True,
    )
    metrics_bad, breakdown_bad = compute_metrics([case], [gold], [wrong_hand_pred])
    assert metrics_bad.hand_accuracy == 0.0
    assert metrics_bad.gates_passed["AC-09_hand_chirality"] is False
    assert "c1" in breakdown_bad["hand_chirality_flip"]

    right_hand_pred = wrong_hand_pred.model_copy(update={"predicted_hand": "left"})
    metrics_ok, _ = compute_metrics([case], [gold], [right_hand_pred])
    assert metrics_ok.hand_accuracy == 1.0
    assert metrics_ok.gates_passed["AC-09_hand_chirality"] is True


def _make_person_pose(
    cx: float,
    cy: float,
    *,
    scale: float = 80.0,
    l_wrist_offset: tuple[float, float] = (-20.0, -10.0),
    r_wrist_offset: tuple[float, float] = (20.0, -10.0),
    score: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    kpt = np.zeros((17, 2), dtype=np.float32)
    sc = np.full((17,), score, dtype=np.float32)
    # 头部、双肩、双肘、双腕、双髋
    kpt[0] = [cx, cy - 0.50 * scale]
    kpt[1] = [cx - 0.10 * scale, cy - 0.55 * scale]
    kpt[2] = [cx + 0.10 * scale, cy - 0.55 * scale]
    kpt[3] = [cx - 0.20 * scale, cy - 0.50 * scale]
    kpt[4] = [cx + 0.20 * scale, cy - 0.50 * scale]
    kpt[5] = [cx - 0.45 * scale, cy]
    kpt[6] = [cx + 0.45 * scale, cy]
    kpt[7] = [cx - 0.50 * scale + 0.5 * l_wrist_offset[0], cy + 0.20 * scale]
    kpt[8] = [cx + 0.50 * scale + 0.5 * r_wrist_offset[0], cy + 0.20 * scale]
    kpt[9] = [kpt[5, 0] + l_wrist_offset[0], kpt[5, 1] + l_wrist_offset[1]]
    kpt[10] = [kpt[6, 0] + r_wrist_offset[0], kpt[6, 1] + r_wrist_offset[1]]
    kpt[11] = [cx - 0.35 * scale, cy + 1.10 * scale]
    kpt[12] = [cx + 0.35 * scale, cy + 1.10 * scale]
    kpt[13] = [cx - 0.35 * scale, cy + 1.80 * scale]
    kpt[14] = [cx + 0.35 * scale, cy + 1.80 * scale]
    kpt[15] = [cx - 0.35 * scale, cy + 2.40 * scale]
    kpt[16] = [cx + 0.35 * scale, cy + 2.40 * scale]
    return kpt, sc


def test_pose_chirality_geometry_left_right_and_defense() -> None:
    from boxing_explain.pose_chirality import estimate_beat_hand_from_poses

    # 1. 左刺拳：右手始终贴颌，左手大幅前伸，且整个人同步向前移动（检验躯干归一化不被位移欺骗）
    left_seq = []
    for t in range(10):
        ext = 15.0 + (110.0 if 3 <= t <= 6 else 10.0 * t / 9.0)
        kp, sc = _make_person_pose(
            cx=320.0 - t * 4.0,
            cy=160.0,
            l_wrist_offset=(-ext, -12.0),
            r_wrist_offset=(12.0, -28.0),
        )
        left_seq.append((kp[None, ...], sc[None, ...]))
    est_left = estimate_beat_hand_from_poses(left_seq, frame_width=640, frame_height=360)
    assert est_left.dominant_hand == "left"
    assert est_left.hand_displacement_ratio is not None and est_left.hand_displacement_ratio >= 1.4

    # 2. 右直拳：左手贴颌，右手前伸
    right_seq = []
    for t in range(10):
        ext = 15.0 + (115.0 if 3 <= t <= 6 else 10.0 * t / 9.0)
        kp, sc = _make_person_pose(
            cx=280.0 + t * 3.0,
            cy=160.0,
            l_wrist_offset=(-12.0, -28.0),
            r_wrist_offset=(ext, -10.0),
        )
        right_seq.append((kp[None, ...], sc[None, ...]))
    est_right = estimate_beat_hand_from_poses(right_seq, frame_width=640, frame_height=360)
    assert est_right.dominant_hand == "right"
    assert est_right.hand_displacement_ratio is not None and est_right.hand_displacement_ratio >= 1.4

    # 3. 纯双拳护颌后撤：双手均无明显伸展，必须保守返回 unknown
    guard_seq = []
    for t in range(10):
        kp, sc = _make_person_pose(
            cx=320.0 + t * 8.0,
            cy=160.0,
            l_wrist_offset=(-14.0, -26.0),
            r_wrist_offset=(14.0, -26.0),
        )
        guard_seq.append((kp[None, ...], sc[None, ...]))
    est_guard = estimate_beat_hand_from_poses(guard_seq, frame_width=640, frame_height=360)
    assert est_guard.dominant_hand == "unknown"
