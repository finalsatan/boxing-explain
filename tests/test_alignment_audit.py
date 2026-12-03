"""音画对齐与防错位硬门禁测试（Alignment Gate）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from boxing_explain.schemas import CommentaryLine, Moment, MomentBeat, RoundAnalysis
from boxing_explain.verify import check_analysis_alignment, detect_scene_cuts


def _make_round(**overrides) -> RoundAnalysis:
    base = dict(
        number=7,
        start=100.0,
        end=280.0,
        summary="测试回合",
        edge="比沃尔占优",
        intro_narration="开场",
        outro_narration="片尾",
        lessons=["要点1"],
        moments=[
            Moment(
                category="defense",
                title="高抱架防守",
                start=120.0,
                end=123.0,
                key_time=122.2,
                actor="比沃尔",
                techniques=["高抱架"],
                narration="慢放看清楚高抱架防守动作。",
                teaching_point="高抱架稳住重心",
                confidence="high",
                enabled=True,
            )
        ],
        commentary=[
            CommentaryLine(start=101.0, text="回合开打，双方中圈试探。"),
            CommentaryLine(start=273.0, text="最后几秒，铃声响起，回合顺利打完。"),
        ],
    )
    base.update(overrides)
    return RoundAnalysis(**base)


def test_alignment_passes_on_valid_round():
    assert check_analysis_alignment(_make_round()) == []


def test_alignment_catches_early_key_time_rewind():
    r = _make_round(
        moments=[
            Moment(
                category="offense",
                title="定格回跳测试",
                start=120.0,
                end=125.0,
                key_time=121.0,  # 仅 20%，慢放播完会倒退回跳
                actor="比沃尔",
                techniques=["连击"],
                narration="连击压制。",
                teaching_point="高频连击",
                confidence="high",
                enabled=True,
            )
        ]
    )
    issues = check_analysis_alignment(r)
    assert any("倒退回跳" in x for x in issues)


def test_alignment_catches_bell_spoiler_too_early():
    r = _make_round(
        commentary=[
            CommentaryLine(start=250.0, text="铃声一响他冲着角台笑了一下。"),
        ]
    )
    issues = check_analysis_alignment(r)
    assert any("提前剧透" in x for x in issues)


def test_alignment_catches_commentary_inside_moment():
    r = _make_round(
        commentary=[
            CommentaryLine(start=121.5, text="这条伴随解说误落进了精讲区间。"),
        ]
    )
    issues = check_analysis_alignment(r)
    assert any("落入精讲" in x for x in issues)


def test_detect_scene_cuts_catches_abrupt_camera_switch(tmp_path: Path):
    # 生成一段 3 秒测试视频：前 1.5s 纯黑、后 1.5s 纯白（模拟突兀切机位）
    vid = tmp_path / "cut.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1.5:r=24",
            "-f", "lavfi", "-i", "color=c=white:s=320x180:d=1.5:r=24",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid),
        ],
        check=True,
    )
    cuts = detect_scene_cuts(vid, 0.0, 3.0)
    assert len(cuts) == 1
    assert 1.2 <= cuts[0] <= 1.9


def test_alignment_validates_moment_beats():
    r_ok = _make_round()
    r_ok.moments[0].beats = [
        MomentBeat(mode="freeze", start=120.0, text="停一下看这里。"),
        MomentBeat(mode="slow", start=120.0, end=121.5, text="前半段动作慢放。"),
        MomentBeat(mode="slow", start=121.5, end=122.8, text="后半段动作慢放。"),
        MomentBeat(mode="freeze", start=122.4, text="定格总结。", show_teaching_point=True),
    ]
    # 末拍 freeze 在 122.4 < 122.8，允许定格在关键瞬间，只要校验逻辑放行或我们改为 122.8
    r_ok.moments[0].beats[-1].start = 122.8
    assert check_analysis_alignment(r_ok) == []

    r_bad = _make_round()
    r_bad.moments[0].beats = [
        MomentBeat(mode="slow", start=121.5, end=122.5, text="先播后半段。"),
        MomentBeat(mode="slow", start=120.2, end=121.0, text="倒退回前半段。"),
    ]
    issues = check_analysis_alignment(r_bad)
    assert any("早于前一拍" in x for x in issues)


def test_existing_rounds_07_to_12_analysis_pass_alignment_gate():
    base = Path("fights/2022-05-07_canelo-vs-bivol/rounds")
    checked = 0
    for r in range(7, 13):
        p = base / f"round_{r:02d}" / "analysis.json"
        if not p.exists():
            continue
        analysis = RoundAnalysis.model_validate_json(p.read_text(encoding="utf-8"))
        issues = check_analysis_alignment(analysis)
        assert issues == [], f"round_{r:02d} 对齐检查未通过: {issues}"
        checked += 1
    if checked == 0:
        pytest.skip("未找到 round_07~12 analysis.json")
