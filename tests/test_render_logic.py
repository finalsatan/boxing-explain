"""测试渲染调度防溢出与局部放大安全裁剪逻辑。"""

import re
from pathlib import Path

import pytest

from boxing_explain.render import H, W, _schedule_commentary, _zoom_crop_filter
from boxing_explain.schemas import CommentaryLine, ZoomSpec
from boxing_explain.tts import NarrationClip


def _fake_clip(name: str, dur: float) -> NarrationClip:
    return NarrationClip(audio_path=Path(f"{name}.mp3"), duration=dur, subtitles=[])


def test_schedule_commentary_prevents_overlap():
    pairs = [
        (CommentaryLine(start=101.0, text="a"), _fake_clip("live_01", 10.0)),
        (CommentaryLine(start=108.0, text="b"), _fake_clip("live_02", 8.0)),  # 距上一条结束太近
    ]
    sched = _schedule_commentary(pairs, seg_start=100.0, seg_end=130.0)
    assert len(sched) == 2
    t0, c0 = sched[0]
    t1, c1 = sched[1]
    assert t0 == pytest.approx(1.0)
    assert t1 >= t0 + c0.duration + 0.44
    assert t1 + c1.duration < 30.0


def test_schedule_commentary_raises_on_overflow():
    pairs = [
        (CommentaryLine(start=101.0, text="a"), _fake_clip("live_01", 15.0)),
        (CommentaryLine(start=115.0, text="b"), _fake_clip("live_02", 15.0)),
    ]
    # 总语音 30s > 段长 25s，必须抛错而不是静默截尾
    with pytest.raises(RuntimeError, match="伴随解说溢出"):
        _schedule_commentary(pairs, seg_start=100.0, seg_end=125.0)


def test_zoom_crop_filter_noop_and_valid_crop_params():
    assert _zoom_crop_filter(None) == ""
    assert _zoom_crop_filter(ZoomSpec(scale=1.0, cx=0.5, cy=0.5)) == ""

    f = _zoom_crop_filter(ZoomSpec(scale=1.5, cx=0.38, cy=0.47))
    assert "setsar=1" in f  # 防止 concat SAR 不一致崩溃
    m = re.search(r"crop=(\d+):(\d+):(\d+):(\d+)", f)
    assert m is not None
    cw, ch, x, y = map(int, m.groups())
    assert cw % 2 == 0 and ch % 2 == 0
    assert 0 <= x <= W - cw
    assert 0 <= y <= H - ch


def test_zoom_crop_filter_top_safe_vs_head_preservation():
    # cy >= 0.42 时应启用顶部安全区避开转播水印
    f_safe = _zoom_crop_filter(ZoomSpec(scale=1.22, cx=0.5, cy=0.43))
    y_safe = int(re.search(r"crop=\d+:\d+:\d+:(\d+)", f_safe).group(1))
    assert y_safe >= 70

    # cy < 0.42（需要保住站姿较高的选手头部）时允许顶格构图
    f_head = _zoom_crop_filter(ZoomSpec(scale=1.35, cx=0.36, cy=0.36))
    y_head = int(re.search(r"crop=\d+:\d+:\d+:(\d+)", f_head).group(1))
    assert y_head < 50
