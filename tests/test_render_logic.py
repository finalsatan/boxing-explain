"""测试渲染调度防溢出与局部放大安全裁剪逻辑。"""

import re
from pathlib import Path

import pytest

from PIL import Image, ImageDraw

from boxing_explain.render import (
    BEAT_END_PAD,
    BEAT_GAP,
    H,
    MIN_BEAT_SPEED,
    VH,
    VW,
    W,
    _plan_beat_timing,
    _render_outro_backdrop,
    _render_subtitle_png,
    _render_vertical_hud_png,
    _schedule_commentary,
    _vertical_compose_filter,
    _vfont,
    _wrap_vertical_lines,
    _zoom_crop_filter,
)
from boxing_explain.schemas import CommentaryLine, MomentBeat, ZoomSpec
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


def test_vertical_compose_filter_with_and_without_zoom():
    plain = ";".join(_vertical_compose_filter("vnorm", "v0"))
    assert f"scale={VW}:{VH}:force_original_aspect_ratio=increase,crop={VW}:{VH}" in plain
    assert "gblur=sigma=28" in plain
    assert "scale=1080:608:flags=lanczos,setsar=1" in plain
    assert "overlay=0:560" in plain

    zf = _zoom_crop_filter(ZoomSpec(scale=1.5, cx=0.5, cy=0.5))
    zoomed = ";".join(_vertical_compose_filter("sl2_in", "sl2_v", zoom_filter=zf))
    assert "crop=" in zoomed
    assert zoomed.count("setsar=1") >= 3  # bg, zoom+fg, overlay


def test_vertical_assets_and_subtitle_wrapping(tmp_path: Path):
    # 1) 长字幕自动换行
    img = Image.new("RGBA", (VW, VH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    lines = _wrap_vertical_lines(
        draw,
        "比沃尔连续刺拳试探，随后后手直拳精准命中",
        _vfont(54),
        max_w=VW - 120,
        max_chars_per_line=14,
        stroke_width=6,
    )
    assert len(lines) == 2
    assert all(len(ln) <= 14 for ln in lines)

    # 2) 竖屏字幕 PNG、HUD PNG、片尾卡均为 1080x1920
    sub_png = _render_subtitle_png(tmp_path / "sub.png", "这是一条竖屏测试字幕用于验证双行居中排版", layout="vertical")
    with Image.open(sub_png) as im:
        assert im.size == (VW, VH)

    hud_png = _render_vertical_hud_png(
        tmp_path / "hud.png",
        badge_text="关键定格",
        badge_bg=(218, 152, 24, 242),
        title_text="虚晃击腹",
        teaching_point="先虚招再沉重心击腹",
        vertical_title="比沃尔 VS 阿瓦雷兹",
        vertical_subtitle="第七回合解析",
    )
    with Image.open(hud_png) as im:
        assert im.size == (VW, VH)

    raw_bg = tmp_path / "raw_bg.png"
    Image.new("RGB", (1920, 1080), (40, 60, 80)).save(raw_bg)
    outro_jpg = _render_outro_backdrop(
        raw_bg,
        tmp_path / "outro.jpg",
        round_num=7,
        lessons=["控制中远距离刺拳节奏", "击腹后立刻侧步脱离围堵"],
        edge="比沃尔控制节奏占优",
        layout="vertical",
    )
    with Image.open(outro_jpg) as im:
        assert im.size == (VW, VH)


def test_plan_beat_timing_freeze_slow_and_clamp():
    # 1) freeze 拍：完全按音频+留白定格
    b_frz = MomentBeat(mode="freeze", start=1505.4, text="停一下，看这波反扑。")
    p_frz = _plan_beat_timing(b_frz, clip_dur=2.5, is_last=False)
    assert p_frz["speed"] == 0.0
    assert p_frz["total_dur"] == pytest.approx(2.5 + BEAT_GAP)
    assert p_frz["hold_dur"] == pytest.approx(2.5 + BEAT_GAP)

    # 2) slow 拍正常变速：1.2s 动作匹配 3.2s 音频+留白 -> speed ≈ 0.35x，无需尾部补静帧
    b_slow = MomentBeat(mode="slow", start=1505.4, end=1506.6, text="先低头躲开第一拳。")
    p_slow = _plan_beat_timing(b_slow, clip_dur=3.2, is_last=False)
    assert MIN_BEAT_SPEED < p_slow["speed"] < 1.0
    assert p_slow["hold_dur"] == pytest.approx(0.0)
    assert p_slow["total_dur"] == pytest.approx(3.2 + BEAT_GAP)

    # 3) slow 拍极短动作长音频：触及 MIN_BEAT_SPEED 下限，剩余时长用 hold_dur 停在终点帧
    b_short = MomentBeat(mode="slow", start=1506.2, end=1506.5, text="这是一句比较长的解说词用来触发下限。")
    p_short = _plan_beat_timing(b_short, clip_dur=5.0, is_last=True)
    assert p_short["speed"] == pytest.approx(MIN_BEAT_SPEED)
    assert p_short["hold_dur"] > 2.0
    assert p_short["total_dur"] == pytest.approx(5.0 + BEAT_END_PAD)

    # 4) normal 回看拍：恒为 1.0x 原速
    b_norm = MomentBeat(mode="normal", start=1505.4, end=1507.6, text="再原速看一遍。")
    p_norm = _plan_beat_timing(b_norm, clip_dur=1.5, is_last=True)
    assert p_norm["speed"] == 1.0
    assert p_norm["total_dur"] >= 2.2


def test_render_moment_beats_hud_title_uses_moment_count(tmp_path: Path, monkeypatch):
    from boxing_explain import render as render_mod
    from boxing_explain.schemas import Moment

    captured_titles: list[str] = []
    monkeypatch.setattr(render_mod, "_prepare_intra_window", lambda _v, _s, _d, out: out)
    monkeypatch.setattr(render_mod, "_extract_frame", lambda _s, _t, out, zoom=None: out)
    monkeypatch.setattr(render_mod, "run", lambda _cmd: None)
    monkeypatch.setattr(render_mod, "duration", lambda _p: 1.5)
    monkeypatch.setattr(
        render_mod,
        "_render_hud_png",
        lambda path, **kwargs: captured_titles.append(kwargs["title_text"]) or path,
    )

    moment = Moment(
        category="counter",
        title="拉反击",
        start=10.0,
        end=12.0,
        key_time=11.0,
        actor="红方",
        techniques=["右直拳"],
        narration="精讲",
        teaching_point="看重心",
        confidence="high",
        replay_normal_after=False,
        beats=[
            MomentBeat(mode="slow", start=10.0, end=11.0, text="慢放看启动。"),
            MomentBeat(mode="freeze", start=11.0, text="停住看站位。", show_teaching_point=True),
        ],
    )
    clips = [_fake_clip("b01", 1.5), _fake_clip("b02", 1.5)]
    render_mod._render_moment_beats(
        tmp_path / "src.mp4",
        0.0,
        30.0,
        0.0,
        moment,
        idx=2,
        total=4,
        beat_clips=clips,
        out_mp4=tmp_path / "out.mp4",
        tmp_dir=tmp_path,
        layout="landscape",
    )
    assert captured_titles
    assert all(t == "精讲 2/4 · 拉反击" for t in captured_titles), captured_titles


def test_schedule_commentary_has_no_dead_zone():
    pairs = [
        (CommentaryLine(start=123.05, text="边界前"), _fake_clip("live_01", 1.5)),
        (CommentaryLine(start=129.2, text="段尾前"), _fake_clip("live_02", 0.4)),
    ]
    # 相邻段 [100, 123.6] (has_following_moment=True) 与收尾段 [123.6, 130.0] (has_following_moment=False)
    sched1 = _schedule_commentary(pairs, seg_start=100.0, seg_end=123.6, has_following_moment=True)
    sched2 = _schedule_commentary(pairs, seg_start=123.6, seg_end=130.0, has_following_moment=False)
    assert [c.audio_path.name for _, c in sched1] == ["live_01.mp3"]
    assert [c.audio_path.name for _, c in sched2] == ["live_02.mp3"]


def test_vertical_pillarbox_crop_and_subtitle_clearance(tmp_path: Path):
    import json
    import numpy as np
    from boxing_explain.pipeline import FightPaths
    from boxing_explain.render import _vertical_box_height

    pb = (1440, 1080, 240, 0)
    box_h = _vertical_box_height(pb)
    assert box_h == 810
    filt = ";".join(_vertical_compose_filter("vnorm", "v0", pillarbox_crop=pb, box_h=box_h))
    assert filt.count("crop=1440:1080:240:0,") == 2
    assert "scale=1080:810:flags=lanczos,setsar=1" in filt

    box_bottom = 560 + box_h
    sub_png = _render_subtitle_png(
        tmp_path / "sub_4x3.png",
        "高机位看得很清楚，泰森连续勾拳打进防线。",
        layout="vertical",
        box_bottom=box_bottom,
    )
    arr = np.array(Image.open(sub_png))
    ys = np.where(arr[:, :, 3] > 0)[0]
    assert len(ys) > 0
    assert int(ys[0]) >= box_bottom + 40

    paths = FightPaths(slug="test-bout", root=tmp_path)
    paths.fight_dir.mkdir(parents=True)
    paths.fight_meta.write_text(json.dumps({"title": "测试赛", "vertical_subtitle": "比赛解析"}), encoding="utf-8")
    assert paths.vertical_subtitle(1) == "比赛解析"
