"""测试渲染调度防溢出与局部放大安全裁剪逻辑。"""

import re
from pathlib import Path

import pytest

from PIL import Image, ImageDraw

from boxing_explain.render import (
    H,
    VH,
    VW,
    W,
    _render_outro_backdrop,
    _render_subtitle_png,
    _render_vertical_hud_png,
    _schedule_commentary,
    _vertical_compose_filter,
    _vfont,
    _wrap_vertical_lines,
    _zoom_crop_filter,
)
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
