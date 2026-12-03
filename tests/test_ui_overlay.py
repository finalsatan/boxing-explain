"""测试 P1 ui_overlay：L0.5 定格战术标注绘制、ZoomSpec 坐标映射与片头主题卡。"""

from pathlib import Path

from PIL import Image

from boxing_explain.schemas import FreezeAnnotation, ZoomSpec
from boxing_explain.ui_overlay import (
    H,
    W,
    _render_intro_overlay,
    apply_freeze_annotations,
    map_norm_point,
)


def test_map_norm_point_plain_and_zoomed():
    # 无放大：中心点映射到 (W/2, H/2)
    assert map_norm_point(0.5, 0.5, None) == (W // 2, H // 2)

    # 2x 放大聚焦中心 (0.5, 0.5)：裁剪框 [0.25, 0.75]
    z = ZoomSpec(scale=2.0, cx=0.5, cy=0.5)
    assert map_norm_point(0.5, 0.5, z) == (W // 2, H // 2)
    # 落在裁剪框外的点应返回 None
    assert map_norm_point(0.05, 0.05, z) is None


def test_apply_freeze_annotations_all_kinds(tmp_path: Path):
    src = tmp_path / "frz.png"
    Image.new("RGB", (W, H), (30, 40, 55)).save(src)

    annos = [
        FreezeAnnotation(kind="spotlight", color="gold", x=0.45, y=0.55, r=0.14, label="前脚占外侧"),
        FreezeAnnotation(kind="arrow", color="red", x=0.35, y=0.40, x2=0.55, y2=0.45, label="右直拳路线"),
        # 第 3 个应被克制规则忽略（单帧最多 2 个）
        FreezeAnnotation(kind="callout", color="cyan", x=0.70, y=0.30, label="忽略项"),
    ]
    out = tmp_path / "frz_annotated.png"
    apply_freeze_annotations(src, annos, zoom=ZoomSpec(scale=1.3, cx=0.45, cy=0.50), out_png=out)
    assert out.exists()
    with Image.open(out) as im:
        assert im.size == (W, H)
        # 聚光压暗后，远离焦点的左上角像素应明显变暗
        r, g, b = im.getpixel((10, 10))
        assert r < 30 and g < 40 and b < 55


def test_intro_overlay_with_round_theme(tmp_path: Path):
    out = _render_intro_overlay(
        tmp_path / "intro.png",
        round_num=3,
        match_title="Canelo vs Bivol",
        round_theme="刺拳控距与前脚争夺",
    )
    assert out.exists()
    with Image.open(out) as im:
        assert im.size == (W, H)
