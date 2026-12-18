"""Pillow 透明图层与 L0.5 定格战术标注绘制模块。

统一负责横屏（1920×1080）与竖屏（1080×1920）的全部 HUD 角标、片头标题卡、
中文字幕 PNG、片尾总结卡片，以及定格帧上的 L0.5 战术画板标注（圆环/箭头/聚光/标签）。
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .media import cjk_font
from .schemas import FreezeAnnotation, StatCardSpec, ZoomSpec

W, H = 1920, 1080
VW, VH = 1080, 1920
V_BOX_W, V_BOX_H = 1080, 608
V_BOX_Y = 560

_ANNO_COLORS: dict[str, tuple[int, int, int, int]] = {
    "red": (235, 58, 68, 245),
    "gold": (248, 196, 48, 245),
    "cyan": (48, 212, 232, 245),
    "white": (248, 250, 255, 245),
}


def _s(v: float) -> int:
    """按 1280×720 逻辑基准等比缩放到当前输出分辨率。"""
    return round(v * W / 1280)


@lru_cache(maxsize=64)
def _load_font(font_path: str, px_size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path, size=px_size)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return _load_font(cjk_font(), _s(size))


def _vfont(size: int) -> ImageFont.FreeTypeFont:
    return _load_font(cjk_font(), size)


def compute_zoom_crop_box(zoom: ZoomSpec | None) -> tuple[int, int, int, int]:
    """计算 ZoomSpec 对应的 1920×1080 裁剪矩形 (x, y, cw, ch)。"""
    if zoom is None or zoom.scale <= 1.01:
        return (0, 0, W, H)
    cw = max(64, int(W / zoom.scale) // 2 * 2)
    ch = max(64, int(H / zoom.scale) // 2 * 2)
    x = max(0, min(W - cw, int(round(zoom.cx * W - cw / 2))))
    y = max(0, min(H - ch, int(round(zoom.cy * H - ch / 2))))
    top_safe = _s(52)
    if zoom.cy >= 0.42 and y < top_safe and top_safe + ch <= H:
        y = top_safe
    return (x, y, cw, ch)


def map_norm_point(nx: float, ny: float, zoom: ZoomSpec | None = None) -> tuple[int, int] | None:
    """将原始 16:9 归一化坐标 [0, 1] 映射到（可能放大裁剪后的）W×H 像素坐标；越界返回 None。"""
    ox = nx * W
    oy = ny * H
    zx, zy, zw, zh = compute_zoom_crop_box(zoom)
    if not (zx <= ox <= zx + zw and zy <= oy <= zy + zh):
        return None
    px = int(round((ox - zx) * W / zw))
    py = int(round((oy - zy) * H / zh))
    return (max(0, min(W - 1, px)), max(0, min(H - 1, py)))


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    bg: tuple[int, int, int, int],
    fg: tuple[int, int, int, int] = (255, 255, 255, 255),
    pad_x: int = 18,
    pad_y: int = 10,
    radius: int = 10,
    outline: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    x, y = xy
    px, py, rad = _s(pad_x), _s(pad_y), _s(radius)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    rect = (x, y, x + tw + px * 2, y + th + py * 2)
    draw.rounded_rectangle(rect, radius=rad, fill=bg, outline=outline, width=_s(2) if outline else 0)
    draw.text((x + px - bb[0], y + py - bb[1]), text, font=font, fill=fg)
    return rect


def _draw_annotation_label(
    draw: ImageDraw.ImageDraw,
    anchor: tuple[int, int],
    text: str,
    color: tuple[int, int, int, int],
) -> None:
    """在标注点附近绘制高对比度极简标签胶囊，自动避开画面上下安全区。"""
    f = _font(22)
    bb = draw.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = _s(12), _s(6)
    bw, bh = tw + px * 2, th + py * 2
    ax, ay = anchor
    lx = max(_s(24), min(W - bw - _s(24), ax - bw // 2))
    ly = ay - bh - _s(16)
    if ly < _s(90):
        ly = min(H - bh - _s(210), ay + _s(18))
    draw.rounded_rectangle(
        (lx, ly, lx + bw, ly + bh),
        radius=_s(8),
        fill=(12, 16, 24, 228),
        outline=color,
        width=_s(2),
    )
    draw.text((lx + px - bb[0], ly + py - bb[1]), text, font=f, fill=(255, 255, 255, 255))


def apply_freeze_annotations(
    frame_png: Path,
    annotations: list[FreezeAnnotation],
    zoom: ZoomSpec | None = None,
    out_png: Path | None = None,
) -> Path:
    """L0.5 定格战术画板：在已裁剪/缩放至 W×H 的定格帧上绘制聚光、圆环、箭头与标签。

    为保持画面克制，单帧最多绘制前 2 个有效标注。
    """
    dst = out_png or frame_png
    if not annotations:
        if dst != frame_png:
            Image.open(frame_png).save(dst)
        return dst

    base = Image.open(frame_png).convert("RGBA")
    if base.size != (W, H):
        base = base.resize((W, H), Image.Resampling.LANCZOS)

    active = annotations[:2]
    zoom_scale = zoom.scale if (zoom is not None and zoom.scale > 1.01) else 1.0

    # 1) 先处理 spotlight（聚光压暗周围），确保圆环/箭头绘制在最上层
    spotlights = [a for a in active if a.kind == "spotlight"]
    if spotlights:
        dim = Image.new("RGBA", (W, H), (6, 10, 18, 130))
        mask = Image.new("L", (W, H), 255)
        mdraw = ImageDraw.Draw(mask)
        for sp in spotlights:
            pt = map_norm_point(sp.x, sp.y, zoom)
            if pt is None:
                continue
            rad = int(round((sp.r or 0.14) * H * zoom_scale))
            rad = max(_s(32), min(H // 2, rad))
            mdraw.ellipse((pt[0] - rad, pt[1] - rad, pt[0] + rad, pt[1] + rad), fill=0)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=_s(16)))
        dim.putalpha(Image.eval(mask, lambda v: int(v * 130 / 255)))
        base = Image.alpha_composite(base, dim)

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for anno in active:
        color = _ANNO_COLORS.get(anno.color, _ANNO_COLORS["gold"])
        pt = map_norm_point(anno.x, anno.y, zoom)
        if pt is None:
            continue

        if anno.kind in ("circle", "spotlight"):
            rad = int(round((anno.r or 0.10) * H * zoom_scale))
            rad = max(_s(26), min(H // 2, rad))
            # 外层暗阴影 + 内层高亮圆环
            draw.ellipse(
                (pt[0] - rad - _s(2), pt[1] - rad - _s(2), pt[0] + rad + _s(2), pt[1] + rad + _s(2)),
                outline=(0, 0, 0, 175),
                width=_s(7),
            )
            draw.ellipse(
                (pt[0] - rad, pt[1] - rad, pt[0] + rad, pt[1] + rad),
                outline=color,
                width=_s(4),
            )
            if anno.label:
                _draw_annotation_label(draw, (pt[0], pt[1] - rad), anno.label, color)

        elif anno.kind == "arrow":
            if anno.x2 is None or anno.y2 is None:
                continue
            pt2 = map_norm_point(anno.x2, anno.y2, zoom)
            if pt2 is None:
                continue
            dx, dy = pt2[0] - pt[0], pt2[1] - pt[1]
            dist = math.hypot(dx, dy)
            if dist < _s(12):
                continue
            ux, uy = dx / dist, dy / dist
            head_len = _s(24)
            head_w = _s(12)
            shaft_end = (int(pt2[0] - ux * head_len * 0.7), int(pt2[1] - uy * head_len * 0.7))
            # 暗阴影
            draw.line([pt, shaft_end], fill=(0, 0, 0, 170), width=_s(9))
            draw.line([pt, shaft_end], fill=color, width=_s(5))
            # 箭头三角形
            px, py = -uy, ux
            p_left = (int(pt2[0] - ux * head_len + px * head_w), int(pt2[1] - uy * head_len + py * head_w))
            p_right = (int(pt2[0] - ux * head_len - px * head_w), int(pt2[1] - uy * head_len - py * head_w))
            draw.polygon([pt2, p_left, p_right], fill=color, outline=(0, 0, 0, 180))
            if anno.label:
                mid = ((pt[0] + pt2[0]) // 2, (pt[1] + pt2[1]) // 2)
                _draw_annotation_label(draw, mid, anno.label, color)

        elif anno.kind == "callout":
            draw.ellipse(
                (pt[0] - _s(7), pt[1] - _s(7), pt[0] + _s(7), pt[1] + _s(7)),
                fill=color,
                outline=(0, 0, 0, 200),
                width=_s(2),
            )
            if anno.label:
                _draw_annotation_label(draw, pt, anno.label, color)

    composed = Image.alpha_composite(base, overlay)
    composed.convert("RGB").save(dst)
    return dst


def _render_hud_png(
    out: Path,
    badge_text: str,
    badge_bg: tuple[int, int, int, int],
    title_text: str = "",
    sub_text: str = "",
    teaching_point: str = "",
) -> Path:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    f_badge = _font(24)
    f_title = _font(24)
    f_sub = _font(19)

    r1 = _draw_pill(draw, (_s(28), _s(22)), badge_text, f_badge, bg=badge_bg)
    if title_text:
        _draw_pill(
            draw,
            (r1[2] + _s(10), _s(22)),
            title_text,
            f_title,
            bg=(14, 18, 26, 238),
            outline=(255, 255, 255, 55),
        )
    if sub_text:
        _draw_pill(
            draw,
            (_s(28), r1[3] + _s(8)),
            sub_text,
            f_sub,
            bg=(14, 18, 26, 228),
            fg=(230, 236, 244, 255),
            pad_x=14,
            pad_y=7,
            radius=8,
        )

    if teaching_point:
        f_tag = _font(22)
        f_pt = _font(30)
        tag = "教学要点"
        bb_tag = draw.textbbox((0, 0), tag, font=f_tag)
        bb_pt = draw.textbbox((0, 0), teaching_point, font=f_pt)
        tag_w = (bb_tag[2] - bb_tag[0]) + _s(28)
        pt_w = bb_pt[2] - bb_pt[0]
        box_w = min(W - _s(80), tag_w + pt_w + _s(56))
        box_h = _s(68)
        bx = (W - box_w) // 2
        by = H - _s(188)
        draw.rounded_rectangle(
            (bx, by, bx + box_w, by + box_h),
            radius=_s(14),
            fill=(16, 20, 28, 235),
            outline=(245, 180, 45, 235),
            width=_s(3),
        )
        draw.rounded_rectangle(
            (bx + _s(10), by + _s(11), bx + _s(10) + tag_w, by + box_h - _s(11)),
            radius=_s(9),
            fill=(245, 180, 45, 255),
        )
        draw.text(
            (bx + _s(24) - bb_tag[0], by + (box_h - (bb_tag[3] - bb_tag[1])) // 2 - bb_tag[1]),
            tag,
            font=f_tag,
            fill=(18, 20, 24, 255),
        )
        draw.text(
            (bx + _s(28) + tag_w - bb_pt[0], by + (box_h - (bb_pt[3] - bb_pt[1])) // 2 - bb_pt[1]),
            teaching_point,
            font=f_pt,
            fill=(255, 255, 255, 255),
        )

    img.save(out)
    return out


def _render_intro_overlay(
    out: Path,
    round_num: int,
    match_title: str,
    include_badge: bool = True,
    round_theme: str = "",
) -> Path:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if include_badge:
        _draw_pill(draw, (_s(28), _s(22)), f"第 {round_num} 回合 · 教学解读", _font(26), bg=(200, 38, 56, 240))

    f_big = _font(44)
    f_small = _font(24)
    heading = f"第 {round_num} 回合 战术与技术拆解"
    sub_line = f"{match_title} · {round_theme}" if (match_title and round_theme) else (round_theme or match_title)
    bb1 = draw.textbbox((0, 0), heading, font=f_big)
    bb2 = draw.textbbox((0, 0), sub_line, font=f_small) if sub_line else (0, 0, 0, 0)
    card_w = min(W - _s(120), max(bb1[2] - bb1[0], bb2[2] - bb2[0]) + _s(96))
    card_h = _s(136) if sub_line else _s(90)
    cx = (W - card_w) // 2
    cy = _s(104)
    draw.rounded_rectangle(
        (cx, cy, cx + card_w, cy + card_h),
        radius=_s(18),
        fill=(12, 16, 24, 220),
        outline=(255, 255, 255, 65),
        width=_s(2),
    )
    draw.text(
        (cx + (card_w - (bb1[2] - bb1[0])) // 2 - bb1[0], cy + _s(22) - bb1[1]),
        heading,
        font=f_big,
        fill=(255, 255, 255, 255),
    )
    if sub_line:
        draw.text(
            (cx + (card_w - (bb2[2] - bb2[0])) // 2 - bb2[0], cy + _s(84) - bb2[1]),
            sub_line,
            font=f_small,
            fill=(245, 195, 70, 255),
        )

    img.save(out)
    return out


def _fit_vfont(
    draw: ImageDraw.ImageDraw,
    text: str,
    start_size: int,
    max_w: int,
    min_size: int = 24,
    stroke_width: int = 0,
) -> ImageFont.FreeTypeFont:
    size = start_size
    while size > min_size:
        f = _vfont(size)
        bb = draw.textbbox((0, 0), text, font=f, stroke_width=stroke_width)
        if bb[2] - bb[0] <= max_w:
            return f
        size -= 2
    return _vfont(min_size)


def _wrap_vertical_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_w: int,
    max_chars_per_line: int = 14,
    stroke_width: int = 0,
) -> list[str]:
    """将竖屏字幕/要点按宽度与字数上限稳妥拆分为 1~2 行，避免超宽或单字孤行。"""
    text = text.strip()
    if not text:
        return []
    bb = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    if len(text) <= max_chars_per_line and (bb[2] - bb[0]) <= max_w:
        return [text]

    mid = len(text) // 2
    puncts = set("，。、！？；：,.!?;: ")
    best_split = None
    best_dist = 10**9
    for idx, ch in enumerate(text):
        if ch in puncts and 2 <= idx <= len(text) - 2:
            d = abs(idx + 1 - mid)
            if d < best_dist:
                best_dist = d
                best_split = idx + 1
    if best_split is not None and best_dist <= max(4, len(text) // 4):
        l1 = text[:best_split].strip()
        l2 = text[best_split:].strip()
        if l1 and l2:
            return [l1, l2]

    split_at = min(max_chars_per_line, max(1, (len(text) + 1) // 2))
    l1 = text[:split_at].strip()
    l2 = text[split_at:].strip()
    return [l for l in (l1, l2) if l]


def _draw_vpill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    bg: tuple[int, int, int, int],
    fg: tuple[int, int, int, int] = (255, 255, 255, 255),
    pad_x: int = 20,
    pad_y: int = 10,
    radius: int = 12,
    outline: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    x, y = xy
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    rect = (x, y, x + tw + pad_x * 2, y + th + pad_y * 2)
    draw.rounded_rectangle(rect, radius=radius, fill=bg, outline=outline, width=2 if outline else 0)
    draw.text((x + pad_x - bb[0], y + pad_y - bb[1]), text, font=font, fill=fg)
    return rect


def _render_vertical_hud_png(
    out: Path,
    badge_text: str,
    badge_bg: tuple[int, int, int, int],
    title_text: str = "",
    teaching_point: str = "",
    vertical_title: str = "",
    vertical_subtitle: str = "",
    box_bottom: int = V_BOX_Y + V_BOX_H,
) -> Path:
    img = Image.new("RGBA", (VW, VH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    title_lines: list[tuple[str, ImageFont.FreeTypeFont]] = []
    if vertical_title:
        f1 = _fit_vfont(draw, vertical_title, 74, VW - 88, min_size=42, stroke_width=8)
        title_lines.append((vertical_title, f1))
    if vertical_subtitle:
        f2 = _fit_vfont(draw, vertical_subtitle, 62, VW - 88, min_size=36, stroke_width=7)
        title_lines.append((vertical_subtitle, f2))

    if title_lines:
        boxes = [draw.textbbox((0, 0), t, font=f, stroke_width=8) for t, f in title_lines]
        line_heights = [b[3] - b[1] for b in boxes]
        gap = 20 if len(title_lines) == 2 else 0
        total_h = sum(line_heights) + gap
        cur_y = 240 + max(0, (230 - total_h) // 2)
        for (txt, fnt), bb, lh in zip(title_lines, boxes, line_heights):
            tw = bb[2] - bb[0]
            tx = (VW - tw) // 2 - bb[0]
            ty = cur_y - bb[1]
            sw = 8 if txt == vertical_title else 7
            draw.text((tx + 3, ty + 4), txt, font=fnt, fill=(0, 0, 0, 175), stroke_width=sw, stroke_fill=(0, 0, 0, 175))
            draw.text((tx, ty), txt, font=fnt, fill=(255, 224, 56, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
            cur_y += lh + gap

    f_pill = _vfont(28)
    bb_b = draw.textbbox((0, 0), badge_text, font=f_pill)
    b_w = (bb_b[2] - bb_b[0]) + 40
    b_h = (bb_b[3] - bb_b[1]) + 20
    pill_y = 485 + max(0, (60 - b_h) // 2)

    if title_text:
        max_total_w = VW - 64
        gap_p = 12
        disp_title = title_text
        while len(disp_title) > 4:
            bb_t = draw.textbbox((0, 0), disp_title, font=f_pill)
            t_w = (bb_t[2] - bb_t[0]) + 40
            if b_w + gap_p + t_w <= max_total_w:
                break
            disp_title = disp_title[:-2] + "…"
        bb_t = draw.textbbox((0, 0), disp_title, font=f_pill)
        t_w = (bb_t[2] - bb_t[0]) + 40
        start_x = max(32, (VW - (b_w + gap_p + t_w)) // 2)
        r1 = _draw_vpill(draw, (start_x, pill_y), badge_text, f_pill, bg=badge_bg)
        _draw_vpill(
            draw,
            (r1[2] + gap_p, pill_y),
            disp_title,
            f_pill,
            bg=(14, 18, 26, 238),
            outline=(255, 255, 255, 65),
        )
    else:
        start_x = max(32, (VW - b_w) // 2)
        _draw_vpill(draw, (start_x, pill_y), badge_text, f_pill, bg=badge_bg)

    if teaching_point:
        f_tag = _vfont(26)
        tag = "教学要点"
        bb_tag = draw.textbbox((0, 0), tag, font=f_tag)
        tag_w = (bb_tag[2] - bb_tag[0]) + 28
        max_pt_w = VW - 64 - tag_w - 60
        f_pt = _fit_vfont(draw, teaching_point, 32, max_pt_w, min_size=22)
        bb_pt = draw.textbbox((0, 0), teaching_point, font=f_pt)
        pt_w = bb_pt[2] - bb_pt[0]
        box_w = min(VW - 64, tag_w + pt_w + 60)
        box_h = 66
        bx = (VW - box_w) // 2
        by = (box_bottom + 17) + (70 - box_h) // 2
        draw.rounded_rectangle(
            (bx, by, bx + box_w, by + box_h),
            radius=14,
            fill=(16, 20, 28, 238),
            outline=(245, 180, 45, 238),
            width=3,
        )
        draw.rounded_rectangle(
            (bx + 10, by + 10, bx + 10 + tag_w, by + box_h - 10),
            radius=9,
            fill=(245, 180, 45, 255),
        )
        draw.text(
            (bx + 24 - bb_tag[0], by + (box_h - (bb_tag[3] - bb_tag[1])) // 2 - bb_tag[1]),
            tag,
            font=f_tag,
            fill=(18, 20, 24, 255),
        )
        draw.text(
            (bx + 28 + tag_w - bb_pt[0], by + (box_h - (bb_pt[3] - bb_pt[1])) // 2 - bb_pt[1]),
            teaching_point,
            font=f_pt,
            fill=(255, 255, 255, 255),
        )

    img.save(out)
    return out


def _render_subtitle_png(
    out: Path,
    text: str,
    layout: str = "landscape",
    *,
    clean: bool = False,
    box_bottom: int = V_BOX_Y + V_BOX_H,
) -> Path:
    if layout == "vertical":
        img = Image.new("RGBA", (VW, VH), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        font = _vfont(54)
        lines = _wrap_vertical_lines(draw, text, font, max_w=VW - 120, max_chars_per_line=14, stroke_width=6)
        if not lines:
            img.save(out)
            return out
        max_line_w = max(draw.textbbox((0, 0), ln, font=font, stroke_width=6)[2] for ln in lines)
        if max_line_w > VW - 100:
            font = _vfont(44)
        boxes = [draw.textbbox((0, 0), ln, font=font, stroke_width=6) for ln in lines]
        line_hs = [b[3] - b[1] for b in boxes]
        gap = 18 if len(lines) > 1 else 0
        total_h = sum(line_hs) + gap
        sub_base_y = max(1300, box_bottom + 56)
        cur_y = sub_base_y + max(0, (220 - total_h) // 2)
        for ln, bb, lh in zip(lines, boxes, line_hs):
            tw = bb[2] - bb[0]
            tx = (VW - tw) // 2 - bb[0]
            ty = cur_y - bb[1]
            draw.text((tx + 2, ty + 3), ln, font=font, fill=(0, 0, 0, 175), stroke_width=6, stroke_fill=(0, 0, 0, 175))
            draw.text((tx, ty), ln, font=font, fill=(255, 255, 255, 255), stroke_width=6, stroke_fill=(0, 0, 0, 255))
            cur_y += lh + gap
        img.save(out)
        return out

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if clean:
        # 实战拉片极简字幕：无底框、紧凑字号、清晰黑描边，绝不遮挡拳手脚步
        font = _font(25)
        sw = max(2, _s(3))
        bb = draw.textbbox((0, 0), text, font=font, stroke_width=sw)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = (W - tw) // 2 - bb[0]
        ty = H - th - _s(62) - bb[1]
        draw.text((tx + 2, ty + 2), text, font=font, fill=(0, 0, 0, 185), stroke_width=sw, stroke_fill=(0, 0, 0, 185))
        draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
        img.save(out)
        return out

    font = _font(32)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = _s(26), _s(12)
    bx = (W - (tw + pad_x * 2)) // 2
    by = H - th - pad_y * 2 - _s(34)
    draw.rounded_rectangle(
        (bx, by, bx + tw + pad_x * 2, by + th + pad_y * 2),
        radius=_s(12),
        fill=(8, 10, 14, 220),
    )
    tx = bx + pad_x - bb[0]
    ty = by + pad_y - bb[1]
    draw.text((tx + _s(2), ty + _s(2)), text, font=font, fill=(0, 0, 0, 220))
    draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
    img.save(out)
    return out


def _render_outro_backdrop(
    bg_frame: Path,
    out: Path,
    round_num: int,
    lessons: list[str],
    edge: str,
    layout: str = "landscape",
) -> Path:
    if layout == "vertical":
        src = Image.open(bg_frame).convert("RGB")
        sw, sh = src.size
        scale = max(VW / sw, VH / sh)
        nw, nh = int(round(sw * scale)), int(round(sh * scale))
        resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
        left = max(0, (nw - VW) // 2)
        top = max(0, (nh - VH) // 2)
        base = resized.crop((left, top, left + VW, top + VH))
        base = base.filter(ImageFilter.GaussianBlur(radius=22)).convert("RGBA")
        dark = Image.new("RGBA", (VW, VH), (10, 14, 22, 205))
        img = Image.alpha_composite(base, dark)
        draw = ImageDraw.Draw(img)

        f_badge = _vfont(32)
        badge_txt = f"第 {round_num} 回合 · 总结与训练清单"
        bb_b = draw.textbbox((0, 0), badge_txt, font=f_badge)
        bw = (bb_b[2] - bb_b[0]) + 44
        _draw_vpill(
            draw,
            ((VW - bw) // 2, 180),
            badge_txt,
            f_badge,
            bg=(245, 180, 45, 245),
            fg=(18, 20, 24, 255),
            pad_x=22,
            pad_y=12,
        )

        f_title = _vfont(52)
        heading = "本回合带回训练馆练的要点"
        bb_t = draw.textbbox((0, 0), heading, font=f_title)
        draw.text(((VW - (bb_t[2] - bb_t[0])) // 2 - bb_t[0], 276 - bb_t[1]), heading, font=f_title, fill=(255, 255, 255, 255))

        f_num = _vfont(34)
        f_item = _vfont(36)
        y = 395
        card_x1, card_x2 = 64, VW - 64
        for idx, lesson in enumerate(lessons[:4], 1):
            lines = _wrap_vertical_lines(draw, lesson, f_item, max_w=(card_x2 - card_x1) - 130, max_chars_per_line=18)
            card_h = 112 if len(lines) <= 1 else 148
            draw.rounded_rectangle(
                (card_x1, y, card_x2, y + card_h),
                radius=18,
                fill=(24, 30, 42, 228),
                outline=(255, 255, 255, 55),
                width=2,
            )
            num_box_y = y + (card_h - 58) // 2
            draw.rounded_rectangle((card_x1 + 22, num_box_y, card_x1 + 80, num_box_y + 58), radius=12, fill=(210, 46, 62, 245))
            bbn = draw.textbbox((0, 0), str(idx), font=f_num)
            draw.text(
                (card_x1 + 22 + (58 - (bbn[2] - bbn[0])) // 2 - bbn[0], num_box_y + (58 - (bbn[3] - bbn[1])) // 2 - bbn[1]),
                str(idx),
                font=f_num,
                fill=(255, 255, 255, 255),
            )
            line_boxes = [draw.textbbox((0, 0), ln, font=f_item) for ln in lines]
            tot_lh = sum(b[3] - b[1] for b in line_boxes) + (12 if len(lines) > 1 else 0)
            ly = y + (card_h - tot_lh) // 2
            for ln, bbi in zip(lines, line_boxes):
                draw.text((card_x1 + 104 - bbi[0], ly - bbi[1]), ln, font=f_item, fill=(250, 252, 255, 255))
                ly += (bbi[3] - bbi[1]) + 12
            y += card_h + 24

        if edge:
            f_edge = _vfont(28)
            short_edge = edge if len(edge) <= 44 else edge[:43] + "…"
            edge_lines = _wrap_vertical_lines(draw, f"回合态势：{short_edge}", f_edge, max_w=VW - 128, max_chars_per_line=26)
            ey = max(y + 18, 1100)
            for ln in edge_lines[:2]:
                bbe = draw.textbbox((0, 0), ln, font=f_edge)
                draw.text(((VW - (bbe[2] - bbe[0])) // 2 - bbe[0], ey - bbe[1]), ln, font=f_edge, fill=(195, 208, 225, 245))
                ey += (bbe[3] - bbe[1]) + 10

        f_cta = _vfont(32)
        cta_txt = "点赞收藏 · 评论区聊聊你的看法"
        bb_c = draw.textbbox((0, 0), cta_txt, font=f_cta)
        cw = (bb_c[2] - bb_c[0]) + 56
        _draw_vpill(
            draw,
            ((VW - cw) // 2, 1580),
            cta_txt,
            f_cta,
            bg=(255, 224, 56, 240),
            fg=(18, 20, 24, 255),
            pad_x=28,
            pad_y=14,
            radius=16,
        )

        img.convert("RGB").save(out, quality=92)
        return out

    base = Image.open(bg_frame).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    base = base.filter(ImageFilter.GaussianBlur(radius=_s(14))).convert("RGBA")
    dark = Image.new("RGBA", (W, H), (10, 14, 22, 195))
    img = Image.alpha_composite(base, dark)
    draw = ImageDraw.Draw(img)

    _draw_pill(draw, (_s(48), _s(36)), f"第 {round_num} 回合 · 总结与训练清单", _font(26), bg=(245, 180, 45, 245), fg=(18, 20, 24, 255))

    f_title = _font(36)
    draw.text((_s(52), _s(106)), "本回合带回训练馆练的要点", font=f_title, fill=(255, 255, 255, 255))

    f_num = _font(26)
    f_item = _font(30)
    y = _s(178)
    for idx, lesson in enumerate(lessons[:4], 1):
        draw.rounded_rectangle(
            (_s(52), y, W - _s(52), y + _s(72)),
            radius=_s(14),
            fill=(24, 30, 42, 220),
            outline=(255, 255, 255, 45),
            width=_s(2),
        )
        draw.rounded_rectangle((_s(68), y + _s(14), _s(114), y + _s(58)), radius=_s(10), fill=(210, 46, 62, 245))
        bbn = draw.textbbox((0, 0), str(idx), font=f_num)
        draw.text(
            (_s(68) + (_s(46) - (bbn[2] - bbn[0])) // 2 - bbn[0], y + _s(14) + (_s(44) - (bbn[3] - bbn[1])) // 2 - bbn[1]),
            str(idx),
            font=f_num,
            fill=(255, 255, 255, 255),
        )
        bbi = draw.textbbox((0, 0), lesson, font=f_item)
        draw.text((_s(134) - bbi[0], y + (_s(72) - (bbi[3] - bbi[1])) // 2 - bbi[1]), lesson, font=f_item, fill=(250, 252, 255, 255))
        y += _s(88)

    if edge:
        f_edge = _font(20)
        short_edge = edge if len(edge) <= 52 else edge[:51] + "…"
        draw.text((_s(54), y + _s(10)), f"回合态势：{short_edge}", font=f_edge, fill=(190, 202, 218, 240))

    img.convert("RGB").save(out, quality=92)
    return out


def render_stat_card_png(
    out_path: Path,
    card: StatCardSpec,
    *,
    layout: str = "landscape",
) -> Path:
    """绘制半透明高对比统计卡片 RGBA PNG（横屏置于右上安全区，竖屏置于字幕正下方安全区）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if layout == "vertical":
        img = Image.new("RGBA", (VW, VH), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        f_title = _vfont(28)
        f_lbl = _vfont(24)
        f_val = _vfont(40)
        f_sub = _vfont(22)

        card_w = VW - 160
        has_sub = bool(card.subtitle and card.subtitle.strip())
        card_h = 186 if has_sub else 154
        cx = (VW - card_w) // 2
        cy = 1530

        draw.rounded_rectangle(
            (cx, cy, cx + card_w, cy + card_h),
            radius=18,
            fill=(12, 16, 24, 228),
            outline=(245, 180, 45, 225),
            width=3,
        )
        bb_t = draw.textbbox((0, 0), card.title, font=f_title)
        draw.text(
            (cx + (card_w - (bb_t[2] - bb_t[0])) // 2 - bb_t[0], cy + 14 - bb_t[1]),
            card.title,
            font=f_title,
            fill=(248, 196, 48, 255),
        )
        div_y = cy + 54
        draw.line([(cx + 24, div_y), (cx + card_w - 24, div_y)], fill=(255, 255, 255, 48), width=2)

        mid_x = cx + card_w // 2
        col_bot = cy + card_h - (42 if has_sub else 16)
        draw.line([(mid_x, div_y + 10), (mid_x, col_bot)], fill=(255, 255, 255, 42), width=2)

        col_w = card_w // 2
        for col_idx, (lbl, val, val_color) in enumerate((
            (card.left_label, card.left_value, (255, 255, 255, 255)),
            (card.right_label, card.right_value, (248, 196, 48, 255)),
        )):
            col_cx = cx + col_idx * col_w + col_w // 2
            bb_l = draw.textbbox((0, 0), lbl, font=f_lbl)
            draw.text(
                (col_cx - (bb_l[2] - bb_l[0]) // 2 - bb_l[0], div_y + 12 - bb_l[1]),
                lbl,
                font=f_lbl,
                fill=(195, 208, 225, 255),
            )
            bb_v = draw.textbbox((0, 0), val, font=f_val)
            draw.text(
                (col_cx - (bb_v[2] - bb_v[0]) // 2 - bb_v[0], div_y + 44 - bb_v[1]),
                val,
                font=f_val,
                fill=val_color,
            )

        if has_sub:
            bb_s = draw.textbbox((0, 0), card.subtitle, font=f_sub)
            draw.text(
                (cx + (card_w - (bb_s[2] - bb_s[0])) // 2 - bb_s[0], cy + card_h - 34 - bb_s[1]),
                card.subtitle,
                font=f_sub,
                fill=(185, 198, 216, 240),
            )

        img.save(out_path)
        return out_path

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    f_title = _font(21)
    f_lbl = _font(18)
    f_val = _font(30)
    f_sub = _font(16)

    bb_t = draw.textbbox((0, 0), card.title, font=f_title)
    bb_ll = draw.textbbox((0, 0), card.left_label, font=f_lbl)
    bb_lv = draw.textbbox((0, 0), card.left_value, font=f_val)
    bb_rl = draw.textbbox((0, 0), card.right_label, font=f_lbl)
    bb_rv = draw.textbbox((0, 0), card.right_value, font=f_val)
    col_need = max(
        bb_ll[2] - bb_ll[0],
        bb_lv[2] - bb_lv[0],
        bb_rl[2] - bb_rl[0],
        bb_rv[2] - bb_rv[0],
        _s(140),
    ) + _s(36)
    has_sub = bool(card.subtitle and card.subtitle.strip())
    sub_w = (draw.textbbox((0, 0), card.subtitle, font=f_sub)[2] + _s(40)) if has_sub else 0
    card_w = min(_s(540), max(_s(340), col_need * 2, (bb_t[2] - bb_t[0]) + _s(48), sub_w))
    card_h = _s(154) if has_sub else _s(126)

    cx = W - card_w - _s(28)
    cy = _s(22)
    draw.rounded_rectangle(
        (cx, cy, cx + card_w, cy + card_h),
        radius=_s(14),
        fill=(12, 16, 24, 224),
        outline=(245, 180, 45, 225),
        width=_s(2),
    )
    draw.text(
        (cx + (card_w - (bb_t[2] - bb_t[0])) // 2 - bb_t[0], cy + _s(12) - bb_t[1]),
        card.title,
        font=f_title,
        fill=(248, 196, 48, 255),
    )
    div_y = cy + _s(44)
    draw.line([(cx + _s(16), div_y), (cx + card_w - _s(16), div_y)], fill=(255, 255, 255, 48), width=max(1, _s(1)))

    mid_x = cx + card_w // 2
    col_bot = cy + card_h - (_s(34) if has_sub else _s(14))
    draw.line([(mid_x, div_y + _s(8)), (mid_x, col_bot)], fill=(255, 255, 255, 42), width=max(1, _s(1)))

    col_w = card_w // 2
    for col_idx, (lbl, bb_l, val, bb_v, val_color) in enumerate((
        (card.left_label, bb_ll, card.left_value, bb_lv, (255, 255, 255, 255)),
        (card.right_label, bb_rl, card.right_value, bb_rv, (248, 196, 48, 255)),
    )):
        col_cx = cx + col_idx * col_w + col_w // 2
        draw.text(
            (col_cx - (bb_l[2] - bb_l[0]) // 2 - bb_l[0], div_y + _s(10) - bb_l[1]),
            lbl,
            font=f_lbl,
            fill=(195, 208, 225, 255),
        )
        draw.text(
            (col_cx - (bb_v[2] - bb_v[0]) // 2 - bb_v[0], div_y + _s(36) - bb_v[1]),
            val,
            font=f_val,
            fill=val_color,
        )

    if has_sub:
        bb_s = draw.textbbox((0, 0), card.subtitle, font=f_sub)
        draw.text(
            (cx + (card_w - (bb_s[2] - bb_s[0])) // 2 - bb_s[0], cy + card_h - _s(28) - bb_s[1]),
            card.subtitle,
            font=f_sub,
            fill=(185, 198, 216, 240),
        )

    img.save(out_path)
    return out_path


def render_transition_stinger_png(
    out_path: Path,
    *,
    kind: str,
    badge_text: str,
    title_text: str = "",
    subtitle_text: str = "",
    layout: str = "landscape",
    bg_frame: Path | None = None,
) -> Path:
    """绘制正常解说 ↔ 慢放精讲的广播级短转场卡片（纯 Pillow，支持横/竖屏）。"""
    tw, th = (VW, VH) if layout == "vertical" else (W, H)
    if bg_frame is not None and bg_frame.exists():
        bg = Image.open(bg_frame).convert("RGB")
        # 等比铺满后柔和模糊压暗
        scale = max(tw / max(1, bg.width), th / max(1, bg.height))
        rw, rh = max(tw, int(round(bg.width * scale))), max(th, int(round(bg.height * scale)))
        bg = bg.resize((rw, rh), Image.Resampling.LANCZOS)
        ox, oy = (rw - tw) // 2, (rh - th) // 2
        bg = bg.crop((ox, oy, ox + tw, oy + th)).filter(ImageFilter.GaussianBlur(radius=18))
        base = bg.convert("RGBA")
        veil = Image.new("RGBA", (tw, th), (10, 14, 22, 206))
        base = Image.alpha_composite(base, veil)
    else:
        base = Image.new("RGBA", (tw, th), (12, 16, 24, 255))

    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    is_in = kind == "to_breakdown"
    accent = (224, 58, 66, 245) if is_in else (28, 164, 146, 245)
    accent_soft = (224, 58, 66, 46) if is_in else (28, 164, 146, 46)
    gold = (248, 196, 48, 245)

    # 广播级斜向动感切线光带（克制低饱和）
    band_w = int(tw * 0.24)
    skew = int(th * 0.18)
    cx_band = int(tw * (0.28 if is_in else 0.72))
    draw.polygon(
        [
            (cx_band - band_w // 2, 0),
            (cx_band + band_w // 2, 0),
            (cx_band + band_w // 2 - skew, th),
            (cx_band - band_w // 2 - skew, th),
        ],
        fill=accent_soft,
    )
    draw.line(
        [(cx_band - band_w // 2, 0), (cx_band - band_w // 2 - skew, th)],
        fill=(*accent[:3], 150),
        width=max(3, _s(3)),
    )

    if layout == "vertical":
        f_badge = _vfont(34)
        f_title = _vfont(54)
        f_sub = _vfont(32)
        cy = th // 2 - 40
        pad_x, pad_y, rad = 32, 16, 16
    else:
        f_badge = _font(26)
        f_title = _font(44)
        f_sub = _font(24)
        cy = th // 2 - _s(20)
        pad_x, pad_y, rad = _s(24), _s(12), _s(12)

    # 居中胶囊徽标
    bb_b = draw.textbbox((0, 0), badge_text, font=f_badge)
    bw, bh = bb_b[2] - bb_b[0] + pad_x * 2, bb_b[3] - bb_b[1] + pad_y * 2
    bx = (tw - bw) // 2
    by = cy - bh - (36 if layout == "vertical" else _s(26))
    draw.rounded_rectangle(
        (bx, by, bx + bw, by + bh),
        radius=rad,
        fill=accent,
        outline=(255, 255, 255, 75),
        width=2,
    )
    draw.text(
        (bx + pad_x - bb_b[0], by + pad_y - bb_b[1]),
        badge_text,
        font=f_badge,
        fill=(255, 255, 255, 255),
    )

    # 主标题
    if title_text:
        bb_t = draw.textbbox((0, 0), title_text, font=f_title)
        tx = (tw - (bb_t[2] - bb_t[0])) // 2 - bb_t[0]
        ty = cy - bb_t[1]
        draw.text((tx + 2, ty + 3), title_text, font=f_title, fill=(0, 0, 0, 180))
        draw.text((tx, ty), title_text, font=f_title, fill=(255, 255, 255, 255))
        line_y = cy + (bb_t[3] - bb_t[1]) + (28 if layout == "vertical" else _s(20))
    else:
        line_y = cy + (16 if layout == "vertical" else _s(12))

    # 居中金色细横线
    bar_w = int(tw * 0.16)
    draw.rounded_rectangle(
        ((tw - bar_w) // 2, line_y, (tw + bar_w) // 2, line_y + max(4, _s(4))),
        radius=2,
        fill=gold if is_in else accent,
    )

    # 副标题
    if subtitle_text:
        bb_s = draw.textbbox((0, 0), subtitle_text, font=f_sub)
        sx = (tw - (bb_s[2] - bb_s[0])) // 2 - bb_s[0]
        sy = line_y + (24 if layout == "vertical" else _s(18)) - bb_s[1]
        draw.text((sx, sy), subtitle_text, font=f_sub, fill=(208, 218, 232, 240))

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out_path, quality=95)
    return out_path
