"""纯 Pillow 骨骼与出拳轨迹叠加渲染器（严禁使用 ffmpeg drawtext/subtitles）。

支持两种调用方式：
1. `draw_perception_overlay_rgba()`：生成单帧透明 RGBA 图层（供 Studio 预览、audit_frames 与视频合成复用）；
2. `render_video_with_skeleton_overlay()`：将逐帧透明图层通过 ffmpeg 管道叠加到任意剪辑/原片上，
   支持精确的 `out_t -> (src_ms, zoom_crop)` 映射（原速、慢放、定格、局部放大全部帧级对齐）。
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..media import cjk_font
from ..schemas import PunchEvent, RoundPerception
from .pose import (
    HALPE_L_ANKLE,
    HALPE_L_BIG_TOE,
    HALPE_L_ELBOW,
    HALPE_L_HEEL,
    HALPE_L_HIP,
    HALPE_L_KNEE,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_NOSE,
    HALPE_R_ANKLE,
    HALPE_R_BIG_TOE,
    HALPE_R_ELBOW,
    HALPE_R_HEEL,
    HALPE_R_HIP,
    HALPE_R_KNEE,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
)

# Halpe-26 骨架连线
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (HALPE_L_SHOULDER, HALPE_R_SHOULDER),
    (HALPE_L_SHOULDER, HALPE_L_ELBOW),
    (HALPE_L_ELBOW, HALPE_L_WRIST),
    (HALPE_R_SHOULDER, HALPE_R_ELBOW),
    (HALPE_R_ELBOW, HALPE_R_WRIST),
    (HALPE_L_SHOULDER, HALPE_L_HIP),
    (HALPE_R_SHOULDER, HALPE_R_HIP),
    (HALPE_L_HIP, HALPE_R_HIP),
    (HALPE_L_HIP, HALPE_L_KNEE),
    (HALPE_L_KNEE, HALPE_L_ANKLE),
    (HALPE_R_HIP, HALPE_R_KNEE),
    (HALPE_R_KNEE, HALPE_R_ANKLE),
    (HALPE_L_ANKLE, HALPE_L_BIG_TOE),
    (HALPE_L_ANKLE, HALPE_L_HEEL),
    (HALPE_R_ANKLE, HALPE_R_BIG_TOE),
    (HALPE_R_ANKLE, HALPE_R_HEEL),
)

# 双拳手配色（RGBA）
_BOXER_COLORS = (
    (255, 213, 79, 220),   # boxer_A: 亮金黄
    (79, 195, 247, 220),   # boxer_B: 天青蓝
)
_BOXER_JOINT_FILL = (
    (255, 248, 225, 240),
    (225, 245, 254, 240),
)

# 拳路轨迹配色（按前手/后手区分）
_TRAIL_LEAD_RGB = (0, 230, 118)     # 前手：翠绿青
_TRAIL_REAR_RGB = (255, 82, 82)     # 后手：炽烈红橙
_TRAIL_POST_RGB = (255, 196, 0)     # 顶架：琥珀金

_EVENT_LABEL_ZH: dict[tuple[str, str, str], str] = {
    ("lead", "straight", "jab_flick"): "前手轻刺 (jab_flick)",
    ("lead", "straight", "jab_power"): "前手重刺·前手直拳 (jab_power)",
    ("lead", "straight", "jab_double"): "前手双刺 (jab_double)",
    ("lead", "straight", "post"): "伸臂顶架·非拳 (post)",
    ("lead", "straight", "paw"): "前手拍挡量距 (paw)",
    ("lead", "straight", "feint"): "前手虚招 (feint)",
    ("rear", "straight", "none"): "后手直拳 (cross)",
    ("lead", "hook", "none"): "前手勾拳 (lead_hook)",
    ("rear", "hook", "none"): "后手勾拳 (rear_hook)",
    ("lead", "uppercut", "none"): "前手上勾 (lead_uppercut)",
    ("rear", "uppercut", "none"): "后手上勾 (rear_uppercut)",
}


def format_event_badge_zh(ev: PunchEvent, boxer_names: dict[str, str] | None = None) -> str:
    """将 PunchEvent 格式化为简洁可读的中文战术角标。"""

    names = boxer_names or {}
    raw_name = names.get(ev.actor, ev.actor)
    # 去掉英文括号后缀，保留简短中文名
    short_name = raw_name.split("(")[0].strip() or ev.actor
    if "·" in short_name:
        short_name = short_name.split("·")[-1].strip()

    key = (ev.hand_role, ev.punch_type, ev.lead_subtype)
    label = _EVENT_LABEL_ZH.get(key)
    if label is None:
        role_zh = {"lead": "前手", "rear": "后手", "unknown": "手别待定"}.get(ev.hand_role, "")
        type_zh = {
            "straight": "直拳",
            "hook": "勾拳",
            "uppercut": "上勾拳",
            "overhand": "重摆拳",
            "unknown": "出拳(待定)",
        }.get(ev.punch_type, ev.punch_type)
        label = f"{role_zh}{type_zh}"

    conf = ev.confidence.get("lead_subtype") if ev.hand_role == "lead" and ev.punch_type == "straight" else ev.confidence.get("punch_type")
    conf_str = f" {int(round(conf * 100))}%" if isinstance(conf, (int, float)) and conf > 0 else ""
    out_zh = {"landed": " · 命中", "blocked": " · 受阻/贴架", "missed": " · 落空"}.get(ev.outcome, "")
    return f"{short_name} · {label}{conf_str}{out_zh}"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        fp = cjk_font()
        if fp:
            return ImageFont.truetype(str(fp), size=size)
    except Exception:  # noqa: BLE001
        pass
    return ImageFont.load_default()


def _map_point(
    x: float,
    y: float,
    *,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    crop_box: tuple[float, float, float, float] | None = None,
    dest_box: tuple[int, int, int, int] | None = None,
) -> tuple[float, float]:
    """把原画坐标 (x, y) 映射到输出画布坐标（支持局部放大 crop_box 与竖屏视频窗口 dest_box）。"""

    if crop_box is not None:
        cx0, cy0, cw, ch = crop_box
        nx = (x - cx0) / max(1.0, cw)
        ny = (y - cy0) / max(1.0, ch)
    else:
        nx = x / max(1.0, float(src_w))
        ny = y / max(1.0, float(src_h))

    if dest_box is not None:
        dx0, dy0, dw, dh = dest_box
        return dx0 + nx * dw, dy0 + ny * dh
    return nx * out_w, ny * out_h


def draw_perception_overlay_rgba(
    *,
    out_size: tuple[int, int],
    src_size: tuple[int, int],
    poses: np.ndarray,
    perception: RoundPerception,
    src_ms: float,
    fps: float,
    start_ms: int,
    crop_box: tuple[float, float, float, float] | None = None,
    dest_box: tuple[int, int, int, int] | None = None,
    trail_frames: int = 12,
    min_score: float = 0.28,
    show_hud: bool = True,
    font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] | None = None,
) -> Image.Image:
    """绘制单帧透明 RGBA 骨骼 + 出拳轨迹 + 战术事件角标。"""

    out_w, out_h = out_size
    src_w, src_h = src_size
    img = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    if poses.ndim != 4 or poses.shape[0] == 0:
        return img

    t_len = poses.shape[0]
    frame_ms = 1000.0 / max(1.0, float(fps))
    f_idx = int(round((src_ms - start_ms) / frame_ms))
    if f_idx < 0 or f_idx >= t_len:
        return img

    draw = ImageDraw.Draw(img, "RGBA")
    scale_k = max(0.6, min(out_w, out_h) / 1080.0)
    line_w = max(2, int(round(4.0 * scale_k)))
    joint_r = max(3, int(round(5.0 * scale_k)))

    def _pt(raw_xy: np.ndarray) -> tuple[float, float]:
        return _map_point(
            float(raw_xy[0]),
            float(raw_xy[1]),
            src_w=src_w,
            src_h=src_h,
            out_w=out_w,
            out_h=out_h,
            crop_box=crop_box,
            dest_box=dest_box,
        )

    def _in_dest(px: float, py: float) -> bool:
        if dest_box is not None:
            dx0, dy0, dw, dh = dest_box
            return dx0 - 20 <= px <= dx0 + dw + 20 and dy0 - 20 <= py <= dy0 + dh + 20
        return -20 <= px <= out_w + 20 and -20 <= py <= out_h + 20

    # 1) 绘制两位拳手 Halpe-26 骨骼
    for slot in (0, 1):
        kp = poses[f_idx, slot]
        edge_col = _BOXER_COLORS[slot]
        joint_col = _BOXER_JOINT_FILL[slot]

        # 骨架连线
        for i, j in SKELETON_EDGES:
            if kp[i, 2] < min_score or kp[j, 2] < min_score:
                continue
            p1 = _pt(kp[i, :2])
            p2 = _pt(kp[j, :2])
            if not (_in_dest(*p1) and _in_dest(*p2)):
                continue
            # 轻描黑边增强对比度
            draw.line([p1, p2], fill=(0, 0, 0, 140), width=line_w + 2)
            draw.line([p1, p2], fill=edge_col, width=line_w)

        # 关键点圆点（头部 + 上肢 + 髋 + 脚踝）
        for j in (
            HALPE_NOSE,
            HALPE_L_SHOULDER,
            HALPE_R_SHOULDER,
            HALPE_L_ELBOW,
            HALPE_R_ELBOW,
            HALPE_L_WRIST,
            HALPE_R_WRIST,
            HALPE_L_HIP,
            HALPE_R_HIP,
            HALPE_L_KNEE,
            HALPE_R_KNEE,
            HALPE_L_ANKLE,
            HALPE_R_ANKLE,
        ):
            if kp[j, 2] < min_score:
                continue
            px, py = _pt(kp[j, :2])
            if not _in_dest(px, py):
                continue
            r = joint_r + 2 if j in (HALPE_L_WRIST, HALPE_R_WRIST) else joint_r
            draw.ellipse((px - r, py - r, px + r, py + r), fill=joint_col, outline=(0, 0, 0, 190), width=2)

    # 2) 找到当前时刻活跃的出拳事件（仅展示非 poor 遮挡的清晰/部分可见事件，人工复核与最贴近峰值的事件优先置顶）
    active_events = [
        ev
        for ev in perception.events
        if ev.visibility != "poor" and (ev.onset_ms - 60) <= src_ms <= (ev.end_ms + 260)
    ]
    active_events.sort(key=lambda ev: (not ev.human_verified, abs(ev.peak_ms - src_ms)))

    # 3) 绘制出拳手腕动态轨迹尾迹 + 峰值冲击光环
    max_step_px = max(80.0, 0.08 * out_w)
    for ev in active_events:
        slot = 0 if ev.actor == "boxer_A" else 1
        wr_idx = HALPE_L_WRIST if ev.hand_side == "left" else HALPE_R_WRIST
        if ev.lead_subtype == "post":
            base_rgb = _TRAIL_POST_RGB
        elif ev.hand_role == "rear":
            base_rgb = _TRAIL_REAR_RGB
        else:
            base_rgb = _TRAIL_LEAD_RGB

        t_lo = max(0, f_idx - trail_frames)
        pts: list[tuple[float, float]] = []
        for k in range(t_lo, f_idx + 1):
            if poses[k, slot, wr_idx, 2] >= min_score:
                pt = _pt(poses[k, slot, wr_idx, :2])
                if _in_dest(*pt):
                    # 防止单帧遮挡跳点拉出跨屏直线：遇到瞬移则从最新段重新开始
                    if pts and ((pt[0] - pts[-1][0]) ** 2 + (pt[1] - pts[-1][1]) ** 2) ** 0.5 > max_step_px:
                        pts = [pt]
                    else:
                        pts.append(pt)
        if len(pts) >= 2:
            n_seg = len(pts) - 1
            for s_i in range(n_seg):
                frac = (s_i + 1) / float(n_seg)
                alpha = int(round(55 + 200 * frac))
                w_seg = max(2, int(round((3.0 + 7.0 * frac) * scale_k)))
                draw.line(
                    [pts[s_i], pts[s_i + 1]],
                    fill=(base_rgb[0], base_rgb[1], base_rgb[2], alpha),
                    width=w_seg,
                )

        # 峰值触点光环（|src_ms - peak_ms| <= 140ms）
        if abs(src_ms - ev.peak_ms) <= 140 and poses[f_idx, slot, wr_idx, 2] >= min_score:
            px, py = _pt(poses[f_idx, slot, wr_idx, :2])
            if _in_dest(px, py):
                ring_r = int(round((18 + 16 * (1.0 - abs(src_ms - ev.peak_ms) / 140.0)) * scale_k))
                draw.ellipse(
                    (px - ring_r, py - ring_r, px + ring_r, py + ring_r),
                    outline=(base_rgb[0], base_rgb[1], base_rgb[2], 235),
                    width=max(3, int(round(4.0 * scale_k))),
                )

    # 4) 顶部/左上战术识别角标（选手色标 + 当前活跃拳种）
    if show_hud:
        fc = font_cache if font_cache is not None else {}
        f_sz = max(18, int(round(24 * scale_k)))
        f_sm = max(14, int(round(19 * scale_k)))
        if f_sz not in fc:
            fc[f_sz] = _load_font(f_sz)
        if f_sm not in fc:
            fc[f_sm] = _load_font(f_sm)
        font_main = fc[f_sz]
        font_small = fc[f_sm]

        # 图例条放在右上角，按真实颜色分别绘制色标与文字
        pad = int(round(24 * scale_k))
        name_a = perception.boxer_names.get("boxer_A", "A").split("(")[0].strip()
        name_b = perception.boxer_names.get("boxer_B", "B").split("(")[0].strip()
        if "·" in name_a:
            name_a = name_a.split("·")[-1].strip()
        if "·" in name_b:
            name_b = name_b.split("·")[-1].strip()
        legend_parts: list[tuple[str, tuple[int, int, int, int]]] = [
            ("骨骼追踪  ", (200, 210, 224, 235)),
            ("●", _BOXER_COLORS[0]),
            (f"{name_a}  ", (245, 248, 252, 240)),
            ("●", _BOXER_COLORS[1]),
            (f"{name_b}  ", (245, 248, 252, 240)),
            ("━", (*_TRAIL_LEAD_RGB, 255)),
            ("前手  ", (230, 238, 246, 235)),
            ("━", (*_TRAIL_REAR_RGB, 255)),
            ("后手", (230, 238, 246, 235)),
        ]
        part_ws = [draw.textbbox((0, 0), s, font=font_small)[2] for s, _ in legend_parts]
        full_b = draw.textbbox((0, 0), "".join(s for s, _ in legend_parts), font=font_small)
        lw = sum(part_ws)
        lh = full_b[3] - full_b[1]
        lx1 = out_w - pad
        lx0 = lx1 - lw - 32
        ly0 = pad
        ly1 = ly0 + lh + 18
        draw.rounded_rectangle((lx0, ly0, lx1, ly1), radius=10, fill=(14, 18, 26, 185), outline=(255, 255, 255, 70), width=1)
        cx = lx0 + 16
        ty = ly0 + 9 - full_b[1]
        for (txt_p, col_p), w_p in zip(legend_parts, part_ws):
            draw.text((cx, ty), txt_p, font=font_small, fill=col_p)
            cx += w_p

        # 活跃出拳事件胶囊卡片（右上角图例下方，最多显示 2 条）
        cur_y = ly1 + int(round(10 * scale_k))
        for ev in active_events[:2]:
            txt = format_event_badge_zh(ev, perception.boxer_names)
            tb = draw.textbbox((0, 0), txt, font=font_main)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]
            accent = _TRAIL_POST_RGB if ev.lead_subtype == "post" else (_TRAIL_REAR_RGB if ev.hand_role == "rear" else _TRAIL_LEAD_RGB)
            bx1 = out_w - pad
            bx0 = bx1 - tw - 42
            by0 = cur_y
            by1 = by0 + th + 20
            draw.rounded_rectangle((bx0, by0, bx1, by1), radius=12, fill=(12, 16, 24, 210), outline=(*accent, 230), width=2)
            # 左侧彩色竖条
            draw.rounded_rectangle((bx0 + 6, by0 + 6, bx0 + 13, by1 - 6), radius=3, fill=(*accent, 255))
            draw.text((bx0 + 24, by0 + 10 - tb[1]), txt, font=font_main, fill=(255, 255, 255, 250))
            cur_y = by1 + int(round(8 * scale_k))

    return img


def render_clip_with_skeleton_overlay(
    in_video: Path,
    out_video: Path,
    *,
    poses_npz: Path,
    perception: RoundPerception,
    frame_to_src_ms: Callable[[int, float], float | None],
    frame_to_crop: Callable[[int, float], tuple[float, float, float, float] | None] | None = None,
    dest_box: tuple[int, int, int, int] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """将骨骼与出拳轨迹透明 RGBA 流实时叠加到任意已渲染视频上，保留原音轨。

    通过单个 ffmpeg 进程读取原视频 + 管道 RGBA 叠加流完成 `overlay`，绝不使用 drawtext/subtitles。
    """

    in_video = Path(in_video)
    out_video = Path(out_video)
    out_video.parent.mkdir(parents=True, exist_ok=True)

    pdata = np.load(poses_npz, allow_pickle=False)
    poses = pdata["poses"].astype(np.float32)
    pose_fps = float(pdata["fps"].item())
    pose_start_ms = int(pdata["start_ms"].item())
    src_w = int(pdata["frame_w"].item()) if "frame_w" in pdata else 1920
    src_h = int(pdata["frame_h"].item()) if "frame_h" in pdata else 1080

    # 探测输入视频宽高、帧率与时长
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(in_video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    info = json.loads(probe.stdout)
    st = info["streams"][0]
    out_w = int(st["width"])
    out_h = int(st["height"])
    num, den = (st["r_frame_rate"].split("/") + ["1"])[:2]
    out_fps = float(num) / max(1.0, float(den))
    dur = float(info["format"]["duration"])
    total_frames = int(round(dur * out_fps))
    if st.get("nb_frames") and str(st["nb_frames"]).isdigit():
        total_frames = int(st["nb_frames"])

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(in_video),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{out_fps:.6f}",
        "-i",
        "pipe:0",
        "-filter_complex",
        "[0:v][1:v]overlay=0:0:shortest=1,format=yuv420p[vout]",
        "-map",
        "[vout]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(out_video),
    ]

    log(f"  [overlay] 叠加骨骼与出拳轨迹：{out_w}x{out_h} @ {out_fps:.2f}fps（共 {total_frames} 帧）")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    empty_bytes = bytes(out_w * out_h * 4)
    font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    try:
        for f_i in range(total_frames):
            out_t = f_i / out_fps
            src_ms = frame_to_src_ms(f_i, out_t)
            if src_ms is None:
                proc.stdin.write(empty_bytes)
            else:
                crop = frame_to_crop(f_i, out_t) if frame_to_crop is not None else None
                ov = draw_perception_overlay_rgba(
                    out_size=(out_w, out_h),
                    src_size=(src_w, src_h),
                    poses=poses,
                    perception=perception,
                    src_ms=src_ms,
                    fps=pose_fps,
                    start_ms=pose_start_ms,
                    crop_box=crop,
                    dest_box=dest_box,
                    font_cache=font_cache,
                )
                proc.stdin.write(ov.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg 骨骼轨迹叠加失败 (code={ret}): {stderr_out[:400]}")
    return out_video


def render_round_with_skeleton_overlay(
    rendered_video: Path,
    out_video: Path,
    *,
    edit_map_path: Path,
    poses_npz: Path,
    perception: RoundPerception,
    analysis: "RoundAnalysis | None" = None,
    layout: str = "landscape",
    log: Callable[[str], None] = print,
) -> Path:
    """基于 edit_map.json 将骨骼与出拳轨迹帧级精准叠加到成片（原速/慢放/定格/回放全覆盖，片尾卡自动隐藏）。"""

    from ..evidence import load_edit_map, map_output_to_source_ms

    edit_map = load_edit_map(edit_map_path)
    pdata = np.load(poses_npz, allow_pickle=False)
    src_w = int(pdata["frame_w"].item()) if "frame_w" in pdata else 1920
    src_h = int(pdata["frame_h"].item()) if "frame_h" in pdata else 1080

    # 为含局部 zoom 的精讲段预建 (source_start_ms, source_end_ms) -> crop_box 映射
    zoom_spans: list[tuple[int, int, tuple[float, float, float, float]]] = []
    if analysis is not None:
        for m in analysis.moments:
            if not m.enabled:
                continue
            for b in m.beats:
                z = b.zoom or m.zoom
                if z is not None and z.scale > 1.01:
                    cw = src_w / z.scale
                    ch = src_h / z.scale
                    cx0 = max(0.0, min(src_w - cw, z.cx * src_w - cw / 2.0))
                    cy0 = max(0.0, min(src_h - ch, z.cy * src_h - ch / 2.0))
                    b_s = int(round(b.start * 1000))
                    b_e = int(round((b.end if b.end is not None else b.start) * 1000))
                    zoom_spans.append((b_s, b_e, (cx0, cy0, cw, ch)))

    def _to_src_ms(_f_i: int, out_t: float) -> float | None:
        hit = map_output_to_source_ms(edit_map, int(round(out_t * 1000.0)))
        if hit is None:
            return None
        src_ms, seg = hit
        if seg.kind in ("outro", "transition", "intro"):
            return None
        if src_ms < perception.start_ms - 50 or src_ms > perception.end_ms + 50:
            return None
        return float(src_ms)

    def _to_crop(_f_i: int, out_t: float) -> tuple[float, float, float, float] | None:
        if not zoom_spans:
            return None
        hit = map_output_to_source_ms(edit_map, int(round(out_t * 1000.0)))
        if hit is None:
            return None
        src_ms, seg = hit
        if seg.kind in ("live", "normal_replay", "outro", "transition", "intro"):
            return None
        for zs, ze, box in zoom_spans:
            if zs - 80 <= src_ms <= ze + 80:
                return box
        return None

    dest_box: tuple[int, int, int, int] | None = None
    if layout == "vertical":
        from ..ui_overlay import V_BOX_H, V_BOX_W, V_BOX_X, V_BOX_Y

        dest_box = (V_BOX_X, V_BOX_Y, V_BOX_W, V_BOX_H)

    return render_clip_with_skeleton_overlay(
        rendered_video,
        out_video,
        poses_npz=poses_npz,
        perception=perception,
        frame_to_src_ms=_to_src_ms,
        frame_to_crop=_to_crop if zoom_spans else None,
        dest_box=dest_box,
        log=log,
    )
