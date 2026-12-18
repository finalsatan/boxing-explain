"""M1：擂台选手过滤、跨帧追踪（IoU + 速度预测）与短裤/拳套 HSV 外观身份绑定。

全部逻辑纯 NumPy 实现（不依赖 OpenCV），可 100% 离线单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .pose import (
    HALPE_L_ELBOW,
    HALPE_L_HIP,
    HALPE_L_KNEE,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_R_ELBOW,
    HALPE_R_HIP,
    HALPE_R_KNEE,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
    NUM_HALPE_KPTS,
)

# 颜色关键词表（支持中英文外观描述解析）
_COLOR_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("white", ("白短裤", "白色短裤", "白裤", "white")),
    ("black", ("黑短裤", "黑色短裤", "黑裤", "black")),
    ("blue", ("蓝短裤", "蓝色短裤", "深蓝短裤", "蓝裤", "blue", "navy")),
    ("red", ("红短裤", "红色短裤", "酒红短裤", "红裤", "red", "crimson", "burgundy")),
    ("pink", ("粉红", "粉色", "粉短裤", "pink")),
    ("yellow", ("黄短裤", "黄色短裤", "金色短裤", "金短裤", "yellow", "gold")),
    ("green", ("绿短裤", "绿色短裤", "green")),
    ("purple", ("紫短裤", "紫色短裤", "purple")),
    ("gray", ("灰短裤", "灰色短裤", "深灰短裤", "灰裤", "gray", "grey")),
)

_GLOVE_COLOR_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("red", ("红拳套", "红色拳套", "酒红拳套", "酒红色拳套", "red", "burgundy")),
    ("white", ("白拳套", "白色拳套", "white")),
    ("black", ("黑拳套", "黑色拳套", "black")),
    ("blue", ("蓝拳套", "蓝色拳套", "blue")),
    ("gold", ("金拳套", "金色拳套", "黄拳套", "gold", "yellow")),
)

_SHIRT_COLOR_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("white", ("白衣", "白色短袖", "白短袖", "白t恤", "白色t恤", "白背心", "白色背心", "white shirt", "white tank")),
    ("black", ("黑衣", "黑色短袖", "黑短袖", "黑t恤", "黑色t恤", "黑背心", "黑色背心", "黑金", "black shirt", "black tank")),
    ("blue", ("蓝衣", "蓝色短袖", "深蓝短袖", "蓝t恤", "蓝背心", "blue shirt")),
    ("red", ("红衣", "红色短袖", "红t恤", "红背心", "red shirt")),
    ("gray", ("灰衣", "灰色短袖", "灰t恤", "灰背心", "gray shirt", "grey shirt")),
    ("yellow", ("黄衣", "黄色短袖", "黄t恤", "金衣", "yellow shirt")),
    ("green", ("绿衣", "绿色短袖", "绿t恤", "green shirt")),
)


@dataclass(frozen=True)
class BoxerColorProfile:
    trunk_color: str | None = None
    glove_color: str | None = None
    shirt_color: str | None = None


def parse_color_profile(
    appearance: str = "",
    *,
    trunk_color: str | None = None,
    glove_color: str | None = None,
    shirt_color: str | None = None,
) -> BoxerColorProfile:
    """从 Fighter.appearance 与可选结构化字段解析短裤/上衣/拳套主色（兼容职业赤膊与业余穿衣赛）。"""

    text = (appearance or "").lower()
    t_col = (trunk_color or "").strip().lower() or None
    g_col = (glove_color or "").strip().lower() or None
    s_col = (shirt_color or "").strip().lower() or None

    if t_col is None:
        for cname, kws in _COLOR_KEYWORDS:
            if any(kw in text for kw in kws):
                t_col = cname
                break
        # 兜底：若短裤二字之前紧跟颜色字
        if t_col is None and "短裤" in text:
            idx = text.find("短裤")
            ctx = text[max(0, idx - 6) : idx]
            for cname, ch in (
                ("white", "白"),
                ("black", "黑"),
                ("blue", "蓝"),
                ("red", "红"),
                ("pink", "粉"),
                ("yellow", "黄"),
                ("green", "绿"),
                ("purple", "紫"),
            ):
                if ch in ctx:
                    t_col = cname
                    break

    if g_col is None:
        for cname, kws in _GLOVE_COLOR_KEYWORDS:
            if any(kw in text for kw in kws):
                g_col = cname
                break

    if s_col is None:
        for cname, kws in _SHIRT_COLOR_KEYWORDS:
            if any(kw in text for kw in kws):
                s_col = cname
                break

    return BoxerColorProfile(trunk_color=t_col, glove_color=g_col, shirt_color=s_col)


def _bgr_patch_to_hsv(patch_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """纯 NumPy BGR(uint8) -> HSV（H:0..360, S:0..1, V:0..1）。"""

    if patch_bgr.size == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty
    rgb = patch_bgr[..., ::-1].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-5
    r_max = nz & (cmax == r)
    g_max = nz & (cmax == g)
    b_max = nz & (cmax == b)
    h[r_max] = (60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0))
    h[g_max] = (60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0))
    h[b_max] = (60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0))

    s = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)
    v = cmax
    return h.ravel(), s.ravel(), v.ravel()


def color_match_score(patch_bgr: np.ndarray, color_name: str | None) -> float:
    """计算图像块与指定颜色名称的匹配像素占比 [0, 1]。"""

    if not color_name or patch_bgr.size == 0:
        return 0.0
    h, s, v = _bgr_patch_to_hsv(patch_bgr)
    if h.size == 0:
        return 0.0
    c = color_name.lower()
    if c == "white":
        mask = (s <= 0.28) & (v >= 0.62)
    elif c == "black":
        mask = v <= 0.26
    elif c == "blue":
        mask = (h >= 190.0) & (h <= 255.0) & (s >= 0.25) & (v >= 0.20)
    elif c == "red":
        mask = ((h <= 20.0) | (h >= 335.0)) & (s >= 0.30) & (v >= 0.22)
    elif c == "pink":
        mask = (h >= 300.0) & (h <= 355.0) & (s >= 0.18) & (v >= 0.45)
    elif c in ("yellow", "gold"):
        mask = (h >= 35.0) & (h <= 70.0) & (s >= 0.28) & (v >= 0.40)
    elif c == "green":
        mask = (h >= 75.0) & (h <= 165.0) & (s >= 0.25) & (v >= 0.20)
    elif c == "purple":
        mask = (h >= 255.0) & (h <= 310.0) & (s >= 0.22) & (v >= 0.20)
    elif c == "gray":
        mask = (s <= 0.22) & (v >= 0.28) & (v <= 0.72)
    else:
        return 0.0
    return float(np.mean(mask))


def extract_trunk_patch(
    frame_bgr: np.ndarray,
    bbox: np.ndarray,
    kpt: np.ndarray,
    score: np.ndarray,
) -> np.ndarray:
    """提取人物短裤区域图像块（优先用双髋-双膝关键点，退化回 bbox 中下段）。"""

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    if score[HALPE_L_HIP] >= 0.30 and score[HALPE_R_HIP] >= 0.30:
        hx = 0.5 * (float(kpt[HALPE_L_HIP, 0]) + float(kpt[HALPE_R_HIP, 0]))
        hy = 0.5 * (float(kpt[HALPE_L_HIP, 1]) + float(kpt[HALPE_R_HIP, 1]))
        hip_w = max(abs(float(kpt[HALPE_L_HIP, 0] - kpt[HALPE_R_HIP, 0])), 0.20 * bw)
        if score[HALPE_L_KNEE] >= 0.25 and score[HALPE_R_KNEE] >= 0.25:
            ky = 0.5 * (float(kpt[HALPE_L_KNEE, 1]) + float(kpt[HALPE_R_KNEE, 1]))
            ry0 = hy - 0.10 * max(10.0, ky - hy)
            ry1 = hy + 0.65 * max(10.0, ky - hy)
        else:
            ry0 = hy - 0.04 * bh
            ry1 = hy + 0.22 * bh
        rx0 = hx - 0.70 * hip_w
        rx1 = hx + 0.70 * hip_w
    else:
        rx0 = x1 + 0.22 * bw
        rx1 = x2 - 0.22 * bw
        ry0 = y1 + 0.45 * bh
        ry1 = y1 + 0.68 * bh

    ix0 = max(0, min(w - 1, int(rx0)))
    ix1 = max(ix0 + 1, min(w, int(rx1)))
    iy0 = max(0, min(h - 1, int(ry0)))
    iy1 = max(iy0 + 1, min(h, int(ry1)))
    return frame_bgr[iy0:iy1, ix0:ix1]


def extract_upper_patch(
    frame_bgr: np.ndarray,
    bbox: np.ndarray,
    kpt: np.ndarray,
    score: np.ndarray,
) -> np.ndarray:
    """提取人物上半身躯干图像块（肩到髋，供穿衣业余赛与裁判区分使用）。"""

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if (
        score[HALPE_L_SHOULDER] >= 0.25
        and score[HALPE_R_SHOULDER] >= 0.25
        and score[HALPE_L_HIP] >= 0.25
        and score[HALPE_R_HIP] >= 0.25
    ):
        sy = 0.5 * (float(kpt[HALPE_L_SHOULDER, 1]) + float(kpt[HALPE_R_SHOULDER, 1]))
        hy = 0.5 * (float(kpt[HALPE_L_HIP, 1]) + float(kpt[HALPE_R_HIP, 1]))
        sx0 = min(float(kpt[HALPE_L_SHOULDER, 0]), float(kpt[HALPE_R_SHOULDER, 0]))
        sx1 = max(float(kpt[HALPE_L_SHOULDER, 0]), float(kpt[HALPE_R_SHOULDER, 0]))
        ux0, ux1 = max(0, int(sx0)), min(w, int(max(sx1, sx0 + 12)))
        uy0, uy1 = max(0, int(sy + 0.08 * max(10.0, hy - sy))), min(h, int(hy))
    else:
        ux0, ux1 = max(0, int(x1 + 0.25 * bw)), min(w, int(x2 - 0.25 * bw))
        uy0, uy1 = max(0, int(y1 + 0.20 * bh)), min(h, int(y1 + 0.48 * bh))
    ux1 = max(ux0 + 1, min(w, ux1))
    uy1 = max(uy0 + 1, min(h, uy1))
    return frame_bgr[uy0:uy1, ux0:ux1]


def is_referee_appearance(
    frame_bgr: np.ndarray,
    bbox: np.ndarray,
    kpt: np.ndarray,
    score: np.ndarray,
) -> bool:
    """启发式识别拳击裁判（穿浅色/浅蓝白衬衫 + 深色长裤，区别于赤膊拳手）。"""

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

    # 上半身躯干块（肩到髋）
    if (
        score[HALPE_L_SHOULDER] >= 0.25
        and score[HALPE_R_SHOULDER] >= 0.25
        and score[HALPE_L_HIP] >= 0.25
        and score[HALPE_R_HIP] >= 0.25
    ):
        sy = 0.5 * (float(kpt[HALPE_L_SHOULDER, 1]) + float(kpt[HALPE_R_SHOULDER, 1]))
        hy = 0.5 * (float(kpt[HALPE_L_HIP, 1]) + float(kpt[HALPE_R_HIP, 1]))
        sx0 = min(float(kpt[HALPE_L_SHOULDER, 0]), float(kpt[HALPE_R_SHOULDER, 0]))
        sx1 = max(float(kpt[HALPE_L_SHOULDER, 0]), float(kpt[HALPE_R_SHOULDER, 0]))
        ux0, ux1 = max(0, int(sx0)), min(w, int(max(sx1, sx0 + 12)))
        uy0, uy1 = max(0, int(sy + 0.08 * max(10.0, hy - sy))), min(h, int(hy))
    else:
        ux0, ux1 = max(0, int(x1 + 0.25 * bw)), min(w, int(x2 - 0.25 * bw))
        uy0, uy1 = max(0, int(y1 + 0.20 * bh)), min(h, int(y1 + 0.48 * bh))

    if ux1 <= ux0 + 2 or uy1 <= uy0 + 2:
        return False
    upper_patch = frame_bgr[uy0:uy1, ux0:ux1]
    h_u, s_u, v_u = _bgr_patch_to_hsv(upper_patch)
    if h_u.size == 0:
        return False
    # 浅白/浅蓝/灰衬衫（冷色或低饱和高亮，非肤色 H in [5..42]）；赤膊拳手通常 < 0.12，裁判侧身也在 0.30–0.85
    is_shirt = ((s_u <= 0.28) & (v_u >= 0.50)) | ((h_u >= 165.0) & (h_u <= 245.0) & (v_u >= 0.42))
    shirt_ratio = float(np.mean(is_shirt))
    if shirt_ratio < 0.28:
        return False
    # 配合下身深色裁判西裤
    trunk_patch = extract_trunk_patch(frame_bgr, bbox, kpt, score)
    dark_pants = color_match_score(trunk_patch, "black")
    return dark_pants >= 0.45


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-5, float(a[2] - a[0]) * float(a[3] - a[1]))
    area_b = max(1e-5, float(b[2] - b[0]) * float(b[3] - b[1]))
    return inter / (area_a + area_b - inter)


@dataclass
class FrameDetection:
    bbox: np.ndarray  # (4,)
    kpt: np.ndarray  # (26, 2)
    score: np.ndarray  # (26,)
    center: np.ndarray  # (2,)
    color_a: float = 0.0
    color_b: float = 0.0


def filter_ring_detections(
    bboxes: np.ndarray,
    kpts: np.ndarray,
    scores: np.ndarray,
    *,
    frame_width: int,
    frame_height: int,
    active_x: tuple[int, int] | None = None,
    frame_bgr: np.ndarray | None = None,
    profile_a: BoxerColorProfile | None = None,
    profile_b: BoxerColorProfile | None = None,
    min_height_ratio: float = 0.20,
    min_upper_score: float = 0.22,
    filter_referee: bool | None = None,
) -> list[FrameDetection]:
    """过滤背景观众与残缺检测，并计算候选人物相对 A/B 选手上衣+短裤配色的相似度。"""

    if len(bboxes) == 0 or len(kpts) == 0:
        return []
    ax0, ax1 = active_x if active_x is not None else (0, frame_width)
    active_w = max(1, ax1 - ax0)
    # 穿衣业余赛默认关闭“浅色衬衫=裁判”启发式，避免误杀穿白 T 恤的业余选手
    has_clothed_boxer = bool(
        (profile_a and profile_a.shirt_color) or (profile_b and profile_b.shirt_color)
    )
    do_ref_filter = (not has_clothed_boxer) if filter_referee is None else bool(filter_referee)
    out: list[FrameDetection] = []

    for i in range(min(len(bboxes), len(kpts), len(scores))):
        bb = np.asarray(bboxes[i], dtype=np.float32)[:4]
        kp = np.asarray(kpts[i], dtype=np.float32)
        sc = np.asarray(scores[i], dtype=np.float32)
        bh = float(bb[3] - bb[1])
        if bh < min_height_ratio * frame_height:
            continue
        upper_idx = [HALPE_L_SHOULDER, HALPE_R_SHOULDER, HALPE_L_ELBOW, HALPE_R_ELBOW, HALPE_L_WRIST, HALPE_R_WRIST]
        if float(np.mean(sc[upper_idx])) < min_upper_score:
            continue
        cx = 0.5 * (float(bb[0]) + float(bb[2]))
        cy = 0.5 * (float(bb[1]) + float(bb[3]))
        if not (ax0 + 0.02 * active_w <= cx <= ax1 - 0.02 * active_w):
            continue
        if sc[HALPE_L_SHOULDER] >= 0.25 and sc[HALPE_R_SHOULDER] >= 0.25:
            center = 0.5 * (kp[HALPE_L_SHOULDER] + kp[HALPE_R_SHOULDER])
        else:
            center = np.array([cx, cy], dtype=np.float32)

        ca, cb = 0.0, 0.0
        if frame_bgr is not None:
            if do_ref_filter and is_referee_appearance(frame_bgr, bb, kp, sc):
                continue
            if profile_a or profile_b:
                trunk_patch = extract_trunk_patch(frame_bgr, bb, kp, sc)
                upper_patch = extract_upper_patch(frame_bgr, bb, kp, sc) if has_clothed_boxer else None

                def _profile_score(prof: BoxerColorProfile | None) -> float:
                    if prof is None:
                        return 0.0
                    vals: list[float] = []
                    if prof.shirt_color and upper_patch is not None:
                        vals.append(color_match_score(upper_patch, prof.shirt_color) * 1.25)
                    if prof.trunk_color:
                        vals.append(color_match_score(trunk_patch, prof.trunk_color))
                    return float(np.mean(vals)) if vals else 0.0

                ca = _profile_score(profile_a)
                cb = _profile_score(profile_b)
        out.append(FrameDetection(bbox=bb, kpt=kp, score=sc, center=center, color_a=ca, color_b=cb))

    # 若候选超过 5 个，按 bbox 面积优先保留最大的 5 个擂台主体（2 拳手 + 裁判 + 偶发边角）
    if len(out) > 5:
        out.sort(key=lambda d: float((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])), reverse=True)
        out = out[:5]
    return out


@dataclass
class _Track:
    track_id: int
    frames: dict[int, FrameDetection]
    last_frame: int
    last_bbox: np.ndarray
    last_center: np.ndarray
    velocity: np.ndarray
    sum_color_a: float = 0.0
    sum_color_b: float = 0.0
    sum_area: float = 0.0

    @property
    def length(self) -> int:
        return len(self.frames)

    @property
    def mean_color_a(self) -> float:
        return self.sum_color_a / max(1, self.length)

    @property
    def mean_color_b(self) -> float:
        return self.sum_color_b / max(1, self.length)

    @property
    def mean_area(self) -> float:
        return self.sum_area / max(1, self.length)


def track_and_bind_boxers(
    frame_detections: Sequence[Sequence[FrameDetection]],
    *,
    frame_width: int,
    frame_height: int,
    scene_cuts: Sequence[int] = (),
    max_lost_frames: int = 12,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """跨帧关联并把两名活跃拳手绑定到固定槽位 [0=boxer_A, 1=boxer_B]。

    返回：
    - poses: float32[T, 2, 26, 3]  （x, y, score）
    - bboxes: float32[T, 2, 4]     （x1, y1, x2, y2）
    - diagnostics: dict（覆盖率、轨迹数等统计）
    """

    t_len = len(frame_detections)
    poses = np.zeros((t_len, 2, NUM_HALPE_KPTS, 3), dtype=np.float32)
    bboxes = np.zeros((t_len, 2, 4), dtype=np.float32)
    if t_len == 0:
        return poses, bboxes, {"boxer_A_coverage": 0.0, "boxer_B_coverage": 0.0, "num_tracks": 0.0}

    cut_set = sorted({0, t_len} | {int(c) for c in scene_cuts if 0 < int(c) < t_len})
    max_center_dist = max(60.0, 0.22 * frame_width)
    total_tracks = 0

    # 按切镜头分段独立追踪，然后逐段用短裤颜色 + 跨段连续性分配 A/B
    prev_last_centers: dict[int, np.ndarray] = {}

    for seg_idx in range(len(cut_set) - 1):
        seg_start = cut_set[seg_idx]
        seg_end = cut_set[seg_idx + 1]
        active_tracks: list[_Track] = []
        finished_tracks: list[_Track] = []
        next_tid = 1

        for t in range(seg_start, seg_end):
            dets = list(frame_detections[t])
            # 清理超时轨迹
            still_active: list[_Track] = []
            for tr in active_tracks:
                if t - tr.last_frame > max_lost_frames:
                    finished_tracks.append(tr)
                else:
                    still_active.append(tr)
            active_tracks = still_active

            if not dets:
                continue

            # 计算代价矩阵（融合 IoU 与预测中心距离）
            pairs: list[tuple[float, int, int]] = []
            for tr_i, tr in enumerate(active_tracks):
                dt = max(1, t - tr.last_frame)
                pred_c = tr.last_center + tr.velocity * min(dt, 4)
                for d_i, det in enumerate(dets):
                    iou = _bbox_iou(tr.last_bbox, det.bbox)
                    dist = float(np.linalg.norm(det.center - pred_c))
                    if iou < 0.08 and dist > max_center_dist:
                        continue
                    cost = (1.0 - iou) * 0.55 + min(1.0, dist / max_center_dist) * 0.45
                    pairs.append((cost, tr_i, d_i))

            pairs.sort(key=lambda x: x[0])
            used_tr: set[int] = set()
            used_det: set[int] = set()
            for _, tr_i, d_i in pairs:
                if tr_i in used_tr or d_i in used_det:
                    continue
                tr = active_tracks[tr_i]
                det = dets[d_i]
                dt = max(1, t - tr.last_frame)
                new_v = (det.center - tr.last_center) / float(dt)
                tr.velocity = 0.6 * tr.velocity + 0.4 * new_v
                tr.last_center = det.center.copy()
                tr.last_bbox = det.bbox.copy()
                tr.last_frame = t
                tr.frames[t] = det
                tr.sum_color_a += det.color_a
                tr.sum_color_b += det.color_b
                tr.sum_area += float((det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1]))
                used_tr.add(tr_i)
                used_det.add(d_i)

            for d_i, det in enumerate(dets):
                if d_i in used_det:
                    continue
                area = float((det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1]))
                active_tracks.append(
                    _Track(
                        track_id=next_tid,
                        frames={t: det},
                        last_frame=t,
                        last_bbox=det.bbox.copy(),
                        last_center=det.center.copy(),
                        velocity=np.zeros(2, dtype=np.float32),
                        sum_color_a=det.color_a,
                        sum_color_b=det.color_b,
                        sum_area=area,
                    )
                )
                next_tid += 1

        seg_tracks = finished_tracks + active_tracks
        total_tracks += len(seg_tracks)
        # 过滤极短噪声轨迹
        seg_tracks = [tr for tr in seg_tracks if tr.length >= 2 or (seg_end - seg_start) <= 3]
        if not seg_tracks:
            continue

        # 给每条轨迹打「拳手 A vs 拳手 B」归属分（短裤配色为主，面积与时长为辅）
        has_color_signal = any(tr.mean_color_a > 0.03 or tr.mean_color_b > 0.03 for tr in seg_tracks)
        seg_len = max(1, seg_end - seg_start)

        def _track_motion_score(tr: _Track) -> tuple[float, float]:
            """计算轨迹运动活跃度与居中度，惩罚站在围绳外一动不动的场边观众/教练。"""
            ts = sorted(tr.frames.keys())
            if len(ts) < 2:
                return 0.0, 0.5
            centers = np.stack([tr.frames[t].center for t in ts], axis=0)
            steps = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
            # 计算手腕活跃度（拳手手腕高频摆动，场边观众双手静止下垂）
            w_steps: list[float] = []
            for a_t, b_t in zip(ts[:-1], ts[1:]):
                fa, fb = tr.frames[a_t], tr.frames[b_t]
                for wi in (HALPE_L_WRIST, HALPE_R_WRIST):
                    if fa.score[wi] >= 0.25 and fb.score[wi] >= 0.25:
                        w_steps.append(float(np.linalg.norm(fb.kpt[wi] - fa.kpt[wi])))
            mean_c_step = float(np.mean(steps)) if steps.size else 0.0
            mean_w_step = float(np.mean(w_steps)) if w_steps else mean_c_step
            span_x = float(np.max(centers[:, 0]) - np.min(centers[:, 0])) / max(1.0, float(frame_width))
            mean_x_norm = float(np.mean(centers[:, 0])) / max(1.0, float(frame_width))
            # 边缘静止观众判定：靠画面边缘（<18% 或 >82%）且几乎不动
            edge_dist = min(mean_x_norm, 1.0 - mean_x_norm)
            is_static = mean_w_step < 3.2 and mean_c_step < 1.8 and span_x < 0.035
            motion_bonus = min(0.85, 0.06 * mean_w_step + 2.5 * span_x)
            if is_static and tr.length >= 12:
                motion_bonus -= 1.4 if edge_dist < 0.24 else 0.75
            elif edge_dist < 0.14:
                motion_bonus -= 0.45
            return motion_bonus, mean_x_norm

        def _slot_score(tr: _Track, slot: int) -> float:
            dur_w = min(1.0, tr.length / max(5.0, 0.35 * seg_len))
            area_w = min(1.0, tr.mean_area / max(1.0, 0.16 * frame_width * frame_height))
            motion_w, mean_x_norm = _track_motion_score(tr)
            if has_color_signal:
                own = tr.mean_color_a if slot == 0 else tr.mean_color_b
                other = tr.mean_color_b if slot == 0 else tr.mean_color_a
                color_term = 2.4 * own - 1.1 * other
            else:
                color_term = 0.0
                # 无颜色线索时，借助上一段末帧位置保持左右一致
                if slot in prev_last_centers:
                    first_t = min(tr.frames.keys())
                    d = float(np.linalg.norm(tr.frames[first_t].center - prev_last_centers[slot]))
                    color_term = max(0.0, 1.0 - d / max(1.0, 0.5 * frame_width))
                else:
                    # 默认左槽为 A，右槽为 B
                    color_term = (1.0 - mean_x_norm) if slot == 0 else mean_x_norm
            return color_term + 0.55 * dur_w + 0.45 * area_w + motion_w

        # 按帧贪心拼装 A/B 两条非重叠槽位（允许长段内因遮挡断裂的多条同色轨迹接续）
        occupied: list[set[int]] = [set(), set()]
        # 先把所有轨迹按 max(score_A, score_B) 排序，逐条分配给更匹配的槽位
        scored_tracks: list[tuple[float, int, _Track]] = []
        for tr in seg_tracks:
            sa = _slot_score(tr, 0)
            sb = _slot_score(tr, 1)
            pref = 0 if sa >= sb else 1
            scored_tracks.append((max(sa, sb), pref, tr))
        scored_tracks.sort(key=lambda x: x[0], reverse=True)

        for _, pref, tr in scored_tracks:
            tr_frames = set(tr.frames.keys())
            chosen: int | None = None
            for cand_slot in (pref, 1 - pref):
                overlap = len(tr_frames & occupied[cand_slot])
                if overlap <= max(1, int(0.15 * len(tr_frames))):
                    # 若另一槽未占用且当前候选是次选，确保不是把明显的 A 塞给 B（当颜色强反对时）
                    if cand_slot != pref and has_color_signal:
                        own = tr.mean_color_a if cand_slot == 0 else tr.mean_color_b
                        other = tr.mean_color_b if cand_slot == 0 else tr.mean_color_a
                        if other > own + 0.18:
                            continue
                    chosen = cand_slot
                    break
            if chosen is None:
                continue
            for t_idx, fd in tr.frames.items():
                if t_idx in occupied[chosen]:
                    continue
                poses[t_idx, chosen, :, :2] = fd.kpt
                poses[t_idx, chosen, :, 2] = fd.score
                bboxes[t_idx, chosen] = fd.bbox
                occupied[chosen].add(t_idx)

        for slot in (0, 1):
            if occupied[slot]:
                last_t = max(occupied[slot])
                sh_l = poses[last_t, slot, HALPE_L_SHOULDER]
                sh_r = poses[last_t, slot, HALPE_R_SHOULDER]
                if sh_l[2] >= 0.2 and sh_r[2] >= 0.2:
                    prev_last_centers[slot] = 0.5 * (sh_l[:2] + sh_r[:2])
                else:
                    bb = bboxes[last_t, slot]
                    prev_last_centers[slot] = np.array(
                        [0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])], dtype=np.float32
                    )

    cov_a = float(np.mean(poses[:, 0, HALPE_L_SHOULDER, 2] > 0.15))
    cov_b = float(np.mean(poses[:, 1, HALPE_L_SHOULDER, 2] > 0.15))
    return poses, bboxes, {
        "boxer_A_coverage": round(cov_a, 4),
        "boxer_B_coverage": round(cov_b, 4),
        "num_tracks": float(total_tracks),
    }
