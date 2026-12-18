"""M2：逐帧 Halpe-26 姿态提取、One-Euro 平滑与背身左右互换纠错。

纯几何平滑、关键点标准化与背身纠错仅依赖 NumPy；
rtmlib + onnxruntime + cv2 为可选推理后端（惰性导入）。
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# Halpe-26 关键点索引（0..16 与 COCO-17 完全一致，20..25 为脚尖/脚跟，专供站架解算）
NUM_HALPE_KPTS = 26
HALPE_NOSE = 0
HALPE_L_EYE, HALPE_R_EYE = 1, 2
HALPE_L_EAR, HALPE_R_EAR = 3, 4
HALPE_L_SHOULDER, HALPE_R_SHOULDER = 5, 6
HALPE_L_ELBOW, HALPE_R_ELBOW = 7, 8
HALPE_L_WRIST, HALPE_R_WRIST = 9, 10
HALPE_L_HIP, HALPE_R_HIP = 11, 12
HALPE_L_KNEE, HALPE_R_KNEE = 13, 14
HALPE_L_ANKLE, HALPE_R_ANKLE = 15, 16
HALPE_HEAD, HALPE_NECK, HALPE_HIP_MID = 17, 18, 19
HALPE_L_BIG_TOE, HALPE_R_BIG_TOE = 20, 21
HALPE_L_SMALL_TOE, HALPE_R_SMALL_TOE = 22, 23
HALPE_L_HEEL, HALPE_R_HEEL = 24, 25

# 左右对称关键点配对（用于纠错）
LR_PAIRS: tuple[tuple[int, int], ...] = (
    (HALPE_L_EYE, HALPE_R_EYE),
    (HALPE_L_EAR, HALPE_R_EAR),
    (HALPE_L_SHOULDER, HALPE_R_SHOULDER),
    (HALPE_L_ELBOW, HALPE_R_ELBOW),
    (HALPE_L_WRIST, HALPE_R_WRIST),
    (HALPE_L_HIP, HALPE_R_HIP),
    (HALPE_L_KNEE, HALPE_R_KNEE),
    (HALPE_L_ANKLE, HALPE_R_ANKLE),
    (HALPE_L_BIG_TOE, HALPE_R_BIG_TOE),
    (HALPE_L_SMALL_TOE, HALPE_R_SMALL_TOE),
    (HALPE_L_HEEL, HALPE_R_HEEL),
)

ARM_LR_PAIRS: tuple[tuple[int, int], ...] = (
    (HALPE_L_SHOULDER, HALPE_R_SHOULDER),
    (HALPE_L_ELBOW, HALPE_R_ELBOW),
    (HALPE_L_WRIST, HALPE_R_WRIST),
)


def pose_backend_available() -> bool:
    """探测本机 Python 环境是否可用 rtmlib + onnxruntime + cv2。"""

    try:
        import cv2  # noqa: F401
        import onnxruntime  # noqa: F401
        import rtmlib  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def pad_to_halpe26(kpts: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将任意 (N, K, 2) / (N, K) 关键点安全对齐为 (N, 26, 2) / (N, 26)。"""

    kpts_arr = np.asarray(kpts, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    if kpts_arr.ndim != 3 or kpts_arr.shape[0] == 0:
        return np.zeros((0, NUM_HALPE_KPTS, 2), dtype=np.float32), np.zeros((0, NUM_HALPE_KPTS), dtype=np.float32)
    n, k = kpts_arr.shape[0], kpts_arr.shape[1]
    if k >= NUM_HALPE_KPTS:
        return kpts_arr[:, :NUM_HALPE_KPTS, :], scores_arr[:, :NUM_HALPE_KPTS]
    out_k = np.zeros((n, NUM_HALPE_KPTS, 2), dtype=np.float32)
    out_s = np.zeros((n, NUM_HALPE_KPTS), dtype=np.float32)
    out_k[:, :k, :] = kpts_arr
    out_s[:, :k] = scores_arr
    return out_k, out_s


def detect_active_pillarbox_x(frame: np.ndarray, dark_thresh: float = 16.0) -> tuple[int, int]:
    """检测 4:3 老录像在 16:9 画布中的左右黑边，返回有效区域 [x_min, x_max)。"""

    if frame.ndim < 2 or frame.shape[1] < 64:
        return 0, int(frame.shape[1]) if frame.ndim >= 2 else 0
    h, w = frame.shape[:2]
    gray = frame.mean(axis=2) if frame.ndim == 3 else frame.astype(np.float32)
    col_mean = gray[h // 8 : h - h // 8, :].mean(axis=0)
    non_dark = np.where(col_mean > dark_thresh)[0]
    if non_dark.size < w // 4:
        return 0, w
    x0 = int(non_dark[0])
    x1 = int(non_dark[-1]) + 1
    # 只有左右两边都明显有黑边（各 >= 4% 宽）才认为存在 pillarbox
    if x0 >= int(0.04 * w) and (w - x1) >= int(0.04 * w):
        return x0, x1
    return 0, w


def smooth_poses_one_euro(
    poses: np.ndarray,
    fps: float,
    *,
    min_cutoff: float = 2.2,
    beta: float = 0.015,
    d_cutoff: float = 1.0,
    min_score: float = 0.25,
    scene_cuts: Sequence[int] = (),
) -> np.ndarray:
    """对 [T, P, K, 3] 姿态序列做 One-Euro 滤波（保快速出拳边沿，压低静止抖动）。"""

    arr = np.asarray(poses, dtype=np.float32).copy()
    if arr.ndim != 4 or arr.shape[0] < 2:
        return arr

    t_len, n_p, n_k, _ = arr.shape
    dt = 1.0 / max(1.0, float(fps))
    cut_set = set(int(c) for c in scene_cuts)

    def _alpha(cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / dt)

    alpha_d = _alpha(d_cutoff)
    for p in range(n_p):
        for k in range(n_k):
            x_prev: np.ndarray | None = None
            dx_prev = np.zeros(2, dtype=np.float32)
            for t in range(t_len):
                sc = float(arr[t, p, k, 2])
                if t in cut_set or sc < min_score:
                    if t in cut_set or sc < 0.05:
                        x_prev = None
                        dx_prev = np.zeros(2, dtype=np.float32)
                    continue
                x = arr[t, p, k, :2]
                if x_prev is None:
                    x_prev = x.copy()
                    dx_prev = np.zeros(2, dtype=np.float32)
                    continue
                dx = (x - x_prev) / dt
                dx_hat = alpha_d * dx + (1.0 - alpha_d) * dx_prev
                speed = float(np.linalg.norm(dx_hat))
                cutoff = min_cutoff + beta * speed
                a = _alpha(cutoff)
                x_hat = a * x + (1.0 - a) * x_prev
                arr[t, p, k, :2] = x_hat
                x_prev = x_hat
                dx_prev = dx_hat
    return arr


def fix_temporal_lr_swaps(
    poses: np.ndarray,
    *,
    min_score: float = 0.28,
    swap_margin: float = 0.65,
    scene_cuts: Sequence[int] = (),
) -> tuple[np.ndarray, int]:
    """检测并纠正背身/遮挡瞬间发生的单帧上肢左右关键点互换。

    比较当前帧 (L, R) 上肢点相对上一有效帧的“正常距离”与“互换距离”；
    若互换后距离显著更小（< swap_margin * 正常距离）且肩线翻转，则把上肢左右点换回。
    返回 (纠错后 poses, 纠错帧数)。
    """

    arr = np.asarray(poses, dtype=np.float32).copy()
    if arr.ndim != 4 or arr.shape[0] < 2:
        return arr, 0

    cut_set = set(int(c) for c in scene_cuts)
    swapped_count = 0
    t_len, n_p, _, _ = arr.shape

    for p in range(n_p):
        prev_valid: np.ndarray | None = None
        for t in range(t_len):
            if t in cut_set:
                prev_valid = None
                continue
            cur = arr[t, p]
            if (
                cur[HALPE_L_SHOULDER, 2] < min_score
                or cur[HALPE_R_SHOULDER, 2] < min_score
            ):
                continue
            if prev_valid is None:
                prev_valid = cur.copy()
                continue

            # 统计上一帧和当前帧同时有效的上肢对称点
            direct_dists: list[float] = []
            swapped_dists: list[float] = []
            for li, ri in ARM_LR_PAIRS:
                if (
                    cur[li, 2] >= min_score
                    and cur[ri, 2] >= min_score
                    and prev_valid[li, 2] >= min_score
                    and prev_valid[ri, 2] >= min_score
                ):
                    d_direct = float(
                        np.linalg.norm(cur[li, :2] - prev_valid[li, :2])
                        + np.linalg.norm(cur[ri, :2] - prev_valid[ri, :2])
                    )
                    d_swap = float(
                        np.linalg.norm(cur[li, :2] - prev_valid[ri, :2])
                        + np.linalg.norm(cur[ri, :2] - prev_valid[li, :2])
                    )
                    direct_dists.append(d_direct)
                    swapped_dists.append(d_swap)

            if direct_dists:
                mean_direct = float(np.mean(direct_dists))
                mean_swap = float(np.mean(swapped_dists))
                sh_w = float(
                    np.linalg.norm(prev_valid[HALPE_L_SHOULDER, :2] - prev_valid[HALPE_R_SHOULDER, :2])
                )
                # 仅在确实发生明显位移跳变（> 0.35 肩宽）且互换显著更合理时纠正
                if mean_direct > max(12.0, 0.35 * sh_w) and mean_swap < swap_margin * mean_direct:
                    for li, ri in ARM_LR_PAIRS:
                        tmp = cur[li].copy()
                        cur[li] = cur[ri]
                        cur[ri] = tmp
                    arr[t, p] = cur
                    swapped_count += 1
            prev_valid = arr[t, p].copy()

    return arr, swapped_count


class HalpePoseExtractor:
    """rtmlib BodyWithFeet（Halpe-26）惰性推理包装器。

    针对拳击近身重叠与 4:3 历史录像做了两项工程优化：
    1. 放宽检测器 `nms_thr=0.65` / `score_thr=0.30`，减少贴身缠抱漏检；
    2. 推理前自动裁去左右黑边（pillarbox），推理后把 x 坐标平移回原画坐标系。
    """

    def __init__(
        self,
        *,
        mode: str = "balanced",
        device: str = "cpu",
        det_score_thr: float = 0.30,
        det_nms_thr: float = 0.65,
    ) -> None:
        from rtmlib import BodyWithFeet

        self.mode = mode
        self.device = device
        self.model_tag = f"rtmpose-halpe26-{mode}@{device}"
        self._model = BodyWithFeet(mode=mode, backend="onnxruntime", device=device)
        if hasattr(self._model, "det_model"):
            self._model.det_model.score_thr = float(det_score_thr)
            self._model.det_model.nms_thr = float(det_nms_thr)

    def infer(
        self,
        frame_bgr: np.ndarray,
        *,
        active_x: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (bboxes[N,4], kpts[N,26,2], scores[N,26])（均为原画像素坐标）。"""

        h, w = frame_bgr.shape[:2]
        x0, x1 = active_x if active_x is not None else (0, w)
        x0 = max(0, min(w - 1, int(x0)))
        x1 = max(x0 + 1, min(w, int(x1)))
        roi = frame_bgr[:, x0:x1] if (x0 > 0 or x1 < w) else frame_bgr

        bboxes = self._model.det_model(roi)
        if bboxes is None or len(bboxes) == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0, NUM_HALPE_KPTS, 2), dtype=np.float32),
                np.zeros((0, NUM_HALPE_KPTS), dtype=np.float32),
            )
        bboxes_arr = np.asarray(bboxes, dtype=np.float32)
        if bboxes_arr.ndim == 1:
            bboxes_arr = bboxes_arr[None, :]
        kpts, scores = self._model.pose_model(roi, bboxes=bboxes_arr)
        kpts_p, scores_p = pad_to_halpe26(kpts, scores)
        if x0 > 0:
            bboxes_arr = bboxes_arr.copy()
            bboxes_arr[:, [0, 2]] += float(x0)
            kpts_p = kpts_p.copy()
            kpts_p[:, :, 0] += float(x0)
        return bboxes_arr[:, :4], kpts_p, scores_p
