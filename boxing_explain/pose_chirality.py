"""轻量 2D 姿态手性解算器（方案 B2：COCO-17 关键点 + 躯干归一化双腕位移）。

设计边界：
- 纯几何核心 `estimate_beat_hand_from_poses()` 只依赖 NumPy，可 100% 离线单元测试；
- `rtmlib` / `onnxruntime` 为可选依赖，未安装时 `pose_backend_available()` 返回 False，
  上游 `fact_extractor` 自动平滑回退为 `dominant_hand="unknown"`，不阻塞离线流水线。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

# COCO-17 关键点索引
_NOSE = 0
_L_EYE, _R_EYE = 1, 2
_L_EAR, _R_EAR = 3, 4
_L_SHOULDER, _R_SHOULDER = 5, 6
_L_ELBOW, _R_ELBOW = 7, 8
_L_WRIST, _R_WRIST = 9, 10
_L_HIP, _R_HIP = 11, 12

HandDominance = Literal["left", "right", "unknown"]


@dataclass(frozen=True)
class BeatPoseHandEstimate:
    dominant_hand: HandDominance
    hand_displacement_ratio: float | None
    left_activity: float
    right_activity: float
    tracked_persons: int


def pose_backend_available() -> bool:
    """探测本机 Python 环境是否可用 rtmlib + onnxruntime。"""
    try:
        import onnxruntime  # noqa: F401
        import rtmlib  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def _valid_ring_persons(
    kpts: np.ndarray,
    scores: np.ndarray,
    *,
    frame_width: int,
    frame_height: int,
    min_score: float = 0.30,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """过滤背景观众小人，返回 (kpt[17,2], score[17], torso_center[2]) 列表。"""
    if kpts.ndim != 3 or kpts.shape[0] == 0 or kpts.shape[1] < 13:
        return []
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for p_idx in range(kpts.shape[0]):
        kp = np.asarray(kpts[p_idx], dtype=np.float32)
        sc = np.asarray(scores[p_idx], dtype=np.float32)
        if sc[_L_SHOULDER] < min_score or sc[_R_SHOULDER] < min_score:
            continue
        upper_scores = sc[[_L_SHOULDER, _R_SHOULDER, _L_ELBOW, _R_ELBOW, _L_WRIST, _R_WRIST]]
        if float(np.mean(upper_scores)) < min_score:
            continue
        vis = kp[sc >= min_score]
        if vis.shape[0] < 5:
            continue
        span_h = float(np.max(vis[:, 1]) - np.min(vis[:, 1]))
        if span_h < 0.18 * frame_height:
            continue
        sh_mid = 0.5 * (kp[_L_SHOULDER] + kp[_R_SHOULDER])
        if not (0.05 * frame_width <= float(sh_mid[0]) <= 0.95 * frame_width):
            continue
        out.append((kp, sc, sh_mid))
    return out


def _torso_scale(kp: np.ndarray, sc: np.ndarray) -> float:
    sh_w = float(np.linalg.norm(kp[_L_SHOULDER] - kp[_R_SHOULDER]))
    sh_mid = 0.5 * (kp[_L_SHOULDER] + kp[_R_SHOULDER])
    torso_h = 0.0
    if sc[_L_HIP] >= 0.25 and sc[_R_HIP] >= 0.25:
        hip_mid = 0.5 * (kp[_L_HIP] + kp[_R_HIP])
        torso_h = float(np.linalg.norm(sh_mid - hip_mid))
    return max(sh_w, torso_h * 0.55, 18.0)


def _head_center(kp: np.ndarray, sc: np.ndarray) -> np.ndarray:
    head_pts = [kp[i] for i in (_NOSE, _L_EYE, _R_EYE, _L_EAR, _R_EAR) if sc[i] >= 0.25]
    if head_pts:
        return np.mean(np.stack(head_pts, axis=0), axis=0)
    sh_mid = 0.5 * (kp[_L_SHOULDER] + kp[_R_SHOULDER])
    scale = _torso_scale(kp, sc)
    return sh_mid + np.array([0.0, -0.45 * scale], dtype=np.float32)


def _track_hand_activity(
    track: list[tuple[np.ndarray, np.ndarray]],
    *,
    wrist_idx: int,
    shoulder_idx: int,
    min_wrist_score: float = 0.35,
) -> float:
    """计算单条拳手轨迹在出拳平面（腰线以上）的水平前伸活跃度。

    仅统计手腕位于腰线以上（wrist_y <= shoulder_y + 0.85 * scale）的水平伸展，
    自然排除裁判垂臂、背景观众以及拉回腰际蓄力的非出拳手。
    """
    horiz_exts: list[float] = []
    rel_wrists: list[np.ndarray] = []

    for kp, sc in track:
        if sc[wrist_idx] < min_wrist_score or sc[shoulder_idx] < 0.35:
            continue
        scale = _torso_scale(kp, sc)
        sh_mid = 0.5 * (kp[_L_SHOULDER] + kp[_R_SHOULDER])
        wrist = kp[wrist_idx]
        shoulder = kp[shoulder_idx]
        # 垂在腰线以下的手腕不计入出拳前伸
        if float(wrist[1] - shoulder[1]) > 0.85 * scale:
            horiz_exts.append(0.0)
        else:
            horiz_exts.append(abs(float(wrist[0] - shoulder[0])) / scale)
        rel_wrists.append((wrist - sh_mid) / scale)

    if len(horiz_exts) < 3:
        return 0.0

    h_arr = np.asarray(horiz_exts, dtype=np.float32)
    h_peak = float(np.percentile(h_arr, 95))
    h_amp = float(h_peak - np.percentile(h_arr, 10))
    steps = [
        min(1.5, float(np.linalg.norm(rel_wrists[i] - rel_wrists[i - 1])))
        for i in range(1, len(rel_wrists))
    ]
    mean_step = float(np.mean(steps)) if steps else 0.0
    return 0.50 * h_peak + 0.35 * h_amp + 0.15 * (mean_step * 2.0)


def estimate_beat_hand_from_poses(
    frame_poses: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    frame_width: int,
    frame_height: int,
    min_activity: float = 0.26,
    min_ratio: float = 1.40,
) -> BeatPoseHandEstimate:
    """从单拍逐帧 COCO-17 关键点序列解算主导发力手（left / right / unknown）。"""
    if len(frame_poses) < 3:
        return BeatPoseHandEstimate("unknown", None, 0.0, 0.0, 0)

    # 简单贪心跨帧躯干中心关联，防止 0.4–1.0s 短拍内左右拳手 ID 串台
    tracks: list[list[tuple[np.ndarray, np.ndarray]]] = []
    last_centers: list[np.ndarray] = []
    max_match_dist = max(48.0, 0.18 * frame_width)

    for kpts, scores in frame_poses:
        persons = _valid_ring_persons(
            kpts, scores, frame_width=frame_width, frame_height=frame_height
        )
        used_tracks: set[int] = set()
        for kp, sc, center in persons:
            best_t = -1
            best_d = max_match_dist
            for t_idx, prev_c in enumerate(last_centers):
                if t_idx in used_tracks:
                    continue
                d = float(np.linalg.norm(center - prev_c))
                if d < best_d:
                    best_d = d
                    best_t = t_idx
            if best_t >= 0:
                tracks[best_t].append((kp, sc))
                last_centers[best_t] = center
                used_tracks.add(best_t)
            else:
                tracks.append([(kp, sc)])
                last_centers.append(center)
                used_tracks.add(len(tracks) - 1)

    valid_tracks = [tr for tr in tracks if len(tr) >= 3]
    if not valid_tracks:
        return BeatPoseHandEstimate("unknown", None, 0.0, 0.0, 0)

    best_left = 0.0
    best_right = 0.0
    best_peak = -1.0
    for tr in valid_tracks:
        act_l = _track_hand_activity(tr, wrist_idx=_L_WRIST, shoulder_idx=_L_SHOULDER)
        act_r = _track_hand_activity(tr, wrist_idx=_R_WRIST, shoulder_idx=_R_SHOULDER)
        peak = max(act_l, act_r)
        if peak > best_peak:
            best_peak = peak
            best_left = act_l
            best_right = act_r

    hi = max(best_left, best_right)
    lo = min(best_left, best_right)
    ratio = round(hi / max(lo, 0.05), 3) if hi > 0 else None

    if hi >= min_activity and ratio is not None and ratio >= min_ratio:
        dom: HandDominance = "left" if best_left > best_right else "right"
        return BeatPoseHandEstimate(
            dominant_hand=dom,
            hand_displacement_ratio=ratio,
            left_activity=round(best_left, 4),
            right_activity=round(best_right, 4),
            tracked_persons=len(valid_tracks),
        )
    return BeatPoseHandEstimate(
        dominant_hand="unknown",
        hand_displacement_ratio=ratio,
        left_activity=round(best_left, 4),
        right_activity=round(best_right, 4),
        tracked_persons=len(valid_tracks),
    )


class PoseChiralityEstimator:
    """复用单个 rtmlib Body(ONNX Runtime) 会话对精讲片段做 2D 骨骼推理。"""

    def __init__(self, *, mode: str = "lightweight", device: str = "cpu") -> None:
        from rtmlib import Body

        self._body = Body(mode=mode, backend="onnxruntime", device=device)

    def infer_frame_rgb(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bgr = np.ascontiguousarray(frame_rgb[:, :, ::-1])
        kpts, scores = self._body(bgr)
        return np.asarray(kpts, dtype=np.float32), np.asarray(scores, dtype=np.float32)


def estimate_moment_beat_hands(
    frames_rgb: np.ndarray,
    beat_ranges: Sequence[tuple[int, int]],
    *,
    estimator: PoseChiralityEstimator | None = None,
) -> list[BeatPoseHandEstimate]:
    """对精讲片段中全部 beat 区间按需推理姿态（同一帧只推理一次），返回逐拍手性估计。"""
    if frames_rgb.ndim != 4 or frames_rgb.shape[0] == 0 or not beat_ranges:
        return [BeatPoseHandEstimate("unknown", None, 0.0, 0.0, 0) for _ in beat_ranges]

    est = estimator or PoseChiralityEstimator()
    n_frames, height, width, _ = frames_rgb.shape

    needed: set[int] = set()
    clamped_ranges: list[tuple[int, int]] = []
    for lo, hi in beat_ranges:
        c_lo = max(0, min(int(lo), n_frames - 1))
        c_hi = max(c_lo, min(int(hi), n_frames - 1))
        clamped_ranges.append((c_lo, c_hi))
        # 对超长拍均匀抽样至多 24 帧控制单拍耗时在 0.3s 内
        span = c_hi - c_lo + 1
        step = max(1, span // 24)
        for idx in range(c_lo, c_hi + 1, step):
            needed.add(idx)

    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for idx in sorted(needed):
        cache[idx] = est.infer_frame_rgb(frames_rgb[idx])

    results: list[BeatPoseHandEstimate] = []
    for c_lo, c_hi in clamped_ranges:
        seq = [cache[i] for i in sorted(k for k in cache if c_lo <= k <= c_hi)]
        results.append(
            estimate_beat_hand_from_poses(seq, frame_width=width, frame_height=height)
        )
    return results
