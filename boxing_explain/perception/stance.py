"""M3：站架（Orthodox / Southpaw）与前后手角色解算器。

核心原则：刺拳 = 前手直线拳，不是“左手”。必须先依据双脚（Halpe-26 脚踝/脚尖）与肩线
在「指向对手方向」上的投影确定站架，再把解剖学 left/right 映射为 lead/rear。
纯 NumPy 实现，可 100% 离线单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from ..schemas import StanceSpan
from .pose import (
    HALPE_L_ANKLE,
    HALPE_L_BIG_TOE,
    HALPE_L_HEEL,
    HALPE_L_HIP,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_NOSE,
    HALPE_R_ANKLE,
    HALPE_R_BIG_TOE,
    HALPE_R_HEEL,
    HALPE_R_HIP,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
)

StanceLabel = Literal["orthodox", "southpaw", "unknown"]
LeadHandLabel = Literal["left", "right", "unknown"]


@dataclass(frozen=True)
class StanceTimelineResult:
    spans: list[StanceSpan]
    per_frame_stance: dict[str, list[StanceLabel]]
    per_frame_lead_hand: dict[str, list[LeadHandLabel]]


def _body_center(kpt: np.ndarray, min_score: float = 0.25) -> np.ndarray | None:
    pts: list[np.ndarray] = []
    for idx in (HALPE_L_SHOULDER, HALPE_R_SHOULDER, HALPE_L_HIP, HALPE_R_HIP):
        if kpt[idx, 2] >= min_score:
            pts.append(kpt[idx, :2])
    if len(pts) < 2:
        return None
    return np.mean(np.stack(pts, axis=0), axis=0)


def _foot_point(kpt: np.ndarray, side: Literal["left", "right"], min_score: float = 0.25) -> np.ndarray | None:
    idxs = (
        (HALPE_L_BIG_TOE, HALPE_L_ANKLE, HALPE_L_HEEL)
        if side == "left"
        else (HALPE_R_BIG_TOE, HALPE_R_ANKLE, HALPE_R_HEEL)
    )
    pts = [kpt[i, :2] for i in idxs if kpt[i, 2] >= min_score]
    if not pts:
        return None
    return np.mean(np.stack(pts, axis=0), axis=0)


def _frame_stance_vote(
    self_kpt: np.ndarray,
    opp_kpt: np.ndarray,
    *,
    min_score: float = 0.28,
) -> tuple[float, float]:
    """返回单帧站架投票值 (score, weight)。

    score > 0 表示 orthodox（左脚/左肩更靠近对手），score < 0 表示 southpaw（右脚/右肩更靠近对手）。
    """

    c_self = _body_center(self_kpt, min_score=min_score)
    c_opp = _body_center(opp_kpt, min_score=min_score)
    if c_self is None or c_opp is None:
        return 0.0, 0.0
    fwd = c_opp - c_self
    dist = float(np.linalg.norm(fwd))
    if dist < 12.0:
        return 0.0, 0.0
    fwd_u = fwd / dist

    # 自检朝向：如果双拳手腕均值明显落在“背离对手”的一侧（例如场边观众短暂抢槽导致 opp 跑到背后），
    # 改用本人双拳朝向校正 fwd_u，防止正架/反架瞬间整体反转。
    wr_pts = [self_kpt[i, :2] for i in (HALPE_L_WRIST, HALPE_R_WRIST) if self_kpt[i, 2] >= min_score]
    if wr_pts and self_kpt[HALPE_L_SHOULDER, 2] >= min_score and self_kpt[HALPE_R_SHOULDER, 2] >= min_score:
        sh_mid = 0.5 * (self_kpt[HALPE_L_SHOULDER, :2] + self_kpt[HALPE_R_SHOULDER, :2])
        sh_w = max(20.0, float(np.linalg.norm(self_kpt[HALPE_L_SHOULDER, :2] - self_kpt[HALPE_R_SHOULDER, :2])))
        w_vec = np.mean(wr_pts, axis=0) - sh_mid
        w_proj = float(np.dot(w_vec, fwd_u))
        if w_proj < -0.45 * sh_w and float(np.linalg.norm(w_vec)) > 0.45 * sh_w:
            fwd_u = -fwd_u

    votes = 0.0
    weights = 0.0

    # 1) 双脚投影（权重大，最可靠）
    lf = _foot_point(self_kpt, "left", min_score=min_score)
    rf = _foot_point(self_kpt, "right", min_score=min_score)
    if lf is not None and rf is not None:
        foot_sep = float(np.linalg.norm(lf - rf))
        if foot_sep > 6.0:
            diff_proj = float(np.dot(lf - rf, fwd_u)) / max(foot_sep, 20.0)
            votes += 2.2 * diff_proj
            weights += 2.2

    # 2) 双肩投影（辅助，出拳瞬间会转动，权重低于脚部）
    if self_kpt[HALPE_L_SHOULDER, 2] >= min_score and self_kpt[HALPE_R_SHOULDER, 2] >= min_score:
        ls = self_kpt[HALPE_L_SHOULDER, :2]
        rs = self_kpt[HALPE_R_SHOULDER, :2]
        sh_w = float(np.linalg.norm(ls - rs))
        if sh_w > 6.0:
            diff_sh = float(np.dot(ls - rs, fwd_u)) / max(sh_w, 20.0)
            votes += 1.0 * diff_sh
            weights += 1.0

    if weights <= 0.0:
        return 0.0, 0.0
    return votes / weights, weights


def resolve_stance_timeline(
    poses: np.ndarray,
    *,
    fps: float,
    start_ms: int = 0,
    priors: dict[str, Literal["orthodox", "southpaw", "switch", "unknown"]] | None = None,
    window_sec: float = 2.6,
    min_span_ms: int = 1800,
) -> StanceTimelineResult:
    """从 [T, 2, 26, 3] 姿态序列解算两位拳手的站架时间段与逐帧前手映射。"""

    arr = np.asarray(poses, dtype=np.float32)
    t_len = arr.shape[0] if arr.ndim == 4 else 0
    priors = priors or {}
    actor_names: tuple[Literal["boxer_A", "boxer_B"], ...] = ("boxer_A", "boxer_B")

    per_frame_stance: dict[str, list[StanceLabel]] = {a: [] for a in actor_names}
    per_frame_lead: dict[str, list[LeadHandLabel]] = {a: [] for a in actor_names}
    spans: list[StanceSpan] = []

    if t_len == 0:
        return StanceTimelineResult(spans=spans, per_frame_stance=per_frame_stance, per_frame_lead_hand=per_frame_lead)

    half_win = max(3, int(round(0.5 * window_sec * max(1.0, fps))))
    frame_ms = 1000.0 / max(1.0, float(fps))

    for slot, actor in enumerate(actor_names):
        opp_slot = 1 - slot
        prior = priors.get(actor, "unknown")
        prior_bias = 0.0
        if prior == "orthodox":
            prior_bias = 0.45
        elif prior == "southpaw":
            prior_bias = -0.45

        raw_votes = np.zeros(t_len, dtype=np.float32)
        raw_weights = np.zeros(t_len, dtype=np.float32)
        for t in range(t_len):
            v, w = _frame_stance_vote(arr[t, slot], arr[t, opp_slot])
            raw_votes[t] = v
            raw_weights[t] = w

        labels: list[StanceLabel] = []
        confs: list[float] = []
        for t in range(t_len):
            lo = max(0, t - half_win)
            hi = min(t_len, t + half_win + 1)
            w_slice = raw_weights[lo:hi]
            v_slice = raw_votes[lo:hi]
            w_sum = float(np.sum(w_slice))
            if w_sum > 0.5:
                mean_v = float(np.sum(v_slice * w_slice) / w_sum)
                # 已知固定站架（非 switch）时，需持续明确反向证据才判定换架；
                # 既防止单帧抖动，也能检出真正持续 >= 1.8s 的换架前压（如黑金小哥 Q6）
                if prior == "orthodox":
                    if mean_v <= -0.34 and w_sum >= 18.0:
                        lbl = "southpaw"
                        conf = min(0.92, abs(mean_v) + 0.30)
                    else:
                        lbl = "orthodox"
                        conf = min(0.96, max(0.65, 0.72 + 0.24 * max(0.0, mean_v)))
                elif prior == "southpaw":
                    if mean_v >= 0.34 and w_sum >= 18.0:
                        lbl = "orthodox"
                        conf = min(0.92, abs(mean_v) + 0.30)
                    else:
                        lbl = "southpaw"
                        conf = min(0.96, max(0.65, 0.72 + 0.24 * max(0.0, -mean_v)))
                else:
                    if mean_v >= 0.14:
                        lbl = "orthodox"
                    elif mean_v <= -0.14:
                        lbl = "southpaw"
                    else:
                        lbl = "unknown"
                    conf = min(0.96, max(0.35, min(1.0, abs(mean_v) * 1.4 + 0.25)))
            else:
                if prior in ("orthodox", "southpaw"):
                    lbl = prior
                    conf = 0.72
                else:
                    lbl = "unknown"
                    conf = 0.0
            labels.append(lbl)
            confs.append(conf)

        # 合并连续段，并吸收极短抖动段（< min_span_ms）
        raw_runs: list[list] = []  # [s_idx, e_idx, label, conf_sum, count]
        for t, (lbl, cf) in enumerate(zip(labels, confs)):
            if raw_runs and raw_runs[-1][2] == lbl:
                raw_runs[-1][1] = t
                raw_runs[-1][3] += cf
                raw_runs[-1][4] += 1
            else:
                raw_runs.append([t, t, lbl, cf, 1])

        merged: list[list] = []
        for run in raw_runs:
            dur_ms = int(round((run[1] - run[0] + 1) * frame_ms))
            if merged and run[2] == merged[-1][2]:
                merged[-1][1] = run[1]
                merged[-1][3] += run[3]
                merged[-1][4] += run[4]
            elif merged and dur_ms < min_span_ms and run[2] != merged[-1][2]:
                merged[-1][1] = run[1]
                merged[-1][3] += run[3]
                merged[-1][4] += run[4]
            else:
                merged.append(run)
        # 吸收完短抖动后再合并一次相邻同标签段
        compact: list[list] = []
        for run in merged:
            if compact and compact[-1][2] == run[2]:
                compact[-1][1] = run[1]
                compact[-1][3] += run[3]
                compact[-1][4] += run[4]
            else:
                compact.append(run)
        merged = compact

        # 回写平滑后的逐帧标签
        final_labels: list[StanceLabel] = ["unknown"] * t_len
        for s_idx, e_idx, lbl, cf_sum, cnt in merged:
            for t in range(s_idx, e_idx + 1):
                final_labels[t] = lbl
            spans.append(
                StanceSpan(
                    actor=actor,
                    start_ms=int(round(start_ms + s_idx * frame_ms)),
                    end_ms=int(round(start_ms + (e_idx + 1) * frame_ms)),
                    stance=lbl,
                    confidence=round(float(cf_sum / max(1, cnt)), 3),
                )
            )

        per_frame_stance[actor] = final_labels
        per_frame_lead[actor] = [
            "left" if s == "orthodox" else ("right" if s == "southpaw" else "unknown")
            for s in final_labels
        ]

    return StanceTimelineResult(
        spans=spans,
        per_frame_stance=per_frame_stance,
        per_frame_lead_hand=per_frame_lead,
    )


def map_hand_role(
    hand_side: Literal["left", "right"],
    lead_hand: LeadHandLabel,
) -> Literal["lead", "rear", "unknown"]:
    if lead_hand == "unknown":
        return "unknown"
    return "lead" if hand_side == lead_hand else "rear"
