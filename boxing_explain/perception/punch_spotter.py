"""M4：基于 Halpe-26 关键点生物力学的出拳事件检测与规则分类器。

核心能力：
1. 逐拳手、逐手检测出拳窗口 [onset_ms, peak_ms, end_ms] 与满伸驻留时长 extension_dwell_ms；
2. 区分拳型：straight / hook / uppercut / overhand / unknown；
3. 区分前手家族子类：jab_flick（轻点刺）/ jab_power（重刺·前手直拳）/ jab_double（双刺）
   / post（伸臂顶架）/ paw（前手拍挡量距）/ feint（前手虚晃）；
4. 计算各维度独立置信度与可见度 visibility（clear / partial / poor），纯 NumPy 离线可单测。
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

from ..schemas import PunchEvent
from .pose import (
    HALPE_L_ANKLE,
    HALPE_L_BIG_TOE,
    HALPE_L_ELBOW,
    HALPE_L_HIP,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_NOSE,
    HALPE_R_ANKLE,
    HALPE_R_BIG_TOE,
    HALPE_R_ELBOW,
    HALPE_R_HIP,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
)
from .stance import LeadHandLabel, map_hand_role


def _torso_scale(kpt: np.ndarray, min_score: float = 0.25) -> float:
    sh_w = 0.0
    if kpt[HALPE_L_SHOULDER, 2] >= min_score and kpt[HALPE_R_SHOULDER, 2] >= min_score:
        sh_w = float(np.linalg.norm(kpt[HALPE_L_SHOULDER, :2] - kpt[HALPE_R_SHOULDER, :2]))
    torso_h = 0.0
    if (
        kpt[HALPE_L_SHOULDER, 2] >= min_score
        and kpt[HALPE_R_SHOULDER, 2] >= min_score
        and kpt[HALPE_L_HIP, 2] >= min_score
        and kpt[HALPE_R_HIP, 2] >= min_score
    ):
        sh_mid = 0.5 * (kpt[HALPE_L_SHOULDER, :2] + kpt[HALPE_R_SHOULDER, :2])
        hip_mid = 0.5 * (kpt[HALPE_L_HIP, :2] + kpt[HALPE_R_HIP, :2])
        torso_h = float(np.linalg.norm(sh_mid - hip_mid))
    return max(sh_w, 0.55 * torso_h, 24.0)


def _robust_scales(poses_p: np.ndarray, min_score: float = 0.30) -> tuple[float, float]:
    """估计单名拳手的稳健躯干尺度与臂长（像素）。"""

    torsos: list[float] = []
    arms: list[float] = []
    for t in range(poses_p.shape[0]):
        kp = poses_p[t]
        if kp[HALPE_L_SHOULDER, 2] >= min_score and kp[HALPE_R_SHOULDER, 2] >= min_score:
            torsos.append(_torso_scale(kp, min_score=min_score))
        for sh, el, wr in (
            (HALPE_L_SHOULDER, HALPE_L_ELBOW, HALPE_L_WRIST),
            (HALPE_R_SHOULDER, HALPE_R_ELBOW, HALPE_R_WRIST),
        ):
            if kp[sh, 2] >= min_score and kp[el, 2] >= min_score and kp[wr, 2] >= min_score:
                upper = float(np.linalg.norm(kp[el, :2] - kp[sh, :2]))
                fore = float(np.linalg.norm(kp[wr, :2] - kp[el, :2]))
                if upper > 6.0 and fore > 6.0:
                    arms.append(upper + fore)
    torso = float(np.median(torsos)) if torsos else 60.0
    arm = float(np.median(arms)) if arms else 1.75 * torso
    arm = max(1.25 * torso, min(2.45 * torso, arm))
    return torso, arm


def _elbow_angle_deg(sh: np.ndarray, el: np.ndarray, wr: np.ndarray) -> float:
    v1 = sh - el
    v2 = wr - el
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-4 or n2 < 1e-4:
        return 180.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def _forward_unit(self_kp: np.ndarray, opp_kp: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    s_pts = [
        self_kp[i, :2]
        for i in (HALPE_L_SHOULDER, HALPE_R_SHOULDER, HALPE_L_HIP, HALPE_R_HIP)
        if self_kp[i, 2] >= 0.25
    ]
    o_pts = [
        opp_kp[i, :2]
        for i in (HALPE_L_SHOULDER, HALPE_R_SHOULDER, HALPE_L_HIP, HALPE_R_HIP)
        if opp_kp[i, 2] >= 0.25
    ]
    fwd_u = fallback
    if len(s_pts) >= 2 and len(o_pts) >= 2:
        vec = np.mean(o_pts, axis=0) - np.mean(s_pts, axis=0)
        n = float(np.linalg.norm(vec))
        if n > 10.0:
            fwd_u = (vec / n).astype(np.float32)

    # 自检朝向：当场边观众/裁判短暂抢槽落在本方身后时，若双拳手腕均值明显朝反方向伸出，
    # 自动翻转 fwd_u，防止前向行程变负、直拳被误判成 hook/unknown
    wr_pts = [self_kp[i, :2] for i in (HALPE_L_WRIST, HALPE_R_WRIST) if self_kp[i, 2] >= 0.25]
    if wr_pts and self_kp[HALPE_L_SHOULDER, 2] >= 0.25 and self_kp[HALPE_R_SHOULDER, 2] >= 0.25:
        sh_mid = 0.5 * (self_kp[HALPE_L_SHOULDER, :2] + self_kp[HALPE_R_SHOULDER, :2])
        sh_w = max(20.0, float(np.linalg.norm(self_kp[HALPE_L_SHOULDER, :2] - self_kp[HALPE_R_SHOULDER, :2])))
        w_vec = np.mean(wr_pts, axis=0) - sh_mid
        if float(np.dot(w_vec, fwd_u)) < -0.45 * sh_w and float(np.linalg.norm(w_vec)) > 0.45 * sh_w:
            fwd_u = (-fwd_u).astype(np.float32)
    return fwd_u


def _shoulder_angle_deg(kp: np.ndarray) -> float | None:
    if kp[HALPE_L_SHOULDER, 2] < 0.25 or kp[HALPE_R_SHOULDER, 2] < 0.25:
        return None
    v = kp[HALPE_R_SHOULDER, :2] - kp[HALPE_L_SHOULDER, :2]
    if float(np.linalg.norm(v)) < 4.0:
        return None
    return math.degrees(math.atan2(float(v[1]), float(v[0])))


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _foot_xy(kp: np.ndarray, side: Literal["left", "right"]) -> np.ndarray | None:
    idxs = (HALPE_L_ANKLE, HALPE_L_BIG_TOE) if side == "left" else (HALPE_R_ANKLE, HALPE_R_BIG_TOE)
    pts = [kp[i, :2] for i in idxs if kp[i, 2] >= 0.25]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def _visibility_from_scores(mean_score: float, opp_visible: bool) -> Literal["clear", "partial", "poor"]:
    if mean_score >= 0.58 and opp_visible:
        return "clear"
    if mean_score >= 0.36:
        return "partial"
    return "poor"


def detect_frozen_frames(
    poses: np.ndarray,
    *,
    pixel_thresh: float = 1.25,
    min_run: int = 4,
    min_score: float = 0.28,
) -> np.ndarray:
    """检测解说视频中的暂停/定格帧（连续 >= min_run 帧双人关键点平均位移 < pixel_thresh）。"""

    arr = np.asarray(poses, dtype=np.float32)
    t_len = arr.shape[0] if arr.ndim == 4 else 0
    frozen = np.zeros(t_len, dtype=bool)
    if t_len < min_run + 1:
        return frozen

    still = np.zeros(t_len, dtype=bool)
    for t in range(1, t_len):
        m = (arr[t, :, :, 2] >= min_score) & (arr[t - 1, :, :, 2] >= min_score)
        if np.any(m):
            mad = float(np.mean(np.linalg.norm(arr[t, :, :, :2][m] - arr[t - 1, :, :, :2][m], axis=-1)))
            if mad < pixel_thresh:
                still[t] = True

    run_start = -1
    for t in range(t_len):
        if still[t]:
            if run_start < 0:
                run_start = t
        else:
            if run_start >= 0 and (t - run_start) >= min_run:
                frozen[max(0, run_start - 1) : t] = True
            run_start = -1
    if run_start >= 0 and (t_len - run_start) >= min_run:
        frozen[max(0, run_start - 1) : t_len] = True
    return frozen


def spot_punches(
    poses: np.ndarray,
    *,
    fps: float,
    start_ms: int = 0,
    round_number: int = 1,
    per_frame_lead_hand: dict[str, list[LeadHandLabel]] | None = None,
    scene_cuts: Sequence[int] = (),
    min_kpt_score: float = 0.28,
    skip_frozen: bool = True,
) -> list[PunchEvent]:
    """从 [T, 2, 26, 3] 姿态序列检测两位拳手的所有出拳与前手控距事件。"""

    arr = np.asarray(poses, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] < 5:
        return []

    t_len = arr.shape[0]
    fps_f = max(1.0, float(fps))
    dt = 1.0 / fps_f
    frame_ms = 1000.0 * dt
    cut_set = set(int(c) for c in scene_cuts)
    frozen_mask = detect_frozen_frames(arr) if skip_frozen else np.zeros(t_len, dtype=bool)

    actors: tuple[Literal["boxer_A", "boxer_B"], ...] = ("boxer_A", "boxer_B")
    raw_events: list[PunchEvent] = []

    for slot, actor in enumerate(actors):
        opp_slot = 1 - slot
        torso_scale, arm_len = _robust_scales(arr[:, slot], min_score=min_kpt_score)

        # 计算逐帧指向对手的单位向量
        fwd_dirs = np.zeros((t_len, 2), dtype=np.float32)
        last_fwd = np.array([1.0 if slot == 0 else -1.0, 0.0], dtype=np.float32)
        opp_present = np.zeros(t_len, dtype=bool)
        for t in range(t_len):
            opp_ok = (
                arr[t, opp_slot, HALPE_L_SHOULDER, 2] >= min_kpt_score
                or arr[t, opp_slot, HALPE_R_SHOULDER, 2] >= min_kpt_score
            )
            opp_present[t] = opp_ok
            last_fwd = _forward_unit(arr[t, slot], arr[t, opp_slot], last_fwd)
            fwd_dirs[t] = last_fwd

        for hand_side, sh_i, el_i, wr_i in (
            ("left", HALPE_L_SHOULDER, HALPE_L_ELBOW, HALPE_L_WRIST),
            ("right", HALPE_R_SHOULDER, HALPE_R_ELBOW, HALPE_R_WRIST),
        ):
            ext = np.zeros(t_len, dtype=np.float32)
            fwd_proj = np.zeros(t_len, dtype=np.float32)
            lat_proj = np.zeros(t_len, dtype=np.float32)
            up_proj = np.zeros(t_len, dtype=np.float32)
            el_ang = np.full(t_len, 180.0, dtype=np.float32)
            valid = np.zeros(t_len, dtype=bool)
            wrist_rel = np.zeros((t_len, 2), dtype=np.float32)
            arm_scores = np.zeros(t_len, dtype=np.float32)

            for t in range(t_len):
                kp = arr[t, slot]
                sc_sh, sc_el, sc_wr = float(kp[sh_i, 2]), float(kp[el_i, 2]), float(kp[wr_i, 2])
                arm_scores[t] = (sc_sh + sc_el + sc_wr) / 3.0
                if sc_sh < min_kpt_score or sc_wr < min_kpt_score:
                    continue
                sh = kp[sh_i, :2]
                wr = kp[wr_i, :2]
                # 排除垂在腰线以下的手臂（非出拳平面）
                if float(wr[1] - sh[1]) > 0.85 * torso_scale:
                    continue
                rel = (wr - sh) / arm_len
                wrist_rel[t] = rel
                ext[t] = float(np.linalg.norm(rel))
                fu = fwd_dirs[t]
                fwd_proj[t] = float(np.dot(rel, fu))
                lat_proj[t] = float(fu[0] * rel[1] - fu[1] * rel[0])
                up_proj[t] = float(-rel[1])
                if sc_el >= min_kpt_score:
                    el_ang[t] = _elbow_angle_deg(sh, kp[el_i, :2], wr)
                valid[t] = True

            # 计算手腕相对肩部的速度（臂长/秒）
            speed = np.zeros(t_len, dtype=np.float32)
            fwd_vel = np.zeros(t_len, dtype=np.float32)
            for t in range(1, t_len):
                if valid[t] and valid[t - 1] and t not in cut_set:
                    speed[t] = float(np.linalg.norm(wrist_rel[t] - wrist_rel[t - 1])) / dt
                    fwd_vel[t] = float(fwd_proj[t] - fwd_proj[t - 1]) / dt

            # 组合显著度信号：前向伸展 + 腕速脉冲（支持直拳、勾拳、上勾拳与顶架）
            # 寻找局部极值峰值
            nms_half = max(3, int(round(0.22 * fps_f)))
            cand_peaks: list[tuple[float, int]] = []
            for t in range(1, t_len - 1):
                if not valid[t] or t in cut_set or frozen_mask[t]:
                    continue
                # 局部极大值：伸展度峰值或速度-伸展联合峰值
                is_ext_peak = ext[t] >= ext[t - 1] and ext[t] >= ext[t + 1] and ext[t] >= 0.56
                is_vel_peak = (
                    speed[t] >= speed[t - 1]
                    and speed[t] >= speed[t + 1]
                    and speed[t] >= 2.2
                    and ext[t] >= 0.44
                )
                if not (is_ext_peak or is_vel_peak):
                    continue
                # 过滤胸前静态抱架手（肘角 < 68° 且未显著前伸）：绝不是勾拳！
                if el_ang[t] < 68.0 and ext[t] < 0.65 and fwd_proj[t] < 0.35:
                    continue
                # 必须朝向对手方向伸出，或在近身做明显向上的上勾/横向弧线摆击
                if fwd_proj[t] < 0.12 and up_proj[t] < 0.25 and speed[t] < 2.6:
                    continue
                score_p = float(ext[t]) + 0.15 * min(6.0, float(speed[t]))
                cand_peaks.append((score_p, t))

            # 非极大值抑制（同一只手 220ms 内只保留最强峰）
            cand_peaks.sort(key=lambda x: x[0], reverse=True)
            selected_peaks: list[int] = []
            for _, t_pk in cand_peaks:
                if all(abs(t_pk - prev) > nms_half for prev in selected_peaks):
                    selected_peaks.append(t_pk)
            selected_peaks.sort()

            max_pre = max(3, int(round(0.36 * fps_f)))
            max_post = max(4, int(round(0.45 * fps_f)))
            max_post_dwell = max(6, int(round(1.10 * fps_f)))

            for t_pk in selected_peaks:
                peak_ext = float(ext[t_pk])
                # 1) 回溯 onset：找到出拳前伸展度最低点
                t_on = max(0, t_pk - max_pre)
                best_min = peak_ext
                onset_idx = max(0, t_pk - 2)
                for k in range(t_pk - 1, t_on - 1, -1):
                    if k in cut_set or not valid[k]:
                        break
                    if ext[k] <= best_min:
                        best_min = float(ext[k])
                        onset_idx = k
                    elif ext[k] > best_min + 0.12 and k < t_pk - 2:
                        break

                # 2) 前向寻找驻留期与收拳终点 end（定格暂停帧不计入伸臂驻留，防止慢放/暂停误判成顶架）
                dwell_thr = max(0.68, 0.86 * peak_ext)
                dwell_frames = 1
                # 向左统计满伸驻留
                k = t_pk - 1
                while k >= onset_idx and valid[k] and not frozen_mask[k] and ext[k] >= dwell_thr and speed[k] <= 1.25:
                    dwell_frames += 1
                    k -= 1
                # 向右统计满伸驻留（长顶架可能持续到 1s）
                k = t_pk + 1
                while (
                    k < min(t_len, t_pk + max_post_dwell)
                    and k not in cut_set
                    and valid[k]
                    and not frozen_mask[k]
                    and ext[k] >= dwell_thr
                    and speed[k] <= 1.35
                ):
                    dwell_frames += 1
                    k += 1
                dwell_end = k - 1
                dwell_ms = int(round(dwell_frames * frame_ms))

                # 3) 收拳终点
                t_end_lim = min(t_len - 1, max(dwell_end + max_post, t_pk + max_post))
                end_idx = min(t_len - 1, max(dwell_end + 1, t_pk + 2))
                min_after = peak_ext
                for k in range(max(t_pk + 1, dwell_end), t_end_lim + 1):
                    if k in cut_set or not valid[k]:
                        break
                    if ext[k] <= min_after:
                        min_after = float(ext[k])
                        end_idx = k
                    if ext[k] <= best_min + 0.12:
                        end_idx = k
                        break

                # 计算关键运动学特征
                ext_gain = max(0.0, peak_ext - float(ext[onset_idx]))
                fwd_travel = float(fwd_proj[t_pk] - fwd_proj[onset_idx])
                up_travel = float(up_proj[t_pk] - up_proj[onset_idx])
                lat_span = float(
                    np.max(lat_proj[onset_idx : t_pk + 1]) - np.min(lat_proj[onset_idx : t_pk + 1])
                )
                peak_vel = float(np.max(speed[onset_idx : min(t_len, t_pk + 2)]))
                retract_slice = speed[t_pk : min(t_len, end_idx + 1)]
                retract_vel = float(np.max(retract_slice)) if retract_slice.size else 0.0
                peak_elbow = float(el_ang[t_pk])

                # 排除物理不可能的跨人跳点（手腕离肩 > 1.65 倍中位臂长必然是遮挡错绑）
                if peak_ext > 1.65:
                    continue
                # 排除胸前抱架微动假勾拳（肘角极小 < 72° 且前向/上向行程均很小）
                if peak_elbow < 72.0 and fwd_travel < 0.25 and up_travel < 0.28:
                    continue
                dur_ms = int(round((end_idx - onset_idx + 1) * frame_ms))
                # 极快单发刺拳在 24fps 下可短至 80-125ms（3帧），允许高速直线拳放宽到 80ms
                is_fast_straight = peak_elbow >= 135.0 and fwd_travel >= 0.20 and peak_vel >= 3.0
                is_static_post = peak_ext >= 0.76 and peak_elbow >= 138.0 and dwell_ms >= 220
                min_dur = 80 if is_fast_straight else 130
                if dur_ms < min_dur and not is_static_post:
                    continue
                # 过滤静止噪声（既没有明显伸展增量，也不是长时满伸顶架，也没有爆发速度）
                if not is_static_post and ext_gain < 0.20 and (ext_gain < 0.12 or peak_vel < 3.0):
                    continue
                if fwd_travel < 0.12 and up_travel < 0.24 and lat_span < 0.26 and not is_static_post:
                    continue

                # 肩线旋转幅度
                ang_on = _shoulder_angle_deg(arr[onset_idx, slot])
                ang_pk = _shoulder_angle_deg(arr[t_pk, slot])
                sh_turn_deg = _angle_diff_deg(ang_pk, ang_on) if (ang_on is not None and ang_pk is not None) else 0.0

                # 前脚同步前移（相对躯干尺度）
                lead_hand: LeadHandLabel = "unknown"
                if per_frame_lead_hand and actor in per_frame_lead_hand and t_pk < len(per_frame_lead_hand[actor]):
                    lead_hand = per_frame_lead_hand[actor][t_pk]
                hand_role = map_hand_role(hand_side, lead_hand)

                lead_foot_step = 0.0
                foot_side: Literal["left", "right"] = "left" if lead_hand != "right" else "right"
                f_on = _foot_xy(arr[onset_idx, slot], foot_side)
                f_pk = _foot_xy(arr[t_pk, slot], foot_side)
                if f_on is not None and f_pk is not None:
                    lead_foot_step = max(
                        0.0,
                        float(np.dot(f_pk - f_on, fwd_dirs[t_pk])) / torso_scale,
                    )

                # 距离对手身体距离（判断是否为内围短拳/贴身）
                mean_arm_sc = float(np.mean(arm_scores[onset_idx : end_idx + 1]))
                vis = _visibility_from_scores(mean_arm_sc, bool(opp_present[t_pk]))

                # ---- 生物力学规则分类 ----
                punch_type: Literal["straight", "hook", "uppercut", "overhand", "unknown"] = "unknown"
                lead_subtype: Literal[
                    "jab_flick", "jab_power", "jab_double", "post", "paw", "feint", "none", "unknown"
                ] = "none"
                type_conf = 0.65
                sub_conf = 0.60

                # 检测过肩拳（overhand）：轨迹先高越过眉/鼻高度再前压弧线下扣
                peak_up = float(np.max(up_proj[onset_idx : t_pk + 1]))
                is_overhand = (
                    102.0 <= peak_elbow <= 145.0
                    and peak_ext >= 0.72
                    and peak_up >= 0.24
                    and (peak_up - float(up_proj[t_pk])) >= 0.10
                    and fwd_travel >= 0.20
                )

                if vis == "poor":
                    punch_type = "unknown"
                    lead_subtype = "unknown" if hand_role == "lead" else "none"
                    type_conf = 0.30
                    sub_conf = 0.30
                elif is_static_post and hand_role == "lead":
                    punch_type = "straight"
                    lead_subtype = "post"
                    type_conf = 0.88
                    sub_conf = min(0.95, 0.70 + 0.0006 * dwell_ms)
                elif is_overhand:
                    punch_type = "overhand"
                    lead_subtype = "none"
                    type_conf = 0.78
                elif (
                    hand_role == "lead"
                    and peak_ext < 0.64
                    and fwd_travel < 0.30
                    and dur_ms <= 260
                    and peak_vel >= 1.6
                ):
                    punch_type = "straight"
                    lead_subtype = "feint"
                    type_conf = 0.76
                    sub_conf = 0.72
                elif up_travel >= 0.28 and up_travel >= 0.78 * max(0.10, fwd_travel) and peak_elbow <= 130.0:
                    punch_type = "uppercut"
                    lead_subtype = "none"
                    type_conf = 0.80
                elif peak_elbow <= 128.0 and (lat_span >= 0.20 or fwd_proj[t_pk] < 0.72 * peak_ext):
                    punch_type = "hook"
                    lead_subtype = "none"
                    type_conf = 0.80 if peak_elbow <= 115.0 else 0.72
                elif peak_elbow >= 132.0 and fwd_travel >= 0.16:
                    punch_type = "straight"
                    type_conf = 0.86 if peak_elbow >= 148.0 else 0.76
                    if hand_role == "lead":
                        # 区分前手拍挡 paw / 重刺·前手直拳 jab_power / 轻点刺 jab_flick
                        if dwell_ms >= 220 and peak_ext >= 0.76:
                            lead_subtype = "post"
                            sub_conf = min(0.95, 0.72 + 0.0005 * dwell_ms)
                        elif lat_span >= 0.75 * max(0.15, fwd_travel) and peak_ext < 0.82:
                            lead_subtype = "paw"
                            sub_conf = 0.72
                        elif (
                            (lead_foot_step >= 0.14 or sh_turn_deg >= 14.0)
                            and peak_ext >= 0.80
                            and peak_vel >= 3.2
                        ):
                            lead_subtype = "jab_power"
                            sub_conf = 0.82 if (lead_foot_step >= 0.14 and sh_turn_deg >= 12.0) else 0.74
                        else:
                            lead_subtype = "jab_flick"
                            sub_conf = 0.80 if dur_ms <= 300 else 0.72
                    else:
                        lead_subtype = "none"
                        sub_conf = 0.85
                else:
                    # 边缘情况：如果明显伸直但速度略低，仍按 straight 降级置信度
                    if peak_elbow >= 140.0 and peak_ext >= 0.75:
                        punch_type = "straight"
                        type_conf = 0.62
                        lead_subtype = "unknown" if hand_role == "lead" else "none"
                        sub_conf = 0.45
                    else:
                        punch_type = "unknown"
                        lead_subtype = "unknown" if hand_role == "lead" else "none"
                        type_conf = 0.40
                        sub_conf = 0.35

                role_conf = 0.88 if hand_role != "unknown" else 0.0
                actor_conf = round(min(0.96, max(0.45, mean_arm_sc + 0.25)), 3)

                raw_events.append(
                    PunchEvent(
                        event_id="",
                        actor=actor,
                        hand_side=hand_side,
                        hand_role=hand_role,
                        punch_type=punch_type,
                        lead_subtype=lead_subtype,
                        target="unknown",
                        outcome="unknown",
                        onset_ms=int(round(start_ms + onset_idx * frame_ms)),
                        peak_ms=int(round(start_ms + t_pk * frame_ms)),
                        end_ms=int(round(start_ms + end_idx * frame_ms)),
                        extension_dwell_ms=dwell_ms,
                        features={
                            "ext_ratio": round(peak_ext, 4),
                            "ext_gain": round(ext_gain, 4),
                            "fwd_travel": round(fwd_travel, 4),
                            "up_travel": round(up_travel, 4),
                            "lat_span": round(lat_span, 4),
                            "peak_wrist_vel": round(peak_vel, 3),
                            "retract_vel": round(retract_vel, 3),
                            "elbow_angle_deg": round(peak_elbow, 1),
                            "shoulder_turn_deg": round(sh_turn_deg, 1),
                            "lead_foot_step": round(lead_foot_step, 4),
                            "duration_ms": float(dur_ms),
                            "arm_score": round(mean_arm_sc, 3),
                        },
                        confidence={
                            "actor": actor_conf,
                            "hand_role": round(role_conf, 3),
                            "punch_type": round(type_conf, 3),
                            "lead_subtype": round(sub_conf, 3),
                            "outcome": 0.0,
                        },
                        visibility=vis,
                        source="rule",
                        human_verified=False,
                    )
                )

    # 按时间排序并分配稳定 ID，同时标注双刺（jab_double）
    raw_events.sort(key=lambda e: (e.peak_ms, e.onset_ms, e.actor))

    last_lead_straight: dict[str, PunchEvent] = {}
    for idx, ev in enumerate(raw_events, 1):
        ev.event_id = f"R{round_number:02d}-E{idx:04d}"
        if ev.hand_role == "lead" and ev.punch_type == "straight" and ev.lead_subtype in ("jab_flick", "jab_power"):
            prev = last_lead_straight.get(ev.actor)
            if prev is not None and (ev.onset_ms - prev.peak_ms) <= 450 and ev.hand_side == prev.hand_side:
                ev.lead_subtype = "jab_double"
                ev.confidence["lead_subtype"] = max(ev.confidence.get("lead_subtype", 0.7), 0.80)
            last_lead_straight[ev.actor] = ev

    return raw_events
