"""P1 防守/抱架/受击后仰检测器 + P2 跨事件习惯漏洞聚合器（纯 NumPy 离线可单测）。

补齐老教练（如炮叔读拳）拆解中占 60%+ 的非出拳核心信息：
1. `guard_drop`：进攻/对峙中后手或前手抱架骤降至胸腹以下（暴露头部空当）；
2. `retract_low`：前手刺拳打完后手回腰间/胸腹而非回下巴（费城壳典型习惯）；
3. `slip` / `duck`：头部快速侧偏闪躲与俯身下潜；
4. `shoulder_roll`：非出拳状态下的前肩上提与躯干滚肩旋转；
5. `head_snap`：受击头部相对躯干的瞬时后仰脉冲（可穿透背身遮挡，逆向召回命中来拳）；
6. `HabitPattern`：跨时间段聚合重复习惯漏洞（如「上步掉后手抱架 N 次、其中 M 次紧随吃拳」）。
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

from ..schemas import DefenseEvent, HabitPattern, PunchEvent
from .pose import (
    HALPE_HEAD,
    HALPE_L_EAR,
    HALPE_L_ELBOW,
    HALPE_L_EYE,
    HALPE_L_HIP,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_NOSE,
    HALPE_R_EAR,
    HALPE_R_ELBOW,
    HALPE_R_EYE,
    HALPE_R_HIP,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
)
from .punch_spotter import (
    _angle_diff_deg,
    _elbow_angle_deg,
    _forward_unit,
    _robust_scales,
    _shoulder_angle_deg,
    detect_frozen_frames,
)
from .stance import LeadHandLabel, map_hand_role

_HEAD_IDX = (HALPE_NOSE, HALPE_L_EYE, HALPE_R_EYE, HALPE_L_EAR, HALPE_R_EAR, HALPE_HEAD)


def _head_pt(kp: np.ndarray, min_score: float = 0.25) -> np.ndarray | None:
    pts = [kp[i, :2] for i in _HEAD_IDX if i < kp.shape[0] and kp[i, 2] >= min_score]
    if not pts:
        return None
    return np.mean(np.stack(pts, axis=0), axis=0)


def _torso_mid(kp: np.ndarray, min_score: float = 0.25) -> np.ndarray | None:
    pts = [
        kp[i, :2]
        for i in (HALPE_L_SHOULDER, HALPE_R_SHOULDER, HALPE_L_HIP, HALPE_R_HIP)
        if kp[i, 2] >= min_score
    ]
    if len(pts) < 2:
        return None
    return np.mean(np.stack(pts, axis=0), axis=0)


def _nms_events(cands: list[tuple[float, int, DefenseEvent]], min_gap_frames: int) -> list[DefenseEvent]:
    cands.sort(key=lambda x: x[0], reverse=True)
    kept_frames: list[int] = []
    out: list[DefenseEvent] = []
    for _, t_idx, ev in cands:
        if all(abs(t_idx - kt) >= min_gap_frames for kt in kept_frames):
            kept_frames.append(t_idx)
            out.append(ev)
    out.sort(key=lambda e: e.peak_ms)
    return out


def detect_defense_and_guard_events(
    poses: np.ndarray,
    events: list[PunchEvent],
    *,
    fps: float,
    start_ms: int = 0,
    round_number: int = 1,
    per_frame_lead_hand: dict[str, list[LeadHandLabel]] | None = None,
    scene_cuts: Sequence[int] = (),
    frozen_mask: np.ndarray | None = None,
    min_score: float = 0.28,
) -> list[DefenseEvent]:
    """从 Halpe-26 姿态序列检测防守动作、抱架掉落、刺拳低收与受击头部后仰事件。"""

    arr = np.asarray(poses, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] < 6:
        return []

    t_len = arr.shape[0]
    fps_f = max(1.0, float(fps))
    frame_ms = 1000.0 / fps_f
    cut_set = set(int(c) for c in scene_cuts)
    frozen = frozen_mask if frozen_mask is not None else detect_frozen_frames(arr)

    # 标记每个 (actor, hand_side) 正在出拳的帧区间，避免把正常出拳当成抱架掉落
    punching_frames: dict[tuple[str, str], np.ndarray] = {
        (a, s): np.zeros(t_len, dtype=bool)
        for a in ("boxer_A", "boxer_B")
        for s in ("left", "right")
    }
    post_pad = max(3, int(round(0.35 * fps_f)))
    for ev in events:
        i0 = max(0, int(round((ev.onset_ms - start_ms) / frame_ms)) - 2)
        i1 = min(t_len, int(round((ev.end_ms - start_ms) / frame_ms)) + post_pad)
        punching_frames[(ev.actor, ev.hand_side)][i0:i1] = True

    all_defense: list[DefenseEvent] = []
    actors: tuple[Literal["boxer_A", "boxer_B"], ...] = ("boxer_A", "boxer_B")

    # ---- 1) 刺拳/前手出拳回收落点检测（retract_low：回腰间/胸腹 vs 回下巴） ----
    for ev in events:
        if ev.hand_role != "lead" or ev.punch_type != "straight":
            continue
        if ev.lead_subtype in ("post", "feint"):
            continue
        slot = 0 if ev.actor == "boxer_A" else 1
        torso_scale, _ = _robust_scales(arr[:, slot], min_score=min_score)
        wr_i = HALPE_L_WRIST if ev.hand_side == "left" else HALPE_R_WRIST
        sh_i = HALPE_L_SHOULDER if ev.hand_side == "left" else HALPE_R_SHOULDER
        t_end = int(round((ev.end_ms - start_ms) / frame_ms))
        lo = min(t_len - 1, max(0, t_end + max(1, int(round(0.08 * fps_f)))))
        hi = min(t_len, t_end + max(3, int(round(0.32 * fps_f))))
        drops: list[float] = []
        best_t = lo
        best_drop = -9.0
        for k in range(lo, hi):
            if k in cut_set or frozen[k]:
                continue
            kp = arr[k, slot]
            if kp[wr_i, 2] >= min_score and kp[sh_i, 2] >= min_score:
                dr = float(kp[wr_i, 1] - kp[sh_i, 1]) / torso_scale
                drops.append(dr)
                if dr > best_drop:
                    best_drop = dr
                    best_t = k
        if drops:
            med_drop = float(np.median(drops))
            ev.features["retract_drop"] = round(med_drop, 3)
            # drop >= 0.45 躯干尺度 => 收手落到胸腹/腰间（护颌通常 <= 0.15）
            if med_drop >= 0.45:
                ts_ms = int(round(start_ms + best_t * frame_ms))
                all_defense.append(
                    DefenseEvent(
                        event_id="",
                        actor=ev.actor,
                        kind="retract_low",
                        hand_role="lead",
                        start_ms=ev.end_ms,
                        peak_ms=ts_ms,
                        end_ms=min(int(round(start_ms + (t_len - 1) * frame_ms)), ts_ms + 160),
                        severity=round(med_drop, 3),
                        confidence=0.80,
                        related_punch_id=ev.event_id,
                        description=f"前手出拳回收落回低位（相对肩低 {med_drop:.2f} 躯干高，类似费城壳回腰习惯）",
                    )
                )

    # ---- 2) 逐拳手检测 guard_drop / slip / duck / shoulder_roll / head_snap ----
    for slot, actor in enumerate(actors):
        opp_slot = 1 - slot
        torso_scale, _ = _robust_scales(arr[:, slot], min_score=min_score)
        lead_seq = (per_frame_lead_hand or {}).get(actor)

        fwd_dirs = np.zeros((t_len, 2), dtype=np.float32)
        last_fwd = np.array([1.0 if slot == 0 else -1.0, 0.0], dtype=np.float32)
        opp_dists = np.full(t_len, 9.9, dtype=np.float32)
        head_pts = np.full((t_len, 2), np.nan, dtype=np.float32)
        torso_pts = np.full((t_len, 2), np.nan, dtype=np.float32)
        sh_angles = np.full(t_len, np.nan, dtype=np.float32)

        for t in range(t_len):
            kp = arr[t, slot]
            okp = arr[t, opp_slot]
            last_fwd = _forward_unit(kp, okp, last_fwd)
            fwd_dirs[t] = last_fwd
            hp = _head_pt(kp, min_score=min_score)
            tp = _torso_mid(kp, min_score=min_score)
            otp = _torso_mid(okp, min_score=min_score)
            if hp is not None:
                head_pts[t] = hp
            if tp is not None:
                torso_pts[t] = tp
            if tp is not None and otp is not None:
                opp_dists[t] = float(np.linalg.norm(otp - tp)) / torso_scale
            sa = _shoulder_angle_deg(kp)
            if sa is not None:
                sh_angles[t] = sa

        # 2a) guard_drop（抱架骤降）
        pre_win = max(4, int(round(0.65 * fps_f)))
        nms_gap = max(6, int(round(0.90 * fps_f)))
        for hand_side, sh_i, wr_i in (
            ("left", HALPE_L_SHOULDER, HALPE_L_WRIST),
            ("right", HALPE_R_SHOULDER, HALPE_R_WRIST),
        ):
            drop_series = np.full(t_len, np.nan, dtype=np.float32)
            for t in range(t_len):
                kp = arr[t, slot]
                if kp[sh_i, 2] >= min_score and kp[wr_i, 2] >= min_score:
                    drop_series[t] = float(kp[wr_i, 1] - kp[sh_i, 1]) / torso_scale

            cands_gd: list[tuple[float, int, DefenseEvent]] = []
            for t in range(pre_win, t_len):
                if t in cut_set or frozen[t] or np.isnan(drop_series[t]):
                    continue
                if punching_frames[(actor, hand_side)][t]:
                    continue
                # 仅在双方交锋距离内（<= 4.5 躯干尺度）关注抱架掉落
                if opp_dists[t] > 4.5:
                    continue
                # 此前 0.65s 内曾举高护颌（drop <= 0.35），此刻骤降 >= 0.32 且跌破 0.58
                hist = drop_series[t - pre_win : t]
                valid_h = hist[~np.isnan(hist)]
                if valid_h.size < 3:
                    continue
                prev_hi = float(np.min(valid_h))
                cur_d = float(drop_series[t])
                delta = cur_d - prev_hi
                if prev_hi <= 0.35 and cur_d >= 0.58 and delta >= 0.32:
                    lh: LeadHandLabel = lead_seq[t] if (lead_seq and t < len(lead_seq)) else "unknown"
                    role = map_hand_role(hand_side, lh)
                    ts_ms = int(round(start_ms + t * frame_ms))
                    cands_gd.append(
                        (
                            delta,
                            t,
                            DefenseEvent(
                                event_id="",
                                actor=actor,
                                kind="guard_drop",
                                hand_role=role,
                                start_ms=max(start_ms, ts_ms - 250),
                                peak_ms=ts_ms,
                                end_ms=ts_ms + 250,
                                severity=round(delta, 3),
                                confidence=round(min(0.92, 0.60 + 0.5 * delta), 3),
                                description=f"{'后手' if role == 'rear' else '前手'}抱架骤降（相对肩低 {cur_d:.2f}，降幅 {delta:.2f}），头部暴露空当",
                            ),
                        )
                    )
            all_defense.extend(_nms_events(cands_gd, nms_gap))

        # 2b) head_snap（受击头部瞬时后仰脉冲，不依赖出拳方是否被遮挡！）
        k_snap = max(2, int(round(0.085 * fps_f)))  # ~85ms（2帧@24fps）
        cands_snap: list[tuple[float, int, DefenseEvent]] = []
        for t in range(k_snap, t_len):
            if t in cut_set or frozen[t] or frozen[t - k_snap]:
                continue
            if any(c in cut_set for c in range(t - k_snap, t + 1)):
                continue
            if np.isnan(head_pts[t, 0]) or np.isnan(head_pts[t - k_snap, 0]):
                continue
            if np.isnan(torso_pts[t, 0]) or np.isnan(torso_pts[t - k_snap, 0]):
                continue
            if opp_dists[t] > 3.6:
                continue
            # 沿背离对手方向（-fwd_u）的瞬时后仰位移
            back_u = -fwd_dirs[t]
            h_disp = float(np.dot(head_pts[t] - head_pts[t - k_snap], back_u)) / torso_scale
            t_disp = float(np.dot(torso_pts[t] - torso_pts[t - k_snap], back_u)) / torso_scale
            # 排除跟踪跳点（> 1.4 躯干尺度）和整体后退步（要求头部比躯干多甩出 >= 0.14）
            if 0.22 <= h_disp <= 1.40 and (h_disp - max(0.0, t_disp)) >= 0.14:
                ts_ms = int(round(start_ms + t * frame_ms))
                # 若时间窗内有对手出拳，则关联其 event_id 并协助升级命中置信
                rel_id = None
                opp_actor = "boxer_B" if actor == "boxer_A" else "boxer_A"
                for ev in events:
                    if ev.actor == opp_actor and abs(ev.peak_ms - ts_ms) <= 240:
                        rel_id = ev.event_id
                        if ev.outcome in ("unknown", "missed") and ev.features.get("min_dist_head", 9.0) <= 1.05:
                            ev.outcome = "landed"
                            ev.confidence["outcome"] = max(ev.confidence.get("outcome", 0.5), 0.78)
                        break
                cands_snap.append(
                    (
                        h_disp,
                        t,
                        DefenseEvent(
                            event_id="",
                            actor=actor,
                            kind="head_snap",
                            hand_role="none",
                            start_ms=max(start_ms, ts_ms - 100),
                            peak_ms=ts_ms,
                            end_ms=ts_ms + 140,
                            severity=round(h_disp, 3),
                            confidence=round(min(0.92, 0.62 + 0.45 * h_disp), 3),
                            related_punch_id=rel_id,
                            description=f"头部瞬时后仰（相对躯干多甩 {h_disp - max(0.0, t_disp):.2f} 尺度），高度疑似头部受击",
                        ),
                    )
                )
        all_defense.extend(_nms_events(cands_snap, max(5, int(round(0.45 * fps_f)))))

        # 2c) duck（俯身下潜）与 slip（横向偏头闪躲）
        k_def = max(3, int(round(0.20 * fps_f)))
        cands_duck: list[tuple[float, int, DefenseEvent]] = []
        cands_slip: list[tuple[float, int, DefenseEvent]] = []
        cands_roll: list[tuple[float, int, DefenseEvent]] = []
        for t in range(k_def, t_len):
            if t in cut_set or frozen[t] or any(c in cut_set for c in range(t - k_def, t + 1)):
                continue
            if opp_dists[t] > 3.8:
                continue
            if not (np.isnan(head_pts[t, 0]) or np.isnan(head_pts[t - k_def, 0]) or np.isnan(torso_pts[t, 0]) or np.isnan(torso_pts[t - k_def, 0])):
                # 相对躯干的头部垂直下沉（duck）
                dy_head = float(head_pts[t, 1] - head_pts[t - k_def, 1]) / torso_scale
                if 0.34 <= dy_head <= 1.50:
                    ts_ms = int(round(start_ms + t * frame_ms))
                    cands_duck.append(
                        (
                            dy_head,
                            t,
                            DefenseEvent(
                                event_id="",
                                actor=actor,
                                kind="duck",
                                start_ms=max(start_ms, ts_ms - 200),
                                peak_ms=ts_ms,
                                end_ms=ts_ms + 160,
                                severity=round(dy_head, 3),
                                confidence=0.76,
                                description=f"快速俯身下潜躲避（头部下沉 {dy_head:.2f} 躯干高）",
                            ),
                        )
                    )
                # 相对躯干的头部水平侧偏（slip）
                rel_h_now = head_pts[t, 0] - torso_pts[t, 0]
                rel_h_prev = head_pts[t - k_def, 0] - torso_pts[t - k_def, 0]
                dx_slip = abs(float(rel_h_now - rel_h_prev)) / torso_scale
                if 0.28 <= dx_slip <= 0.95 and dy_head < 0.28:
                    ts_ms = int(round(start_ms + t * frame_ms))
                    cands_slip.append(
                        (
                            dx_slip,
                            t,
                            DefenseEvent(
                                event_id="",
                                actor=actor,
                                kind="slip",
                                start_ms=max(start_ms, ts_ms - 180),
                                peak_ms=ts_ms,
                                end_ms=ts_ms + 140,
                                severity=round(dx_slip, 3),
                                confidence=0.72,
                                description=f"头部快速侧偏闪躲（相对躯干偏头 {dx_slip:.2f}）",
                            ),
                        )
                    )
            # 2d) shoulder_roll（滚肩防御：肩线明显旋转但双臂均未出拳）
            if (
                not np.isnan(sh_angles[t])
                and not np.isnan(sh_angles[t - k_def])
                and not punching_frames[(actor, "left")][t]
                and not punching_frames[(actor, "right")][t]
            ):
                d_ang = _angle_diff_deg(float(sh_angles[t]), float(sh_angles[t - k_def]))
                if 24.0 <= d_ang <= 75.0:
                    ts_ms = int(round(start_ms + t * frame_ms))
                    cands_roll.append(
                        (
                            d_ang,
                            t,
                            DefenseEvent(
                                event_id="",
                                actor=actor,
                                kind="shoulder_roll",
                                start_ms=max(start_ms, ts_ms - 180),
                                peak_ms=ts_ms,
                                end_ms=ts_ms + 160,
                                severity=round(d_ang / 90.0, 3),
                                confidence=0.70,
                                description=f"非出拳肩部旋转卸力（肩线转角 {d_ang:.0f}°，疑似滚肩防御）",
                            ),
                        )
                    )

        all_defense.extend(_nms_events(cands_duck, max(6, int(round(0.65 * fps_f)))))
        all_defense.extend(_nms_events(cands_slip, max(6, int(round(0.65 * fps_f)))))
        all_defense.extend(_nms_events(cands_roll, max(8, int(round(0.85 * fps_f)))))

    all_defense.sort(key=lambda e: (e.peak_ms, e.actor, e.kind))
    for idx, d_ev in enumerate(all_defense, 1):
        d_ev.event_id = f"R{round_number:02d}-D{idx:04d}"
    return all_defense


def recall_occluded_punches_from_head_snap(
    poses: np.ndarray,
    events: list[PunchEvent],
    defense_events: list[DefenseEvent],
    *,
    fps: float,
    start_ms: int = 0,
    round_number: int = 1,
    per_frame_lead_hand: dict[str, list[LeadHandLabel]] | None = None,
    scene_cuts: Sequence[int] = (),
    frozen_mask: np.ndarray | None = None,
    min_score: float = 0.28,
) -> list[PunchEvent]:
    """遮挡感知逆向召回：利用受击方头部瞬时后仰脉冲（head_snap）逆向补全背身遮挡漏检的头部命中拳。

    严格高精防误报条件：
    1. 仅处理尚未绑定任何出拳事件（related_punch_id is None）且 severity >= 0.30 的 head_snap；
    2. 双方处于真实交锋距离（<= 3.3 躯干尺度）且攻方在 ±320ms 内尚无已检出出拳；
    3. 必须具备攻方物理佐证之一：
       - 攻方某手在 [t_snap - 0.25s, t_snap + 0.08s] 内确有前伸/逼近受击者头部（min_dist <= 1.40 或 fwd_proj >= 0.25）；
       - 或近身背身完全遮挡（opp_dist <= 2.6 且 severity >= 0.38 且攻方前臂关键点均低分 < 0.35）；
    4. 手臂完全被遮挡时诚实输出 `punch_type="unknown"` + `visibility="poor"` + `outcome="landed"`，绝不编造拳型。
    """

    arr = np.asarray(poses, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] < 6:
        return events

    t_len = arr.shape[0]
    fps_f = max(1.0, float(fps))
    frame_ms = 1000.0 / fps_f
    cut_set = set(int(c) for c in scene_cuts)
    frozen = frozen_mask if frozen_mask is not None else detect_frozen_frames(arr)

    scales = {
        0: _robust_scales(arr[:, 0], min_score=min_score),
        1: _robust_scales(arr[:, 1], min_score=min_score),
    }

    recalled: list[PunchEvent] = []
    next_seq = len(events) + 1

    for d in defense_events:
        if d.kind != "head_snap" or d.related_punch_id is not None:
            continue
        if d.severity < 0.30:
            continue

        victim_actor = d.actor
        attacker_actor: Literal["boxer_A", "boxer_B"] = "boxer_B" if victim_actor == "boxer_A" else "boxer_A"
        atk_slot = 0 if attacker_actor == "boxer_A" else 1
        vic_slot = 1 - atk_slot

        t_snap = int(round((d.peak_ms - start_ms) / frame_ms))
        if t_snap < 2 or t_snap >= t_len - 1 or frozen[t_snap]:
            continue
        if any(c in cut_set for c in range(max(0, t_snap - 4), min(t_len, t_snap + 2))):
            continue

        # 攻方在 ±320ms 内已有检出出拳时直接绑定而不重复造事件
        near_existing = [
            ev for ev in events if ev.actor == attacker_actor and abs(ev.peak_ms - d.peak_ms) <= 320
        ]
        if near_existing:
            near_existing.sort(key=lambda e: abs(e.peak_ms - d.peak_ms))
            d.related_punch_id = near_existing[0].event_id
            continue

        atk_torso, atk_arm = scales[atk_slot]
        vic_torso, _ = scales[vic_slot]
        atk_tp = _torso_mid(arr[t_snap, atk_slot], min_score=min_score)
        vic_tp = _torso_mid(arr[t_snap, vic_slot], min_score=min_score)
        vic_hp = _head_pt(arr[t_snap, vic_slot], min_score=min_score)
        if atk_tp is None or vic_tp is None or vic_hp is None:
            continue
        opp_dist = float(np.linalg.norm(vic_tp - atk_tp)) / max(24.0, atk_torso)
        if opp_dist > 3.3:
            continue

        lo = max(0, t_snap - max(2, int(round(0.25 * fps_f))))
        hi = min(t_len, t_snap + max(1, int(round(0.08 * fps_f))) + 1)
        fwd_u = _forward_unit(
            arr[t_snap, atk_slot],
            arr[t_snap, vic_slot],
            np.array([1.0 if atk_slot == 0 else -1.0, 0.0], dtype=np.float32),
        )

        lead_seq = (per_frame_lead_hand or {}).get(attacker_actor)
        lead_hand: LeadHandLabel = lead_seq[t_snap] if (lead_seq and t_snap < len(lead_seq)) else "unknown"

        best_hand: Literal["left", "right"] = "left" if lead_hand != "right" else "right"
        best_score = -9.0
        best_stats = {
            "fwd": -1.0,
            "dist_h": 9.9,
            "elbow": 0.0,
            "arm_sc": 0.0,
            "forearm_sc": 0.0,
            "ext": 0.0,
            "t_pk": t_snap,
        }

        for h_side, sh_i, el_i, wr_i in (
            ("left", HALPE_L_SHOULDER, HALPE_L_ELBOW, HALPE_L_WRIST),
            ("right", HALPE_R_SHOULDER, HALPE_R_ELBOW, HALPE_R_WRIST),
        ):
            h_fwd = -1.0
            h_dist = 9.9
            h_el = 0.0
            h_ext = 0.0
            h_sc_list: list[float] = []
            h_fa_list: list[float] = []
            h_tpk = t_snap
            for k in range(lo, hi):
                kp = arr[k, atk_slot]
                sc_sh, sc_el, sc_wr = float(kp[sh_i, 2]), float(kp[el_i, 2]), float(kp[wr_i, 2])
                h_sc_list.append((sc_sh + sc_el + sc_wr) / 3.0)
                h_fa_list.append(0.5 * (sc_el + sc_wr))
                if sc_sh >= 0.20 and sc_wr >= 0.20:
                    rel = (kp[wr_i, :2] - kp[sh_i, :2]) / max(30.0, atk_arm)
                    fp = float(np.dot(rel, fwd_u))
                    vh = _head_pt(arr[k, vic_slot], min_score=min_score)
                    dh = (
                        float(np.linalg.norm(kp[wr_i, :2] - vh)) / max(24.0, vic_torso)
                        if vh is not None
                        else 9.9
                    )
                    if fp > h_fwd or (abs(fp - h_fwd) < 0.05 and dh < h_dist):
                        h_fwd = fp
                        h_dist = min(h_dist, dh)
                        h_ext = float(np.linalg.norm(rel))
                        h_tpk = k
                        if sc_el >= 0.20:
                            h_el = _elbow_angle_deg(kp[sh_i, :2], kp[el_i, :2], kp[wr_i, :2])
            arm_sc = float(np.mean(h_sc_list)) if h_sc_list else 0.0
            forearm_sc = float(np.mean(h_fa_list)) if h_fa_list else 0.0
            hand_rank = h_fwd + (1.2 - min(1.2, h_dist)) * 0.6 + (0.08 if h_side == lead_hand else 0.0)
            if hand_rank > best_score:
                best_score = hand_rank
                best_hand = h_side
                best_stats = {
                    "fwd": h_fwd,
                    "dist_h": h_dist,
                    "elbow": h_el,
                    "arm_sc": arm_sc,
                    "forearm_sc": forearm_sc,
                    "ext": h_ext,
                    "t_pk": h_tpk,
                }

        has_visible_corroboration = best_stats["dist_h"] <= 1.40 or best_stats["fwd"] >= 0.28
        has_occluded_corroboration = best_stats["forearm_sc"] < 0.35 and opp_dist <= 2.6 and d.severity >= 0.38
        if not (has_visible_corroboration or has_occluded_corroboration):
            continue

        hand_role = map_hand_role(best_hand, lead_hand)
        el_deg = float(best_stats["elbow"])
        arm_sc = float(best_stats["arm_sc"])
        forearm_sc = float(best_stats["forearm_sc"])

        punch_type: Literal["straight", "hook", "uppercut", "overhand", "unknown"] = "unknown"
        lead_subtype: Literal[
            "jab_flick", "jab_power", "jab_double", "post", "paw", "feint", "none", "unknown"
        ] = "unknown" if hand_role == "lead" else "none"
        type_conf = 0.45
        sub_conf = 0.40
        vis: Literal["clear", "partial", "poor"] = "partial" if forearm_sc >= 0.32 else "poor"

        if arm_sc >= 0.30 and el_deg >= 130.0 and best_stats["fwd"] >= 0.25:
            punch_type = "straight"
            type_conf = 0.68
            if hand_role == "lead":
                lead_subtype = "jab_flick"
                sub_conf = 0.62
        elif arm_sc >= 0.35 and 75.0 <= el_deg < 125.0 and best_stats["dist_h"] <= 1.25:
            punch_type = "hook"
            lead_subtype = "none"
            type_conf = 0.62

        pk_ms = int(round(start_ms + best_stats["t_pk"] * frame_ms))
        eid = f"R{round_number:02d}-E{next_seq:04d}"
        next_seq += 1
        d.related_punch_id = eid

        recalled.append(
            PunchEvent(
                event_id=eid,
                actor=attacker_actor,
                hand_side=best_hand,
                hand_role=hand_role,
                punch_type=punch_type,
                lead_subtype=lead_subtype,
                target="head",
                outcome="landed",
                onset_ms=max(start_ms, pk_ms - 160),
                peak_ms=pk_ms,
                end_ms=pk_ms + 140,
                extension_dwell_ms=40,
                features={
                    "ext_ratio": round(float(best_stats["ext"]), 4),
                    "fwd_travel": round(max(0.0, float(best_stats["fwd"])), 4),
                    "elbow_angle_deg": round(el_deg, 1),
                    "min_dist_head": round(float(best_stats["dist_h"]), 3),
                    "head_recoil": round(float(d.severity), 3),
                    "arm_score": round(arm_sc, 3),
                },
                confidence={
                    "actor": 0.78 if arm_sc >= 0.32 else 0.62,
                    "hand_role": 0.72 if hand_role != "unknown" else 0.0,
                    "punch_type": type_conf,
                    "lead_subtype": sub_conf,
                    "outcome": round(min(0.86, 0.65 + 0.35 * d.severity), 3),
                },
                visibility=vis,
                source="rule",
                human_verified=False,
                notes=f"recalled_via_victim_head_snap:{d.event_id}",
            )
        )

    if not recalled:
        return events

    merged = list(events) + recalled
    merged.sort(key=lambda e: (e.peak_ms, e.onset_ms, e.actor))
    id_map: dict[str, str] = {}
    for idx, ev in enumerate(merged, 1):
        new_id = f"R{round_number:02d}-E{idx:04d}"
        id_map[ev.event_id] = new_id
        ev.event_id = new_id
    for d in defense_events:
        if d.related_punch_id and d.related_punch_id in id_map:
            d.related_punch_id = id_map[d.related_punch_id]
    return merged


def aggregate_habit_patterns(
    events: Sequence[PunchEvent],
    defense_events: Sequence[DefenseEvent],
    poses: np.ndarray,
    *,
    boxer_names: dict[str, str] | None = None,
    min_score: float = 0.28,
) -> list[HabitPattern]:
    """P2：跨时间段聚合重复出现的技战术习惯与体能掉架趋势。"""

    patterns: list[HabitPattern] = []
    names = boxer_names or {}
    pid = 0

    for slot, actor in ((0, "boxer_A"), (1, "boxer_B")):
        actor_label = names.get(actor, actor).split("(")[0].strip() or actor
        opp_actor = "boxer_B" if actor == "boxer_A" else "boxer_A"

        # 1) 后手抱架反复掉落 + 伴随受击头部后仰（如 Q6 + Q9）
        rear_drops = [d for d in defense_events if d.actor == actor and d.kind == "guard_drop" and d.hand_role == "rear"]
        snaps = [d for d in defense_events if d.actor == actor and d.kind == "head_snap"]
        opp_punches = [e for e in events if e.actor == opp_actor and e.visibility != "poor"]

        if len(rear_drops) >= 2:
            punished = 0
            ev_ids: list[str] = []
            for gd in rear_drops:
                ev_ids.append(gd.event_id)
                hit_soon = any(-200 <= (sn.peak_ms - gd.peak_ms) <= 1400 for sn in snaps) or any(
                    -100 <= (op.peak_ms - gd.peak_ms) <= 1200 and op.outcome == "landed" for op in opp_punches
                )
                if hit_soon:
                    punished += 1
            pid += 1
            patterns.append(
                HabitPattern(
                    pattern_id=f"H{pid:02d}",
                    actor=actor,
                    kind="rear_guard_drop_on_advance",
                    count=len(rear_drops),
                    punished_count=punished,
                    evidence_event_ids=ev_ids[:8],
                    summary=(
                        f"{actor_label} 在交锋中出现 {len(rear_drops)} 次后手抱架骤降"
                        + (f"（其中 {punished} 次在 1.4 秒内伴随头部受击后仰，属明确习惯漏洞）" if punished else "")
                    ),
                )
            )

        # 2) 前手刺拳回收落回腰间（费城壳习惯，如 Q3）
        low_rets = [d for d in defense_events if d.actor == actor and d.kind == "retract_low"]
        if len(low_rets) >= 2:
            pid += 1
            patterns.append(
                HabitPattern(
                    pattern_id=f"H{pid:02d}",
                    actor=actor,
                    kind="jab_retract_to_waist",
                    count=len(low_rets),
                    evidence_event_ids=[d.event_id for d in low_rets[:8]],
                    summary=f"{actor_label} 有 {len(low_rets)} 次前手直线出拳后手落回胸腹/腰间（典型低前手/费城壳习惯，头部需靠步法或滚肩补防）",
                )
            )

        # 3) 上步重刺 vs 原地轻刺比例（如 Q2）
        lead_jabs = [
            e
            for e in events
            if e.actor == actor and e.hand_role == "lead" and e.punch_type == "straight"
            and e.lead_subtype in ("jab_flick", "jab_power", "jab_double")
        ]
        if len(lead_jabs) >= 3:
            n_step = sum(1 for e in lead_jabs if e.lead_subtype == "jab_power")
            n_stat = len(lead_jabs) - n_step
            pid += 1
            patterns.append(
                HabitPattern(
                    pattern_id=f"H{pid:02d}",
                    actor=actor,
                    kind="stepping_vs_stationary_jab",
                    count=len(lead_jabs),
                    evidence_event_ids=[e.event_id for e in lead_jabs[:8]],
                    summary=f"{actor_label} 共打出 {len(lead_jabs)} 记有效前手刺拳：上步重刺 {n_step} 次、原地轻刺/双刺 {n_stat} 次",
                )
            )

        # 4) 前后半段抱架高度体能衰减趋势
        arr = np.asarray(poses, dtype=np.float32)
        if arr.ndim == 4 and arr.shape[0] >= 40:
            torso_scale, _ = _robust_scales(arr[:, slot], min_score=min_score)
            t_len = arr.shape[0]
            cut_a = int(0.4 * t_len)
            cut_b = int(0.6 * t_len)

            def _mean_guard_drop(s0: int, s1: int) -> float | None:
                vals: list[float] = []
                for t in range(s0, s1):
                    kp = arr[t, slot]
                    for sh_i, wr_i in ((HALPE_L_SHOULDER, HALPE_L_WRIST), (HALPE_R_SHOULDER, HALPE_R_WRIST)):
                        if kp[sh_i, 2] >= min_score and kp[wr_i, 2] >= min_score:
                            vals.append(float(kp[wr_i, 1] - kp[sh_i, 1]) / torso_scale)
                return float(np.median(vals)) if len(vals) >= 10 else None

            early = _mean_guard_drop(0, cut_a)
            late = _mean_guard_drop(cut_b, t_len)
            if early is not None and late is not None and (late - early) >= 0.16:
                pid += 1
                patterns.append(
                    HabitPattern(
                        pattern_id=f"H{pid:02d}",
                        actor=actor,
                        kind="low_guard_fatigue",
                        count=1,
                        summary=f"{actor_label} 后半段双拳中位高度较前半段下沉 {late - early:.2f} 躯干高（体能下滑导致抱架松垮征兆）",
                    )
                )

    return patterns
