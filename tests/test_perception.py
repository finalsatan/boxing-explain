"""离线单元测试：感知层全模块（M1 追踪与配色绑定、M2 平滑与左右纠错、M3 站架、M4 规则分类、M5 骨架模型训练与融合、M6 接触判定、骨骼 RGBA 叠加）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from boxing_explain.perception.action_model import (
    ACTION_CLASSES,
    SkeletonActionClassifier,
    fuse_rule_and_model,
    synthesize_kinematic_dataset,
)
from boxing_explain.perception.contact import enrich_events_with_contact
from boxing_explain.perception.defense_guard import (
    aggregate_habit_patterns,
    detect_defense_and_guard_events,
    recall_occluded_punches_from_head_snap,
)
from boxing_explain.perception.overlay import draw_perception_overlay_rgba, format_event_badge_zh
from boxing_explain.perception.pose import (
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
    NUM_HALPE_KPTS,
    detect_active_pillarbox_x,
    fix_temporal_lr_swaps,
    smooth_poses_one_euro,
)
from boxing_explain.perception.punch_spotter import detect_frozen_frames, spot_punches
from boxing_explain.perception.stance import resolve_stance_timeline
from boxing_explain.perception.tracking import (
    FrameDetection,
    color_match_score,
    is_referee_appearance,
    parse_color_profile,
    track_and_bind_boxers,
)
from boxing_explain.schemas import PunchEvent, RoundPerception


def _make_base_poses(t_len: int = 50, *, a_stance: str = "orthodox") -> np.ndarray:
    """构造 2 名对峙拳手的基础 Halpe-26 姿态序列 [T, 2, 26, 3]。"""

    poses = np.zeros((t_len, 2, NUM_HALPE_KPTS, 3), dtype=np.float32)
    for t in range(t_len):
        # Boxer A 在左侧 (x=500), 面向右 (+x)
        # Orthodox: 左脚/左肩靠右 (+x 指向对手); Southpaw: 右脚/右肩靠右
        sign = 1.0 if a_stance == "orthodox" else -1.0
        poses[t, 0, HALPE_NOSE] = [510, 320, 0.9]
        poses[t, 0, HALPE_L_SHOULDER] = [500 + 25 * sign, 360, 0.9]
        poses[t, 0, HALPE_R_SHOULDER] = [500 - 25 * sign, 360, 0.9]
        poses[t, 0, HALPE_L_ELBOW] = [515 + 25 * sign, 420, 0.9]
        poses[t, 0, HALPE_R_ELBOW] = [485 - 25 * sign, 420, 0.9]
        poses[t, 0, HALPE_L_WRIST] = [535 + 25 * sign, 370, 0.9]
        poses[t, 0, HALPE_R_WRIST] = [510 - 15 * sign, 370, 0.9]
        poses[t, 0, HALPE_L_HIP] = [500 + 18 * sign, 470, 0.9]
        poses[t, 0, HALPE_R_HIP] = [500 - 18 * sign, 470, 0.9]
        poses[t, 0, HALPE_L_ANKLE] = [500 + 45 * sign, 640, 0.9]
        poses[t, 0, HALPE_R_ANKLE] = [500 - 45 * sign, 640, 0.9]
        poses[t, 0, HALPE_L_BIG_TOE] = [518 + 45 * sign, 646, 0.9]
        poses[t, 0, HALPE_R_BIG_TOE] = [482 - 45 * sign, 646, 0.9]

        # Boxer B 在右侧 (x=720), 面向左 (-x), 正架 (左脚/左肩靠左 -x)
        poses[t, 1, HALPE_NOSE] = [710, 320, 0.9]
        poses[t, 1, HALPE_L_SHOULDER] = [695, 360, 0.9]
        poses[t, 1, HALPE_R_SHOULDER] = [745, 360, 0.9]
        poses[t, 1, HALPE_L_ELBOW] = [685, 420, 0.9]
        poses[t, 1, HALPE_R_ELBOW] = [735, 420, 0.9]
        poses[t, 1, HALPE_L_WRIST] = [665, 370, 0.9]
        poses[t, 1, HALPE_R_WRIST] = [710, 370, 0.9]
        poses[t, 1, HALPE_L_HIP] = [700, 470, 0.9]
        poses[t, 1, HALPE_R_HIP] = [740, 470, 0.9]
        poses[t, 1, HALPE_L_ANKLE] = [675, 640, 0.9]
        poses[t, 1, HALPE_R_ANKLE] = [765, 640, 0.9]
        poses[t, 1, HALPE_L_BIG_TOE] = [658, 646, 0.9]
        poses[t, 1, HALPE_R_BIG_TOE] = [782, 646, 0.9]
    return poses


def test_color_parsing_pillarbox_and_tracking() -> None:
    prof_tyson = parse_color_profile("白色短裤、红色腰边、红色拳套")
    prof_sing = parse_color_profile("蓝色短裤、黄色腰边和侧条、红色拳套")
    assert prof_tyson.trunk_color == "white"
    assert prof_tyson.glove_color == "red"
    assert prof_sing.trunk_color == "blue"

    white_patch = np.full((20, 20, 3), 240, dtype=np.uint8)
    blue_patch = np.zeros((20, 20, 3), dtype=np.uint8)
    blue_patch[..., 0] = 210  # BGR blue
    blue_patch[..., 1] = 40
    blue_patch[..., 2] = 20
    assert color_match_score(white_patch, "white") > 0.9
    assert color_match_score(blue_patch, "blue") > 0.9
    assert color_match_score(white_patch, "blue") < 0.1

    # 裁判衬衫 + 黑西裤识别
    ref_frame = np.zeros((200, 100, 3), dtype=np.uint8)
    ref_frame[40:100, 20:80] = (230, 220, 210)  # 浅蓝白衬衫
    ref_frame[100:160, 20:80] = (18, 18, 18)    # 黑色长裤
    assert is_referee_appearance(
        ref_frame,
        np.array([10, 10, 90, 190], dtype=np.float32),
        np.zeros((NUM_HALPE_KPTS, 2), dtype=np.float32),
        np.zeros((NUM_HALPE_KPTS,), dtype=np.float32),
    ) is True

    # 4:3 pillarbox 检测
    frame = np.zeros((108, 192, 3), dtype=np.uint8)
    frame[:, 24:168, :] = 120
    x0, x1 = detect_active_pillarbox_x(frame)
    assert 22 <= x0 <= 26 and 166 <= x1 <= 170

    # 跨帧追踪与颜色绑定（故意把输入检测顺序反过来，验证短裤颜色把 A/B 正确归位）
    dets_all: list[list[FrameDetection]] = []
    for t in range(12):
        kp_a = np.zeros((NUM_HALPE_KPTS, 2), dtype=np.float32)
        kp_b = np.zeros((NUM_HALPE_KPTS, 2), dtype=np.float32)
        sc = np.full(NUM_HALPE_KPTS, 0.85, dtype=np.float32)
        kp_a[HALPE_L_SHOULDER] = [400 + t * 2, 300]
        kp_a[HALPE_R_SHOULDER] = [440 + t * 2, 300]
        kp_b[HALPE_L_SHOULDER] = [700 - t * 2, 300]
        kp_b[HALPE_R_SHOULDER] = [740 - t * 2, 300]
        d_a = FrameDetection(
            bbox=np.array([360 + t * 2, 220, 480 + t * 2, 680], dtype=np.float32),
            kpt=kp_a,
            score=sc,
            center=np.array([420 + t * 2, 300], dtype=np.float32),
            color_a=0.82,
            color_b=0.05,
        )
        d_b = FrameDetection(
            bbox=np.array([660 - t * 2, 220, 780 - t * 2, 680], dtype=np.float32),
            kpt=kp_b,
            score=sc,
            center=np.array([720 - t * 2, 300], dtype=np.float32),
            color_a=0.05,
            color_b=0.80,
        )
        dets_all.append([d_b, d_a] if t % 2 == 0 else [d_a, d_b])

    poses, _, diag = track_and_bind_boxers(dets_all, frame_width=1280, frame_height=720)
    assert diag["boxer_A_coverage"] == 1.0
    assert diag["boxer_B_coverage"] == 1.0
    assert float(poses[5, 0, HALPE_L_SHOULDER, 0]) < 500.0
    assert float(poses[5, 1, HALPE_L_SHOULDER, 0]) > 600.0


def test_lr_swap_fix_and_one_euro_smoothing() -> None:
    poses = _make_base_poses(20)
    # 第 10 帧故意把左右上肢互换，模拟背身检测跳变
    for li, ri in ((HALPE_L_SHOULDER, HALPE_R_SHOULDER), (HALPE_L_ELBOW, HALPE_R_ELBOW), (HALPE_L_WRIST, HALPE_R_WRIST)):
        tmp = poses[10, 0, li].copy()
        poses[10, 0, li] = poses[10, 0, ri]
        poses[10, 0, ri] = tmp

    fixed, n_swaps = fix_temporal_lr_swaps(poses)
    assert n_swaps >= 1
    assert abs(float(fixed[10, 0, HALPE_L_SHOULDER, 0]) - float(poses[9, 0, HALPE_L_SHOULDER, 0])) < 5.0

    # 加入高频抖动，验证 One-Euro 降低噪声方差
    noisy = fixed.copy()
    rng = np.random.default_rng(7)
    noisy[:, 0, HALPE_L_WRIST, :2] += rng.normal(0.0, 4.0, size=(20, 2)).astype(np.float32)
    smoothed = smooth_poses_one_euro(noisy, fps=25.0)
    assert float(np.std(smoothed[:, 0, HALPE_L_WRIST, 0])) < float(np.std(noisy[:, 0, HALPE_L_WRIST, 0]))


def test_stance_and_punch_spotter_distinguishes_subtypes() -> None:
    # 1) 测试正架下：快速轻刺 jab_flick vs 伸臂顶架 post vs 后手直拳 cross
    poses = _make_base_poses(120, a_stance="orthodox")
    # 对手保持真实比赛微幅步法移动，避免全画面零像素变化被误判成解说暂停定格帧
    for t in range(120):
        poses[t, 1, :, 0] += 3.5 * np.sin(t * 0.9)

    # 事件 A（第 15..23 帧，峰值 19）：前手快速轻刺（出收快，脚不动）
    for t in range(15, 24):
        env = float(np.exp(-((t - 19) / 2.0) ** 2))
        poses[t, 0, HALPE_L_ELBOW, :2] = [525 + 48 * env, 420 - 55 * env]
        poses[t, 0, HALPE_L_WRIST, :2] = [560 + 98 * env, 370 - 15 * env]

    # 事件 B（第 45..62 帧，满伸停留 >= 360ms）：伸臂顶架 post（不是刺拳！）
    for t in range(45, 63):
        if t < 48:
            env = (t - 44) / 4.0
        elif t <= 58:
            env = 1.0  # 11 帧 = 440ms 满伸停留
        else:
            env = max(0.0, (63 - t) / 4.0)
        poses[t, 0, HALPE_L_ELBOW, :2] = [525 + 50 * env, 420 - 58 * env]
        poses[t, 0, HALPE_L_WRIST, :2] = [560 + 102 * env, 370 - 12 * env]

    # 事件 C（第 80..90 帧，峰值 85）：后手直拳（右手直线向前打向对手）
    for t in range(80, 91):
        env = float(np.exp(-((t - 85) / 2.2) ** 2))
        poses[t, 0, HALPE_R_ELBOW, :2] = [475 + 88 * env, 420 - 55 * env]
        poses[t, 0, HALPE_R_WRIST, :2] = [495 + 175 * env, 370 - 20 * env]

    stance_res = resolve_stance_timeline(poses, fps=25.0, start_ms=0)
    assert stance_res.per_frame_stance["boxer_A"][20] == "orthodox"
    assert stance_res.per_frame_lead_hand["boxer_A"][20] == "left"

    events = spot_punches(
        poses,
        fps=25.0,
        start_ms=0,
        round_number=1,
        per_frame_lead_hand=stance_res.per_frame_lead_hand,
    )
    a_events = [e for e in events if e.actor == "boxer_A"]
    assert len(a_events) >= 3

    # 校验三个关键动作被分别准确识别
    ev_flick = [e for e in a_events if abs(e.peak_ms - 19 * 40) <= 120]
    ev_post = [e for e in a_events if 44 * 40 <= e.peak_ms <= 62 * 40]
    ev_cross = [e for e in a_events if abs(e.peak_ms - 85 * 40) <= 120]

    assert ev_flick and ev_flick[0].hand_role == "lead" and ev_flick[0].lead_subtype == "jab_flick"
    assert ev_post and ev_post[0].hand_role == "lead" and ev_post[0].lead_subtype == "post"
    assert ev_post[0].extension_dwell_ms >= 220
    assert ev_cross and ev_cross[0].hand_role == "rear" and ev_cross[0].punch_type == "straight"

    # 2) 测试接触判定 + 骨骼 RGBA 叠加
    events = enrich_events_with_contact(events, poses, fps=25.0, start_ms=0)
    assert all(e.outcome in ("landed", "blocked", "missed", "unknown") for e in events)

    perc = RoundPerception(
        round_number=1,
        fps=25.0,
        start_ms=0,
        end_ms=4800,
        boxer_names={"boxer_A": "泰森", "boxer_B": "辛格尔顿"},
        events=events,
    )
    badge = format_event_badge_zh(ev_post[0], perc.boxer_names)
    assert "伸臂顶架" in badge
    img = draw_perception_overlay_rgba(
        out_size=(640, 360),
        src_size=(1280, 720),
        poses=poses,
        perception=perc,
        src_ms=float(ev_flick[0].peak_ms),
        fps=25.0,
        start_ms=0,
    )
    assert img.size == (640, 360) and img.mode == "RGBA"
    assert np.array(img)[..., 3].max() > 0  # 确认确实绘制了非空骨骼/轨迹/角标


def test_skeleton_action_model_train_save_and_fusion(tmp_path: Path) -> None:
    X, y = synthesize_kinematic_dataset(n_per_class=18, seed=123)
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(y))
    split = int(0.8 * len(y))
    X_tr, y_tr = X[perm[:split]], y[perm[:split]]
    X_val, y_val = X[perm[split:]], y[perm[split:]]

    clf = SkeletonActionClassifier(input_dim=X.shape[1], hidden_dim=64, num_classes=len(ACTION_CLASSES))
    metrics = clf.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, epochs=60, lr=4e-3)
    assert metrics.val_acc >= 0.75
    assert metrics.val_macro_f1 >= 0.70

    ckpt = tmp_path / "action_model.npz"
    clf.save(ckpt)
    loaded = SkeletonActionClassifier.load(ckpt)
    p1 = clf.predict_proba(X_val[:3])
    p2 = loaded.predict_proba(X_val[:3])
    assert np.allclose(p1, p2, atol=1e-5)

    # 融合测试：人工复核的事件绝不被覆盖
    poses = _make_base_poses(40)
    ev_human = PunchEvent(
        event_id="R01-E0001",
        actor="boxer_A",
        hand_side="left",
        hand_role="lead",
        punch_type="straight",
        lead_subtype="jab_power",
        onset_ms=400,
        peak_ms=600,
        end_ms=800,
        source="human",
        human_verified=True,
    )
    fused = fuse_rule_and_model([ev_human], poses, loaded, fps=25.0, start_ms=0)
    assert fused[0].lead_subtype == "jab_power" and fused[0].human_verified is True


def test_detect_frozen_frames_skips_paused_commentary() -> None:
    """解说视频暂停/定格帧应被 detect_frozen_frames 准确标出，且不产生假出拳事件。"""

    poses = _make_base_poses(40)
    # 前 10 帧有轻微晃动，10..29 帧完全静止（模拟暂停定格），30..39 帧恢复移动
    for t in range(10):
        poses[t, 0, :, 0] += t * 3.0
        poses[t, 1, :, 0] -= t * 2.0
    poses[10:30] = poses[9:10]
    # 在定格段把左臂拉直：如果不跳过定格帧会被当成超长顶架 post
    poses[10:30, 0, HALPE_L_ELBOW] = [605, 360, 0.9]
    poses[10:30, 0, HALPE_L_WRIST] = [695, 355, 0.9]
    for t in range(30, 40):
        poses[t, 0, :, 0] += (t - 29) * 3.0

    frozen = detect_frozen_frames(poses, pixel_thresh=1.25, min_run=4)
    assert frozen[12:29].all()
    assert not frozen[1:8].any()

    stance = resolve_stance_timeline(poses, fps=25.0, start_ms=0)
    evs = spot_punches(
        poses,
        fps=25.0,
        start_ms=0,
        per_frame_lead_hand=stance.per_frame_lead_hand,
        skip_frozen=True,
    )
    # 定格段（400ms..1160ms）内不应检出假事件
    assert not [e for e in evs if e.actor == "boxer_A" and 480 <= e.peak_ms <= 1120]


def test_defense_guard_events_and_habit_aggregation() -> None:
    """P1/P2：验证抱架骤降、刺拳回腰间、俯身下潜、头部受击后仰与跨事件习惯聚合。"""

    fps = 25.0
    t_len = 120
    poses = _make_base_poses(t_len)
    # 双方处于真实中近距交锋（opp_dist ~ 3.1 躯干尺度）且持续步法微动（非暂停定格帧）
    poses[:, 1, :, 0] -= 30.0
    for t in range(t_len):
        poses[t, 0, :, 0] += 3.5 * np.sin(t * 1.1)
        poses[t, 1, :, 0] += 3.5 * np.cos(t * 1.1)
        # 正常高抱架（双腕在肩上方 / 护颌位置，y < sh_y）
        poses[t, 0, HALPE_L_WRIST, :2] = [565, 345]
        poses[t, 0, HALPE_R_WRIST, :2] = [535, 345]

    # 1) Boxer A 在 t=25 与 t=75 两次后手（右手）抱架骤降到腰间，且第二次随后在 t=82 头部受击后仰
    for t_drop in (25, 75):
        for k in range(t_drop, t_drop + 8):
            poses[k, 0, HALPE_R_WRIST, :2] = [520, 445]
    # t=82 头部突然向 -x（背离对手）甩出
    for k in range(82, 86):
        poses[k, 0, HALPE_NOSE, :2] = [465, 315]

    # 2) Boxer A 在 t=50 俯身下潜（duck：头部明显下沉）
    for k in range(50, 56):
        poses[k, 0, HALPE_NOSE, :2] = [515, 395]

    # 3) Boxer B 两次刺拳结束后手回收落回腰间（retract_low）
    evs: list[PunchEvent] = []
    for idx, t_end in enumerate((30, 90), 1):
        for k in range(t_end + 1, t_end + 10):
            poses[k, 1, HALPE_L_WRIST, :2] = [710, 445]
        evs.append(
            PunchEvent(
                event_id=f"R01-E{idx:04d}",
                actor="boxer_B",
                hand_side="left",
                hand_role="lead",
                punch_type="straight",
                lead_subtype="jab_flick",
                onset_ms=int((t_end - 6) * 1000 / fps),
                peak_ms=int((t_end - 3) * 1000 / fps),
                end_ms=int(t_end * 1000 / fps),
            )
        )

    stance = resolve_stance_timeline(poses, fps=fps, start_ms=0)
    def_evs = detect_defense_and_guard_events(
        poses,
        evs,
        fps=fps,
        start_ms=0,
        round_number=1,
        per_frame_lead_hand=stance.per_frame_lead_hand,
    )
    kinds_a = {d.kind for d in def_evs if d.actor == "boxer_A"}
    kinds_b = {d.kind for d in def_evs if d.actor == "boxer_B"}
    assert "guard_drop" in kinds_a
    assert "head_snap" in kinds_a
    assert "duck" in kinds_a
    assert "retract_low" in kinds_b

    habits = aggregate_habit_patterns(
        evs,
        def_evs,
        poses,
        boxer_names={"boxer_A": "黑金小哥", "boxer_B": "灰衣费城壳"},
    )
    by_key = {(h.actor, h.kind): h for h in habits}
    assert ("boxer_A", "rear_guard_drop_on_advance") in by_key
    assert by_key[("boxer_A", "rear_guard_drop_on_advance")].punished_count >= 1
    assert ("boxer_B", "jab_retract_to_waist") in by_key
    assert by_key[("boxer_B", "jab_retract_to_waist")].count == 2


def test_shirt_color_matching_and_static_spectator_penalty() -> None:
    """穿衣业余赛应通过 shirt_color 区分拳手，且静止不动的场边观众不应抢占移动拳手的槽位。"""

    prof_a = parse_color_profile("黑色上衣黑色短裤", shirt_color="black")
    prof_b = parse_color_profile("白色上衣灰色短裤", shirt_color="white")
    assert prof_a.shirt_color == "black"
    assert prof_b.shirt_color == "white"

    # 构造 40 帧：拳手 A（黑衣，持续左右移动）、拳手 B（白衣，持续移动）+ 一名穿黑衣但完全静止的场边观众
    dets_per_frame: list[list[FrameDetection]] = []
    sc = np.full(NUM_HALPE_KPTS, 0.88, dtype=np.float32)
    for t in range(40):
        ax = 420.0 + 4.0 * t
        bx = 780.0 - 3.0 * t
        k_a = np.zeros((NUM_HALPE_KPTS, 2), dtype=np.float32)
        k_a[:, 0] = ax
        k_a[:, 1] = 360.0
        k_b = np.zeros((NUM_HALPE_KPTS, 2), dtype=np.float32)
        k_b[:, 0] = bx
        k_b[:, 1] = 360.0
        k_spec = np.zeros((NUM_HALPE_KPTS, 2), dtype=np.float32)
        k_spec[:, 0] = 160.0  # 画面最左侧完全静止的观众
        k_spec[:, 1] = 360.0

        dets_per_frame.append(
            [
                FrameDetection(
                    bbox=np.array([120, 260, 200, 560], dtype=np.float32),
                    kpt=k_spec,
                    score=sc,
                    center=np.array([160.0, 360.0], dtype=np.float32),
                    color_a=0.85,
                    color_b=0.05,
                ),
                FrameDetection(
                    bbox=np.array([ax - 45, 250, ax + 45, 570], dtype=np.float32),
                    kpt=k_a,
                    score=sc,
                    center=np.array([ax, 360.0], dtype=np.float32),
                    color_a=0.82,
                    color_b=0.05,
                ),
                FrameDetection(
                    bbox=np.array([bx - 45, 250, bx + 45, 570], dtype=np.float32),
                    kpt=k_b,
                    score=sc,
                    center=np.array([bx, 360.0], dtype=np.float32),
                    color_a=0.05,
                    color_b=0.85,
                ),
            ]
        )

    poses, bboxes, _ = track_and_bind_boxers(
        dets_per_frame,
        frame_width=1920,
        frame_height=1080,
    )
    # 移动中的黑衣拳手 A 应被绑定到 slot 0（x >= 400），绝不是静止在 x=160 的场边观众
    valid_a = bboxes[:, 0, 2] > bboxes[:, 0, 0]
    cx_a = 0.5 * (bboxes[valid_a, 0, 0] + bboxes[valid_a, 0, 2])
    assert float(np.median(cx_a)) >= 400.0


def test_recall_occluded_punches_from_head_snap() -> None:
    """遮挡感知逆向召回：攻方手臂被背身遮挡时，未绑定的强 head_snap 应逆向补回头部命中拳。"""

    fps = 25.0
    poses = _make_base_poses(50)
    # 双方贴近交锋（opp_dist <= 2.4 躯干尺度）并有微动
    poses[:, 1, :, 0] -= 80.0
    for t in range(50):
        poses[t, 0, :, 0] += 3.0 * np.sin(t * 1.0)
        poses[t, 1, :, 0] += 3.0 * np.cos(t * 1.0)

    # t=25 时 Boxer A 头部受击瞬时后仰（向 -x 甩出）
    for k in range(25, 29):
        poses[k, 0, HALPE_NOSE, :2] = [465.0, 318.0]
    # 模拟攻方 Boxer B 前臂被背身严重遮挡（关键点置信度极低）
    for k in range(18, 29):
        poses[k, 1, HALPE_L_ELBOW, 2] = 0.10
        poses[k, 1, HALPE_L_WRIST, 2] = 0.10
        poses[k, 1, HALPE_R_ELBOW, 2] = 0.10
        poses[k, 1, HALPE_R_WRIST, 2] = 0.10

    stance = resolve_stance_timeline(poses, fps=fps, start_ms=0)
    def_evs = detect_defense_and_guard_events(
        poses,
        [],
        fps=fps,
        start_ms=0,
        round_number=1,
        per_frame_lead_hand=stance.per_frame_lead_hand,
    )
    snaps = [d for d in def_evs if d.actor == "boxer_A" and d.kind == "head_snap"]
    assert snaps, "应检出受击方头部瞬时后仰"

    recalled = recall_occluded_punches_from_head_snap(
        poses,
        [],
        def_evs,
        fps=fps,
        start_ms=0,
        round_number=1,
        per_frame_lead_hand=stance.per_frame_lead_hand,
    )
    assert len(recalled) >= 1
    ev = recalled[0]
    assert ev.actor == "boxer_B"
    assert ev.outcome == "landed"
    assert ev.target == "head"
    assert ev.visibility == "poor"
    assert ev.punch_type == "unknown"  # 遮挡严重时诚实弃权拳型
    assert "recalled_via_victim_head_snap" in ev.notes
    assert any(d.related_punch_id == ev.event_id for d in snaps)
