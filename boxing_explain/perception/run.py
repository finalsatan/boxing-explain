"""M7：感知层全流程编排（读取原帧 → 切镜头检测 → M1/M2/M3/M4/M5/M6 → 落盘 perception.json + poses.npz）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from ..schemas import Fighter, RoundPerception
from .action_model import SkeletonActionClassifier, fuse_rule_and_model
from .contact import enrich_events_with_contact
from .defense_guard import (
    aggregate_habit_patterns,
    detect_defense_and_guard_events,
    recall_occluded_punches_from_head_snap,
)
from .pose import (
    HalpePoseExtractor,
    detect_active_pillarbox_x,
    fix_temporal_lr_swaps,
    pose_backend_available,
    smooth_poses_one_euro,
)
from .punch_spotter import detect_frozen_frames, spot_punches
from .stance import resolve_stance_timeline
from .tracking import (
    BoxerColorProfile,
    FrameDetection,
    filter_ring_detections,
    parse_color_profile,
    track_and_bind_boxers,
)


def _sha256_file_head(path: Path, max_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        remaining = max_bytes
        while remaining > 0:
            chunk = f.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    h.update(str(path.stat().st_size).encode("ascii"))
    return h.hexdigest()


def _detect_cut_from_small_gray(prev_g: np.ndarray | None, cur_g: np.ndarray, threshold: float = 34.0) -> bool:
    if prev_g is None or prev_g.shape != cur_g.shape:
        return False
    mad = float(np.mean(np.abs(cur_g.astype(np.float32) - prev_g.astype(np.float32))))
    return mad >= threshold


def perceive_round(
    video_path: Path,
    *,
    round_number: int,
    start_s: float,
    end_s: float,
    fighters: list[Fighter],
    out_perception_json: Path,
    cache_perception_dir: Path,
    time_offset_s: float = 0.0,
    pose_mode: str = "balanced",
    device: str = "cpu",
    action_model_path: Path | None = None,
    use_cache_poses: bool = True,
    log: Callable[[str], None] = print,
) -> RoundPerception:
    """运行单回合确定性感知层并落盘 perception.json + poses.npz + tracks.npz。"""

    video_path = Path(video_path)
    out_perception_json = Path(out_perception_json)
    cache_perception_dir = Path(cache_perception_dir)
    cache_perception_dir.mkdir(parents=True, exist_ok=True)
    out_perception_json.parent.mkdir(parents=True, exist_ok=True)

    poses_npz = cache_perception_dir / "poses.npz"
    tracks_npz = cache_perception_dir / "tracks.npz"

    clip_start_s = max(0.0, float(start_s) - float(time_offset_s))
    clip_end_s = max(clip_start_s + 0.5, float(end_s) - float(time_offset_s))
    start_ms = int(round(start_s * 1000.0))
    end_ms = int(round(end_s * 1000.0))

    src_sha = _sha256_file_head(video_path) if video_path.exists() else ""

    f_a = fighters[0] if len(fighters) >= 1 else Fighter(name="boxer_A", appearance="")
    f_b = fighters[1] if len(fighters) >= 2 else Fighter(name="boxer_B", appearance="")
    prof_a = parse_color_profile(f_a.appearance, trunk_color=f_a.trunk_color, glove_color=f_a.glove_color)
    prof_b = parse_color_profile(f_b.appearance, trunk_color=f_b.trunk_color, glove_color=f_b.glove_color)
    boxer_names = {"boxer_A": f_a.name, "boxer_B": f_b.name}

    priors: dict[str, Literal["orthodox", "southpaw", "switch", "unknown"]] = {
        "boxer_A": f_a.stance,
        "boxer_B": f_b.stance,
    }

    poses: np.ndarray
    bboxes: np.ndarray
    fps: float
    scene_cuts: list[int]
    pose_model_tag = f"rtmpose-halpe26-{pose_mode}@{device}"
    active_x = (0, 0)

    # 尝试复用同源缓存 poses.npz（避免修改规则/融合模型时重跑姿态推理）
    loaded_cache = False
    if use_cache_poses and poses_npz.exists() and tracks_npz.exists():
        try:
            pdata = np.load(poses_npz, allow_pickle=False)
            tdata = np.load(tracks_npz, allow_pickle=False)
            cached_sha = str(pdata["source_sha256"].item()) if "source_sha256" in pdata else ""
            cached_s = int(pdata["start_ms"].item()) if "start_ms" in pdata else -1
            cached_e = int(pdata["end_ms"].item()) if "end_ms" in pdata else -1
            if cached_sha == src_sha and abs(cached_s - start_ms) <= 100 and abs(cached_e - end_ms) <= 100:
                poses = pdata["poses"].astype(np.float32)
                fps = float(pdata["fps"].item())
                bboxes = tdata["bboxes"].astype(np.float32)
                scene_cuts = [int(x) for x in tdata["scene_cuts"].tolist()]
                pose_model_tag = str(pdata["model_tag"].item()) if "model_tag" in pdata else pose_model_tag
                loaded_cache = True
                log(f"  [perceive] 复用缓存姿态：{poses_npz.name}（{poses.shape[0]} 帧 @ {fps:.2f}fps）")
        except Exception:  # noqa: BLE001
            loaded_cache = False

    if not loaded_cache:
        if not pose_backend_available():
            raise RuntimeError(
                "未安装姿态推理依赖（rtmlib / onnxruntime / opencv-python-headless）。"
                "请用 `uv run --offline --no-project --python 3.12 --with rtmlib --with onnxruntime "
                "--with opencv-python-headless ...` 运行 perceive。"
            )
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频：{video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        start_frame = max(0, int(round(clip_start_s * fps)))
        end_frame = int(round(clip_end_s * fps))
        total_target = max(1, end_frame - start_frame)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        extractor = HalpePoseExtractor(mode=pose_mode, device=device)
        pose_model_tag = extractor.model_tag

        log(
            f"  [perceive] R{round_number:02d} 提取 Halpe-26 姿态：{start_s:.1f}s–{end_s:.1f}s"
            f"（预计 {total_target} 帧 @ {fps:.2f}fps，A={prof_a.trunk_color}, B={prof_b.trunk_color}）"
        )

        frame_dets: list[list[FrameDetection]] = []
        scene_cuts = []
        prev_gray: np.ndarray | None = None
        detected_active: tuple[int, int] | None = None

        f_idx = 0
        while f_idx < total_target:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if detected_active is None:
                detected_active = detect_active_pillarbox_x(frame_bgr)
                active_x = detected_active
                if active_x != (0, frame_w):
                    log(f"  [perceive] 检测到 4:3 黑边，有效画幅 x=[{active_x[0]}, {active_x[1]}]")

            # 轻量切镜头检测（64x36 灰度）
            roi_cut = frame_bgr[:, active_x[0] : active_x[1]] if active_x[1] > active_x[0] else frame_bgr
            small_g = cv2.cvtColor(cv2.resize(roi_cut, (64, 36)), cv2.COLOR_BGR2GRAY)
            if _detect_cut_from_small_gray(prev_gray, small_g):
                scene_cuts.append(f_idx)
            prev_gray = small_g

            bbs, kpts, scores = extractor.infer(frame_bgr, active_x=active_x)
            dets = filter_ring_detections(
                bbs,
                kpts,
                scores,
                frame_width=frame_w,
                frame_height=frame_h,
                active_x=active_x,
                frame_bgr=frame_bgr,
                profile_a=prof_a,
                profile_b=prof_b,
            )
            frame_dets.append(dets)
            f_idx += 1
            if f_idx % 250 == 0 or f_idx == total_target:
                log(f"  [perceive] 进度 {f_idx}/{total_target} 帧（切镜头={len(scene_cuts)}）")

        cap.release()

        # M1：跨帧追踪 + 外观身份绑定
        raw_poses, bboxes, diag = track_and_bind_boxers(
            frame_dets,
            frame_width=frame_w,
            frame_height=frame_h,
            scene_cuts=scene_cuts,
        )
        # M2 后处理：背身左右互换纠错 + One-Euro 平滑
        fixed_poses, n_swaps = fix_temporal_lr_swaps(raw_poses, scene_cuts=scene_cuts)
        poses = smooth_poses_one_euro(fixed_poses, fps=fps, scene_cuts=scene_cuts)

        log(
            f"  [perceive] 追踪完成：A覆盖={diag['boxer_A_coverage']:.1%}，"
            f"B覆盖={diag['boxer_B_coverage']:.1%}，左右纠错={n_swaps} 帧"
        )

        np.savez_compressed(
            poses_npz,
            poses=poses,
            fps=np.array(fps, dtype=np.float32),
            start_ms=np.array(start_ms, dtype=np.int64),
            end_ms=np.array(end_ms, dtype=np.int64),
            frame_w=np.array(frame_w, dtype=np.int32),
            frame_h=np.array(frame_h, dtype=np.int32),
            source_sha256=np.array(src_sha),
            model_tag=np.array(pose_model_tag),
        )
        np.savez_compressed(
            tracks_npz,
            bboxes=bboxes,
            active_x=np.array(active_x, dtype=np.int32),
            scene_cuts=np.array(scene_cuts, dtype=np.int32),
            diagnostics=np.array(json.dumps(diag, ensure_ascii=False)),
        )

    # M3：站架与前后手解算
    stance_res = resolve_stance_timeline(
        poses,
        fps=fps,
        start_ms=start_ms,
        priors=priors,
    )

    frozen_mask = detect_frozen_frames(poses)
    frozen_ratio = round(float(np.mean(frozen_mask)), 4) if frozen_mask.size else 0.0

    # M4：生物力学出拳检测与前手子类规则分类（自动跳过定格/暂停帧）
    events = spot_punches(
        poses,
        fps=fps,
        start_ms=start_ms,
        round_number=round_number,
        per_frame_lead_hand=stance_res.per_frame_lead_hand,
        scene_cuts=scene_cuts,
    )

    # M6：目标与命中三路判定
    events = enrich_events_with_contact(
        events,
        poses,
        fps=fps,
        start_ms=start_ms,
        audio_video_path=video_path,
        time_offset_s=time_offset_s,
    )

    # M5：可选融合已训练的骨架动作模型（含直线臂几何护栏）
    models_map = {"pose": pose_model_tag, "action": "biomech-rule@2"}
    if action_model_path is not None and Path(action_model_path).exists():
        clf = SkeletonActionClassifier.load(Path(action_model_path))
        events = fuse_rule_and_model(events, poses, clf, fps=fps, start_ms=start_ms)
        models_map["action"] = f"rule@2+{clf.model_tag}"

    # P1：防守、抱架掉落、低收手与受击头部后仰检测（同步反哺命中判定）
    defense_events = detect_defense_and_guard_events(
        poses,
        events,
        fps=fps,
        start_ms=start_ms,
        round_number=round_number,
        per_frame_lead_hand=stance_res.per_frame_lead_hand,
        scene_cuts=scene_cuts,
        frozen_mask=frozen_mask,
    )

    # P1.5：遮挡感知逆向召回（利用未绑定的高强度 head_snap 补全背身遮挡漏检的头部命中拳）
    events = recall_occluded_punches_from_head_snap(
        poses,
        events,
        defense_events,
        fps=fps,
        start_ms=start_ms,
        round_number=round_number,
        per_frame_lead_hand=stance_res.per_frame_lead_hand,
        scene_cuts=scene_cuts,
        frozen_mask=frozen_mask,
    )

    # P2：跨事件习惯漏洞与体能衰减聚合
    habit_patterns = aggregate_habit_patterns(
        events,
        defense_events,
        poses,
        boxer_names=boxer_names,
    )

    # 保留已有 perception.json 中的人工复核结论（按 peak_ms 就近匹配 <= 150ms）
    if out_perception_json.exists():
        try:
            old = RoundPerception.model_validate_json(out_perception_json.read_text(encoding="utf-8"))
            verified_old = [e for e in old.events if e.human_verified]
            for ve in verified_old:
                for ev in events:
                    if ev.actor == ve.actor and ev.hand_side == ve.hand_side and abs(ev.peak_ms - ve.peak_ms) <= 150:
                        ev.punch_type = ve.punch_type
                        ev.lead_subtype = ve.lead_subtype
                        ev.hand_role = ve.hand_role
                        ev.target = ve.target
                        ev.outcome = ve.outcome
                        ev.source = "human"
                        ev.human_verified = True
                        ev.notes = ve.notes
                        break
        except Exception:  # noqa: BLE001
            pass

    perception = RoundPerception(
        schema_version="perception@2",
        round_number=round_number,
        fps=round(fps, 3),
        start_ms=start_ms,
        end_ms=end_ms,
        source_sha256=src_sha,
        boxer_names=boxer_names,
        models=models_map,
        stance_timeline=stance_res.spans,
        events=events,
        defense_events=defense_events,
        habit_patterns=habit_patterns,
        frozen_frame_ratio=frozen_ratio,
        cache_tracks_path=str(tracks_npz),
        cache_poses_path=str(poses_npz),
    )
    out_perception_json.write_text(perception.model_dump_json(indent=2), encoding="utf-8")
    log(
        f"  [perceive] 落盘 {out_perception_json}（出拳={len(events)}，防守/抱架/后仰={len(defense_events)}，"
        f"习惯模式={len(habit_patterns)}，暂停帧={frozen_ratio:.1%}）"
    )
    return perception
