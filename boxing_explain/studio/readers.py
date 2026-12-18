"""Boxing Studio 只读视图聚合器（比赛档案 / 英文原声解说 / 动作识别与物理实测检视）。

纯读取函数，无 HTTP 或子进程副作用；对缺失或损坏的可选资产文件均优雅降级，不抛出 500。
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Literal

from ..download import Cue, load_subtitles
from ..fact_extractor import load_round_facts
from ..pipeline import FightPaths
from ..pose_chirality import pose_backend_available
from ..schemas import RoundAnalysis, RoundPhysicalFacts
from .status import (
    _active_moments_indexed,
    _beat_physics_dict,
    _match_beat_facts,
    _match_moment_facts,
    _media_url,
    _rel_to_root,
    _resolve_moment_fact_urls,
)

AlignmentStatus = Literal["aligned", "shifted", "missing_vtt"]

_META_KEYS = ("date", "weight_class", "youtube_id", "youtube_url", "uploader", "tts_voice")
_TOKEN_SPLIT_RE = re.compile(r"[\s()（）·.,/\\\-_:;]+")
_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png"})

_FRAME_GROUP_ORDER: list[tuple[str, str]] = [
    ("coarse", "粗扫帧 (coarse)"),
    ("fine_8fps", "8fps 精扫帧 (fine_8fps)"),
    ("12fps", "12fps 精看帧 (12fps)"),
    ("step_25fps", "25fps 分拍帧 (step_25fps)"),
    ("inspect_25fps", "25fps 目检帧 (inspect_25fps)"),
    ("fact_check", "核验帧 (fact_check)"),
    ("rulers", "标尺帧 (rulers)"),
]
_FRAME_GROUP_LABELS = dict(_FRAME_GROUP_ORDER)


def _read_json_dict(path: Path, errors: list[str] | None = None, label: str = "") -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        if errors is not None:
            errors.append(f"{label or path.name}: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(data, dict):
        if errors is not None:
            errors.append(f"{label or path.name}: expected JSON object")
        return None
    return data


def _name_tokens(name: str) -> set[str]:
    return {tok for tok in _TOKEN_SPLIT_RE.split(name.lower()) if len(tok) >= 2}


def _match_seg_fighter(name: str, seg_fighters: list[dict[str, Any]]) -> dict[str, Any] | None:
    needle = name.strip().lower()
    if not needle:
        return None
    needle_tokens = _name_tokens(needle)
    for sf in seg_fighters:
        cand = str(sf.get("name") or "").strip().lower()
        if not cand:
            continue
        if needle == cand or needle in cand or cand in needle:
            return sf
        if needle_tokens and (needle_tokens & _name_tokens(cand)):
            return sf
    return None


def _as_str_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(item) for item in val if item is not None]


def load_fight_dossier(paths: FightPaths) -> dict[str, Any]:
    """聚合比赛级背景档案（context.json + segmentation.json + fight.json + references/*.md）。"""
    errors: list[str] = []
    ctx_data = _read_json_dict(paths.context_json, errors, "context.json") or {}
    seg_data = _read_json_dict(paths.segmentation_json, errors, "segmentation.json") or {}
    fight_data = _read_json_dict(paths.fight_meta, errors, "fight.json") or {}

    match_obj = ctx_data.get("match") if isinstance(ctx_data.get("match"), dict) else {}
    title = str(
        fight_data.get("title")
        or match_obj.get("title")
        or ctx_data.get("match_title")
        or paths.slug
    )
    meta = {k: fight_data[k] for k in _META_KEYS if k in fight_data}

    seg_fighters = [
        f for f in (seg_data.get("fighters") if isinstance(seg_data.get("fighters"), list) else [])
        if isinstance(f, dict)
    ]
    ctx_fighters = [
        f for f in (ctx_data.get("fighters") if isinstance(ctx_data.get("fighters"), list) else [])
        if isinstance(f, dict)
    ]

    fighters: list[dict[str, Any]] = []
    if ctx_fighters:
        for cf in ctx_fighters:
            merged = dict(cf)
            matched = _match_seg_fighter(str(cf.get("name") or ""), seg_fighters)
            if matched is not None:
                if not merged.get("appearance") and matched.get("appearance"):
                    merged["appearance"] = matched["appearance"]
                if not merged.get("stance") and matched.get("stance"):
                    merged["stance"] = matched["stance"]
            merged.setdefault("appearance", "")
            fighters.append(merged)
    else:
        for sf in seg_fighters:
            entry = dict(sf)
            entry.setdefault("appearance", "")
            fighters.append(entry)

    references: list[dict[str, Any]] = []
    ref_dir = paths.fight_dir / "references"
    if ref_dir.is_dir():
        for md in sorted(p for p in ref_dir.glob("*.md") if p.is_file()):
            references.append(
                {
                    "name": md.name,
                    "path": _rel_to_root(md, paths.root),
                    "url": _media_url(md, paths.root),
                    "size_bytes": md.stat().st_size,
                }
            )

    return {
        "slug": paths.slug,
        "title": title,
        "match": match_obj,
        "meta": meta,
        "fighters": fighters,
        "tactical_storylines": _as_str_list(ctx_data.get("tactical_storylines")),
        "chat_hooks": _as_str_list(ctx_data.get("chat_hooks")),
        "sources": _as_str_list(ctx_data.get("sources")),
        "references": references,
        "errors": errors,
    }


def _clean_vtt_cues(raw_cues: list[Cue]) -> list[Cue]:
    """清理滚动 VTT 字幕：实体反转义、压平空白、去除连续重复与前缀重叠。"""
    cleaned: list[Cue] = []
    prev_text = ""
    for cue in raw_cues:
        text = " ".join(html.unescape(cue.text).split())
        if not text:
            continue
        if prev_text:
            if text == prev_text:
                continue
            if text.startswith(prev_text):
                delta = text[len(prev_text) :].strip()
                if not delta:
                    continue
                prev_text = text
                text = delta
            else:
                prev_text = text
        else:
            prev_text = text
        if cleaned and text == cleaned[-1].text:
            continue
        cleaned.append(Cue(start=cue.start, end=cue.end, text=text))
    return cleaned


def _resolve_round_range(
    paths: FightPaths,
    round_num: int,
    round_start: float | None,
    round_end: float | None,
) -> tuple[float | None, float | None]:
    if round_start is not None and round_end is not None:
        return round_start, round_end

    seg_data = _read_json_dict(paths.segmentation_json)
    if seg_data and isinstance(seg_data.get("rounds"), list):
        for r in seg_data["rounds"]:
            if isinstance(r, dict) and r.get("number") == round_num:
                rs = r.get("start")
                re_ = r.get("end")
                if isinstance(rs, (int, float)) and isinstance(re_, (int, float)):
                    return (
                        round_start if round_start is not None else float(rs),
                        round_end if round_end is not None else float(re_),
                    )

    ana_data = _read_json_dict(paths.round_analysis(round_num))
    if ana_data:
        rs = ana_data.get("start")
        re_ = ana_data.get("end")
        if isinstance(rs, (int, float)) and isinstance(re_, (int, float)):
            return (
                round_start if round_start is not None else float(rs),
                round_end if round_end is not None else float(re_),
            )

    return round_start, round_end


def load_round_commentary(
    paths: FightPaths,
    round_num: int,
    *,
    round_start: float | None = None,
    round_end: float | None = None,
) -> dict[str, Any]:
    """聚合单回合英文原声解说笔记与清洗后的 VTT 字幕时间窗，并检测 VTT 时间轴偏移。"""
    notes_data = _read_json_dict(paths.round_commentary_notes(round_num)) or {}
    commentators = _as_str_list(notes_data.get("commentators"))
    raw_notes = [
        dict(n)
        for n in (notes_data.get("notes") if isinstance(notes_data.get("notes"), list) else [])
        if isinstance(n, dict)
    ]

    r_start, r_end = _resolve_round_range(paths, round_num, round_start, round_end)

    raw_cues = load_subtitles(paths.fight_dir)
    if not raw_cues and paths.cache_dir.is_dir():
        raw_cues = load_subtitles(paths.cache_dir)
    cues = _clean_vtt_cues(raw_cues)

    note_ts = [float(n["t"]) for n in raw_notes if isinstance(n.get("t"), (int, float))]

    alignment_status: AlignmentStatus
    subtitle_offset_s: float | None
    vtt_window: list[float] | None
    vtt_cues: list[dict[str, Any]]

    if not cues:
        alignment_status = "missing_vtt"
        subtitle_offset_s = None
        vtt_window = None
        vtt_cues = []
    elif note_ts and r_start is not None and r_end is not None:
        t_min = min(note_ts)
        t_max = max(note_ts)
        if t_min >= r_start - 90.0 and t_max <= r_end + 120.0:
            alignment_status = "aligned"
            subtitle_offset_s = 0.0
            win_start = max(0.0, r_start - 10.0)
            win_end = r_end + 45.0
        else:
            alignment_status = "shifted"
            subtitle_offset_s = round(t_min - r_start, 1)
            win_start = max(0.0, t_min - 25.0)
            win_end = t_max + 45.0
        vtt_window = [round(win_start, 2), round(win_end, 2)]
        vtt_cues = [
            {"start": round(c.start, 3), "end": round(c.end, 3), "text": c.text}
            for c in cues
            if c.end >= win_start and c.start <= win_end
        ]
    elif r_start is not None and r_end is not None:
        alignment_status = "aligned"
        subtitle_offset_s = 0.0
        win_start = max(0.0, r_start - 10.0)
        win_end = r_end + 45.0
        vtt_window = [round(win_start, 2), round(win_end, 2)]
        vtt_cues = [
            {"start": round(c.start, 3), "end": round(c.end, 3), "text": c.text}
            for c in cues
            if c.end >= win_start and c.start <= win_end
        ]
    else:
        alignment_status = "aligned"
        subtitle_offset_s = None
        vtt_window = None
        vtt_cues = []

    can_seek = alignment_status == "aligned" and r_start is not None
    notes = [{**n, "can_seek_source": can_seek} for n in raw_notes]

    return {
        "round": round_num,
        "commentators": commentators,
        "notes": notes,
        "alignment_status": alignment_status,
        "subtitle_offset_s": subtitle_offset_s,
        "round_range": [r_start, r_end] if (r_start is not None and r_end is not None) else None,
        "vtt_window": vtt_window,
        "vtt_cues": vtt_cues,
        "vtt_total_count": len(cues),
    }


def _scan_manifests(round_cache: Path) -> list[dict[str, Any]]:
    manifests_root = round_cache / "manifests"
    if not manifests_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for subdir in sorted(p for p in manifests_root.iterdir() if p.is_dir()):
        mp = subdir / "manifest.json"
        data = _read_json_dict(mp)
        if data is None:
            continue
        frames_field = data.get("frames")
        frame_count = (
            int(data["effective_count"])
            if isinstance(data.get("effective_count"), int)
            else (len(frames_field) if isinstance(frames_field, list) else 0)
        )
        target_fps = data.get("requested_fps")
        if target_fps is None:
            target_fps = data.get("target_fps")
        out.append(
            {
                "manifest_id": str(data.get("manifest_id") or subdir.name),
                "target_fps": target_fps,
                "frame_count": frame_count,
                "start_ms": data.get("start_ms"),
                "end_ms": data.get("end_ms"),
                "crop_bbox": data.get("crop_bbox"),
            }
        )
    return out


def _scan_frame_groups(round_cache: Path, root: Path) -> list[dict[str, Any]]:
    frames_root = round_cache / "frames"
    if not frames_root.is_dir():
        return []

    subdirs = {p.name: p for p in frames_root.iterdir() if p.is_dir() and not p.name.startswith(".")}
    ordered_names: list[str] = [name for name, _ in _FRAME_GROUP_ORDER if name in subdirs]
    ordered_names.extend(sorted(name for name in subdirs if name not in _FRAME_GROUP_LABELS))

    groups: list[dict[str, Any]] = []
    for name in ordered_names:
        sub = subdirs[name]
        imgs = sorted(
            p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if not imgs:
            continue
        groups.append(
            {
                "group": name,
                "label": _FRAME_GROUP_LABELS.get(name, name),
                "count": len(imgs),
                "frames": [
                    {
                        "name": img.name,
                        "url": _media_url(img, root),
                        "path": _rel_to_root(img, root),
                    }
                    for img in imgs
                ],
            }
        )
    return groups


def load_round_inspection(
    paths: FightPaths,
    round_num: int,
    *,
    analysis: RoundAnalysis | None = None,
    facts: RoundPhysicalFacts | None = None,
) -> dict[str, Any]:
    """聚合单回合动作识别证据、Agentic 轨迹、物理实测与逐帧检视素材。"""
    rc = paths.round_cache(round_num)

    if analysis is None:
        ap = paths.round_analysis(round_num)
        if ap.is_file():
            try:
                analysis = RoundAnalysis.model_validate_json(ap.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                analysis = None

    if facts is None:
        try:
            facts = load_round_facts(rc)
        except Exception:  # noqa: BLE001
            facts = None

    agentic_trace = _read_json_dict(rc / "agentic_trace.json")
    manifests = _scan_manifests(rc)
    frame_groups = _scan_frame_groups(rc, paths.root)

    moments_out: list[dict[str, Any]] = []
    if analysis is not None:
        for raw_idx, n_idx in _active_moments_indexed(analysis):
            m = analysis.moments[raw_idx]
            mf = _match_moment_facts(analysis, raw_idx, facts)
            slow8x_url, audio_1x_url = _resolve_moment_fact_urls(mf, rc, paths.root)

            beats_out: list[dict[str, Any]] = []
            for b_idx, b in enumerate(m.beats, 1):
                bf = _match_beat_facts(b, b_idx, mf)
                beats_out.append(
                    {
                        "beat_index": b_idx,
                        "key": f"moment_{n_idx:02d}_b{b_idx:02d}",
                        "mode": b.mode,
                        "start": b.start,
                        "end": b.end,
                        "play_speed": b.play_speed,
                        "text": b.text,
                        "actor": b.actor or m.actor,
                        "hand": b.hand,
                        "power_level": b.power_level,
                        "torso_view": b.torso_view,
                        "stationary_guard_hand": b.stationary_guard_hand,
                        "hand_verified": b.hand_verified,
                        "claim_kind": b.claim_kind,
                        "feet_visible": b.feet_visible,
                        "fact_ids": list(b.fact_ids),
                        "annotations_count": len(b.annotations),
                        "physics": _beat_physics_dict(b, bf),
                    }
                )

            moments_out.append(
                {
                    "index": n_idx,
                    "raw_index": raw_idx,
                    "title": m.title,
                    "category": m.category,
                    "actor": m.actor,
                    "start": m.start,
                    "end": m.end,
                    "key_time": m.key_time,
                    "confidence": m.confidence,
                    "techniques": list(m.techniques),
                    "setup_cause": m.setup_cause,
                    "practical_drill": m.practical_drill,
                    "teaching_point": m.teaching_point,
                    "evidence_refs": list(m.evidence_refs),
                    "manifest_id": m.manifest_id,
                    "reobserve_count": m.reobserve_count,
                    "verified_facts": list(m.verified_facts),
                    "limitations": list(m.limitations),
                    "slow8x_url": slow8x_url,
                    "audio_1x_url": audio_1x_url,
                    "beats": beats_out,
                }
            )

    hud_overlays = (
        [ev.model_dump(mode="json") for ev in facts.hud_overlays]
        if facts is not None
        else []
    )

    return {
        "round": round_num,
        "pose_backend_available": bool(pose_backend_available()),
        "agentic_trace": agentic_trace,
        "manifests": manifests,
        "moments": moments_out,
        "frame_groups": frame_groups,
        "hud_overlays": hud_overlays,
    }


def load_round_perception_payload(paths: FightPaths, round_num: int) -> dict[str, Any]:
    """加载单回合感知层 perception.json + 统计摘要 + 骨骼叠加成片路径（供 Studio 复核面板）。"""

    from collections import Counter

    from ..schemas import RoundPerception

    pp = paths.round_perception(round_num)
    poses_npz = paths.round_perception_cache(round_num) / "poses.npz"
    skel_mp4 = paths.round_output(round_num, layout="landscape", skeleton_overlay=True)
    skel_url = _media_url(skel_mp4, paths.root) if skel_mp4.is_file() else None

    if not pp.is_file():
        return {
            "round": round_num,
            "exists": False,
            "has_poses": poses_npz.is_file(),
            "skeleton_video_url": skel_url,
            "perception": None,
            "summary": {"total": 0, "verified": 0, "unverified": 0, "conflicts": 0, "by_subtype": {}},
        }

    perc = RoundPerception.model_validate_json(pp.read_text(encoding="utf-8"))
    verified = sum(1 for e in perc.events if e.human_verified)
    conflicts = sum(1 for e in perc.events if "conflict" in (e.notes or ""))
    sub_counts = Counter(
        e.lead_subtype if (e.hand_role == "lead" and e.punch_type == "straight") else f"{e.hand_role}_{e.punch_type}"
        for e in perc.events
    )
    return {
        "round": round_num,
        "exists": True,
        "has_poses": poses_npz.is_file(),
        "skeleton_video_url": skel_url,
        "perception": perc.model_dump(mode="json"),
        "summary": {
            "total": len(perc.events),
            "verified": verified,
            "unverified": len(perc.events) - verified,
            "conflicts": conflicts,
            "by_subtype": dict(sub_counts),
        },
    }
