"""候选发现：覆盖优先滑窗、Temporal IoU 合并、pHash 重放去重与五维多样性排序。

对应设计文档 4.3 / 4.4 / 9.1 / 9.2 节：

* 先用 10 秒窗口、8 秒步长（重叠 2 秒）**覆盖优先**扫描，绝不只扫高光；
  末尾截断到区间终点，不产生空窗口，也不产生被前窗完全包含的冗余尾窗；
* ``temporal_iou`` 严格按设计文档公式实现；
* pHash（64-bit dHash）只作为疑似重放的**辅助**信号，保留 ``replay_suspected`` 而不做
  确定性拳手身份或命中推断；
* 合并保留全部 ``merge_provenance``，且当合并后跨度超过 ``max_span_ms``（默认 15s）时
  不再吞并，避免「一个候选吃掉整回合」；
* 排序是**指标而非概率**：``score = 0.30*visibility + 0.25*evidence_coverage +
  0.20*teaching_value + 0.15*completeness + 0.10*diversity``，候选不足时如实返回更少。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .knowledge import CandidateDraft, PotentialLevel, TopicTag, VisibilityLevel
from .schemas import RoundPerception

__all__ = [
    "CandidateSignals",
    "DEFAULT_WEIGHTS",
    "MergeProvenance",
    "MergedCandidate",
    "ScoredCandidate",
    "TOPIC_FAMILIES",
    "build_scan_windows",
    "hamming_distance",
    "image_dhash",
    "mark_suspected_replays",
    "merge_candidate_drafts",
    "rank_and_select_candidates",
    "temporal_iou",
]

#: 排序权重（设计文档 9.2）
DEFAULT_WEIGHTS: dict[str, float] = {
    "visibility": 0.30,
    "evidence_coverage": 0.25,
    "teaching_value": 0.20,
    "completeness": 0.15,
    "diversity": 0.10,
}

#: 5 个主题 → 4 个「维度家族」，用于贪心选择时的多样性激励
TOPIC_FAMILIES: dict[str, str] = {
    "punch": "offense",
    "combination": "offense",
    "counter": "offense",
    "body_work": "offense",
    "feint": "offense",
    "defense": "defense",
    "footwork": "footwork",
    "distance": "distance",
    "ring_control": "distance",
    "clinch": "distance",
}

#: 可见性的 0–4 rubric（unknown 记 0，避免「看不清」被算成中等可信）
VISIBILITY_RUBRIC: dict[str, float] = {
    "clear": 4.0,
    "partial": 3.0,
    "poor": 1.0,
    "unknown": 0.0,
}

_POTENTIAL_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2}
_VISIBILITY_ORDER: dict[str, int] = {"unknown": 0, "poor": 1, "partial": 2, "clear": 3}


# ---------------------------------------------------------------- 覆盖滑窗


def build_scan_windows(
    start_ms: int,
    end_ms: int,
    *,
    window_ms: int = 10_000,
    stride_ms: int = 8_000,
) -> list[tuple[int, int]]:
    """在半开区间 ``[start_ms, end_ms)`` 上生成覆盖优先的重叠滑窗。

    默认 10s 窗 / 8s 步长（重叠 2s，设计文档 4.3）。步长大于窗口会产生覆盖空洞，
    因此直接拒绝；末窗截断到 ``end_ms``，一旦覆盖到终点立即停止。
    """

    if start_ms < 0:
        raise ValueError("start_ms 不得为负")
    if end_ms <= start_ms:
        raise ValueError(f"end_ms（{end_ms}）必须大于 start_ms（{start_ms}）")
    if window_ms <= 0:
        raise ValueError("window_ms 必须为正")
    if stride_ms <= 0:
        raise ValueError("stride_ms 必须为正")
    if stride_ms > window_ms:
        raise ValueError(
            f"stride_ms（{stride_ms}）不得大于 window_ms（{window_ms}），否则会留下未覆盖空洞"
        )

    windows: list[tuple[int, int]] = []
    cursor = start_ms
    while cursor < end_ms:
        stop = min(cursor + window_ms, end_ms)
        if windows and stop <= windows[-1][1]:
            # 前一个窗口已经覆盖到这里：不产生完全被包含的冗余尾窗
            break
        windows.append((cursor, stop))
        if stop >= end_ms:
            break
        cursor += stride_ms
    return windows


# ---------------------------------------------------------------- Temporal IoU


def temporal_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """``max(0, min(e1,e2)-max(s1,s2)) / (max(e1,e2)-min(s1,s2))``。"""

    if a_end <= a_start or b_end <= b_start:
        raise ValueError("区间必须满足 end > start")
    intersection = min(a_end, b_end) - max(a_start, b_start)
    if intersection <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return intersection / union


# ---------------------------------------------------------------- pHash 重放辅助


def image_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """64-bit 差分感知哈希（纯 Pillow + numpy）：对水平相邻像素做大小比较。"""

    if hash_size < 1:
        raise ValueError("hash_size 必须 >= 1")
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    differences = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for bit in differences.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    if h1 < 0 or h2 < 0:
        raise ValueError("哈希值必须为非负整数")
    return int((h1 ^ h2).bit_count())


def _resolve_keyframe(
    frame_lookup: Mapping[object, Image.Image], index: int, draft: CandidateDraft
) -> Image.Image | None:
    """关键帧可按候选序号或首个证据别名提供。"""

    for key in (index, draft.evidence_aliases[0] if draft.evidence_aliases else None):
        if key is None:
            continue
        image = frame_lookup.get(key)  # type: ignore[arg-type]
        if image is not None:
            return image
    return None


def mark_suspected_replays(
    candidates: Sequence[CandidateDraft],
    frame_lookup: Mapping[object, Image.Image],
    *,
    max_hamming: int = 8,
    min_time_gap_ms: int = 15_000,
) -> list[CandidateDraft]:
    """用关键帧 dHash 辅助标记疑似重放（只标记，不删除、不推理身份）。

    仅当后出现的候选与更早候选**不重叠**且间隔超过 ``min_time_gap_ms``、
    且关键帧汉明距离 ``<= max_hamming`` 时，才把后者标为 ``replay_suspected``。
    """

    if max_hamming < 0:
        raise ValueError("max_hamming 不得为负")
    if min_time_gap_ms < 0:
        raise ValueError("min_time_gap_ms 不得为负")

    updated = [draft.model_copy(deep=True) for draft in candidates]
    hashes: dict[int, int] = {}
    for index, draft in enumerate(updated):
        image = _resolve_keyframe(frame_lookup, index, draft)
        if image is not None:
            hashes[index] = image_dhash(image)

    for later_index in range(len(updated)):
        later_hash = hashes.get(later_index)
        if later_hash is None:
            continue
        later = updated[later_index]
        for earlier_index in range(later_index):
            earlier_hash = hashes.get(earlier_index)
            if earlier_hash is None:
                continue
            earlier = updated[earlier_index]
            gap_ms = later.start_ms - earlier.end_ms
            if gap_ms > min_time_gap_ms and (
                hamming_distance(earlier_hash, later_hash) <= max_hamming
            ):
                later.replay_suspected = True
                break
    return updated


# ---------------------------------------------------------------- 候选合并


class MergeProvenance(BaseModel):
    """归并审计：原始草稿序号/区间与阈值，一律保留，不丢 provenance。"""

    model_config = ConfigDict(extra="forbid")

    draft_indices: list[int] = Field(min_length=1)
    spans: list[tuple[int, int]] = Field(min_length=1)
    merge_iou: float = Field(ge=0.0, le=1.0)
    max_span_ms: int = Field(gt=0)


class MergedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    start_ms: int = Field(ge=0)
    end_ms: int
    topic_tags: list[TopicTag] = Field(default_factory=list)
    potential: PotentialLevel = "medium"
    visibility: VisibilityLevel = "unknown"
    evidence_aliases: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    replay_suspected: bool = False
    merge_provenance: MergeProvenance

    @model_validator(mode="after")
    def _check(self) -> "MergedCandidate":
        if self.end_ms <= self.start_ms:
            raise ValueError(f"end_ms（{self.end_ms}）必须大于 start_ms（{self.start_ms}）")
        return self

    @property
    def span_ms(self) -> int:
        return self.end_ms - self.start_ms


def _topics_compatible(left: Sequence[str], right: Sequence[str]) -> bool:
    """主题有交集，或落在同一维度家族（相容）。"""

    left_set, right_set = set(left), set(right)
    if left_set & right_set:
        return True
    return bool(_families(left) & _families(right))


def _families(topic_tags: Sequence[str]) -> set[str]:
    return {TOPIC_FAMILIES[tag] for tag in topic_tags if tag in TOPIC_FAMILIES}


def _best_visibility(levels: Sequence[str]) -> str:
    return max(levels, key=lambda level: _VISIBILITY_ORDER.get(level, 0), default="unknown")


def _best_potential(levels: Sequence[str]) -> str:
    return max(levels, key=lambda level: _POTENTIAL_ORDER.get(level, 0), default="medium")


def _dedupe(values: Sequence[object]) -> list[object]:
    seen: set[object] = set()
    out: list[object] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def merge_candidate_drafts(
    drafts: Sequence[CandidateDraft],
    *,
    merge_iou: float = 0.5,
    max_span_ms: int = 15_000,
) -> list[MergedCandidate]:
    """按时间排序的贪心归并：IoU ≥ 阈值 + 主题相容 + 合并后跨度受限。"""

    if not 0.0 <= merge_iou <= 1.0:
        raise ValueError("merge_iou 必须落在 [0, 1]")
    if max_span_ms <= 0:
        raise ValueError("max_span_ms 必须为正")
    if not drafts:
        return []

    order = sorted(range(len(drafts)), key=lambda i: (drafts[i].start_ms, drafts[i].end_ms, i))
    groups: list[list[int]] = []
    for index in order:
        draft = drafts[index]
        merged = False
        if groups:
            current = groups[-1]
            env_start = min(drafts[i].start_ms for i in current)
            env_end = max(drafts[i].end_ms for i in current)
            candidate_start = min(env_start, draft.start_ms)
            candidate_end = max(env_end, draft.end_ms)
            topics = [tag for i in current for tag in drafts[i].topic_tags]
            if (
                temporal_iou(env_start, env_end, draft.start_ms, draft.end_ms) >= merge_iou
                and _topics_compatible(topics, draft.topic_tags)
                and candidate_end - candidate_start <= max_span_ms
            ):
                current.append(index)
                merged = True
        if not merged:
            groups.append([index])

    merged_candidates: list[MergedCandidate] = []
    for group_index, group in enumerate(groups):
        members = [drafts[i] for i in group]
        start_ms = min(draft.start_ms for draft in members)
        end_ms = max(draft.end_ms for draft in members)
        merged_candidates.append(
            MergedCandidate(
                candidate_id=f"cand-{start_ms:08d}-{end_ms:08d}-{group_index:02d}",
                start_ms=start_ms,
                end_ms=end_ms,
                topic_tags=list(_dedupe([tag for d in members for tag in d.topic_tags])),  # type: ignore[list-item]
                potential=_best_potential([d.potential for d in members]),  # type: ignore[arg-type]
                visibility=_best_visibility([d.visibility for d in members]),  # type: ignore[arg-type]
                evidence_aliases=list(
                    _dedupe([alias for d in members for alias in d.evidence_aliases])  # type: ignore[list-item]
                ),
                reasons=list(_dedupe([d.reason for d in members if d.reason])),  # type: ignore[list-item]
                replay_suspected=any(d.replay_suspected for d in members),
                merge_provenance=MergeProvenance(
                    draft_indices=group,
                    spans=[(d.start_ms, d.end_ms) for d in members],
                    merge_iou=merge_iou,
                    max_span_ms=max_span_ms,
                ),
            )
        )
    return merged_candidates


# ---------------------------------------------------------------- 五维排序


class CandidateSignals(BaseModel):
    """候选的额外评分信号（来自已通过视觉复核的事实与人工 rubric）。"""

    model_config = ConfigDict(extra="forbid")

    expected_facts: int = Field(default=0, ge=0)
    supported_facts: int = Field(default=0, ge=0)
    teaching_value: float | None = Field(default=None, ge=0.0, le=4.0)
    completeness: float | None = Field(default=None, ge=0.0, le=4.0)


class ScoredCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    start_ms: int
    end_ms: int
    score: float
    visibility: float
    evidence_coverage: float
    teaching_value: float
    completeness: float
    diversity: float
    topic_families: list[str]
    merged: MergedCandidate

    @property
    def span_ms(self) -> int:
        return self.end_ms - self.start_ms


def _normalize_rubric(value: float | None, default: float) -> float:
    """把 0–4 离散 rubric 或 0–1 归一值统一到 0–1。"""

    if value is None:
        return max(0.0, min(1.0, default))
    if value > 1.0:
        return max(0.0, min(1.0, value / 4.0))
    return max(0.0, min(1.0, value))


def _auto_teaching_value(candidate: MergedCandidate) -> float:
    rubric = 2.0
    if set(candidate.topic_tags) & {"punch", "defense", "footwork", "counter", "distance"}:
        rubric += 1.0
    if len(candidate.topic_tags) >= 2:
        rubric += 0.5
    if candidate.potential == "high":
        rubric += 1.0
    elif candidate.potential == "low":
        rubric -= 1.0
    return _normalize_rubric(rubric, default=0.5)


def _auto_completeness(candidate: MergedCandidate) -> float:
    span = candidate.span_ms
    if 800 <= span <= 9_000:
        rubric = 4.0
    elif span < 800:
        rubric = 2.0
    elif span <= 12_000:
        rubric = 3.0
    else:
        rubric = 1.0
    return _normalize_rubric(rubric, default=0.5)


def _evidence_coverage(signals: CandidateSignals | None) -> float:
    if signals is None or signals.expected_facts <= 0:
        return 0.0
    supported = min(signals.supported_facts, signals.expected_facts)
    return supported / signals.expected_facts


def _diversity(families: set[str], already_selected: set[str]) -> float:
    """相对已选集合的主题多样性：完全重复 0，全新维度 1。"""

    if not families:
        return 0.5  # 无法归类：中性值，避免「未知」反而拿到满分
    return 1.0 - len(families & already_selected) / len(families)


def _interval_gap_ms(
    a_start: int, a_end: int, b_start: int, b_end: int
) -> int:
    """两个半开时间区间的最小空白间距（重叠时为 0）。"""

    if a_end <= b_start:
        return b_start - a_end
    if b_end <= a_start:
        return a_start - b_end
    return 0


def _temporal_spread(
    candidate: MergedCandidate,
    selected: Sequence[ScoredCandidate],
    temporal_spread_ms: int,
) -> float:
    """相对已选片段的时间分散度：间距达到 temporal_spread_ms 即得满分 1.0。"""

    if not selected or temporal_spread_ms <= 0:
        return 1.0
    min_gap = min(
        _interval_gap_ms(candidate.start_ms, candidate.end_ms, chosen.start_ms, chosen.end_ms)
        for chosen in selected
    )
    return min(1.0, max(0.0, min_gap / float(temporal_spread_ms)))


def _is_eligible(
    candidate: MergedCandidate, signals: Mapping[str, CandidateSignals]
) -> bool:
    if candidate.replay_suspected:
        return False
    if not candidate.evidence_aliases:
        return False
    if not candidate.merge_provenance.draft_indices:
        return False
    signal = signals.get(candidate.candidate_id)
    if signal is not None and signal.expected_facts > 0 and signal.supported_facts <= 0:
        return False
    return True


def _perception_teaching_bonus(
    candidate: MergedCandidate,
    perception: RoundPerception | None,
) -> float:
    """利用确定性感知层事件密度与前手子类多样性微调教学价值分（最多 +0.18）。"""

    if perception is None:
        return 0.0
    evs = perception.events_in_window(candidate.start_ms, candidate.end_ms)
    clear_evs = [e for e in evs if e.visibility != "poor"]
    if not clear_evs:
        return 0.0
    subtypes = {e.lead_subtype for e in clear_evs if e.lead_subtype not in ("none", "unknown")}
    types = {e.punch_type for e in clear_evs if e.punch_type != "unknown"}
    actors = {e.actor for e in clear_evs}
    bonus = min(0.06, 0.02 * len(clear_evs))
    if len(subtypes) >= 2:
        bonus += 0.06
    elif "post" in subtypes or "jab_power" in subtypes:
        bonus += 0.03
    if len(types) >= 2:
        bonus += 0.03
    if len(actors) >= 2:
        bonus += 0.03
    return min(0.18, bonus)


def rank_and_select_candidates(
    candidates: Sequence[MergedCandidate],
    *,
    max_clips: int = 4,
    suppress_iou: float = 0.3,
    weights: Mapping[str, float] | None = None,
    signals: Mapping[str, CandidateSignals] | None = None,
    temporal_spread_ms: int = 0,
    perception: RoundPerception | None = None,
) -> list[ScoredCandidate]:
    """五维评分 + 贪心多样性选择。

    * 硬过滤：``replay_suspected``、无合法证据、复核后无 supported 事实；
    * 与已选候选 ``temporal_iou > suppress_iou`` 的直接抑制；
    * 每轮重算 ``diversity``（相对已选维度家族；当 ``temporal_spread_ms > 0`` 时
      以 50% 主题多样性 + 50% 时间分散度合成，防止长回合候选在早段扎堆），按
      ``(score desc, start_ms asc, candidate_id asc)`` 稳定取最优；
    * 候选不足 ``max_clips`` 时返回更少，绝不凑数。
    """

    if max_clips < 0:
        raise ValueError("max_clips 不得为负")
    if not 0.0 <= suppress_iou <= 1.0:
        raise ValueError("suppress_iou 必须落在 [0, 1]")
    if temporal_spread_ms < 0:
        raise ValueError("temporal_spread_ms 不得为负")

    resolved_weights = dict(DEFAULT_WEIGHTS)
    if weights is not None:
        unknown = set(weights) - set(DEFAULT_WEIGHTS)
        if unknown:
            raise ValueError(f"未知权重维度：{sorted(unknown)}")
        resolved_weights.update({key: float(value) for key, value in weights.items()})
    if any(value < 0 for value in resolved_weights.values()):
        raise ValueError("权重不得为负")

    signal_map = dict(signals or {})
    remaining = [c for c in candidates if _is_eligible(c, signal_map)]
    selected: list[ScoredCandidate] = []
    selected_families: set[str] = set()

    while remaining and len(selected) < max_clips:
        best: ScoredCandidate | None = None
        best_key: tuple[float, int, str] | None = None
        for candidate in remaining:
            if any(
                temporal_iou(
                    candidate.start_ms, candidate.end_ms, chosen.start_ms, chosen.end_ms
                )
                > suppress_iou
                for chosen in selected
            ):
                continue
            signal = signal_map.get(candidate.candidate_id)
            families = _families(candidate.topic_tags)
            topic_div = _diversity(families, selected_families)
            if temporal_spread_ms > 0 and selected:
                time_div = _temporal_spread(candidate, selected, temporal_spread_ms)
                diversity = round(0.5 * topic_div + 0.5 * time_div, 6)
            else:
                diversity = topic_div
            visibility = VISIBILITY_RUBRIC.get(candidate.visibility, 0.0) / 4.0
            evidence_coverage = _evidence_coverage(signal)
            teaching_value = _normalize_rubric(
                signal.teaching_value if signal is not None else None,
                default=min(1.0, _auto_teaching_value(candidate) + _perception_teaching_bonus(candidate, perception)),
            )
            completeness = _normalize_rubric(
                signal.completeness if signal is not None else None,
                default=_auto_completeness(candidate),
            )
            score = round(
                resolved_weights["visibility"] * visibility
                + resolved_weights["evidence_coverage"] * evidence_coverage
                + resolved_weights["teaching_value"] * teaching_value
                + resolved_weights["completeness"] * completeness
                + resolved_weights["diversity"] * diversity,
                6,
            )
            key = (-score, candidate.start_ms, candidate.candidate_id)
            if best_key is None or key < best_key:
                best_key = key
                best = ScoredCandidate(
                    candidate_id=candidate.candidate_id,
                    start_ms=candidate.start_ms,
                    end_ms=candidate.end_ms,
                    score=score,
                    visibility=visibility,
                    evidence_coverage=evidence_coverage,
                    teaching_value=teaching_value,
                    completeness=completeness,
                    diversity=diversity,
                    topic_families=sorted(families),
                    merged=candidate,
                )
        if best is None:
            break
        selected.append(best)
        selected_families |= set(best.topic_families)
        remaining = [c for c in remaining if c.candidate_id != best.candidate_id]

    return selected
