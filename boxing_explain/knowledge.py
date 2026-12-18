"""受控拳击动作词典（``boxing-taxonomy@2``）、观察/复核契约与静态专业知识库。

对应设计文档 8.1 / 8.2 / 8.3 / 15.1 节：

* 动作词典只是**输出分类约束**，不代表模型已具备可靠分类能力；
* 所有契约模型 ``extra="forbid"``，枚举/长度/区间一律在 Pydantic 层拦截；
* 「看不清却敢下确定结论」的反幻觉语义规则写在 ``ObservedFact`` 校验器里：
  ``visibility`` 为 ``poor/unknown`` 时不允许用 ``certainty="supported"`` 声称具体拳种；
* ``validate_observation_against_manifest`` 是**服务端领域校验器**：越界时间绝不静默 clamp，
  引用不存在的帧别名直接拒绝，持续动作必须有至少两张不同时刻的时序证据帧；
* ``boxing_terms.json`` 是 Git 版本管理的静态词典（P0，无 embedding），只收录经人工审阅的
  技术条目；未通过审阅（``reviewed=False``）的条目不会被 ``search_knowledge`` 检索出来。
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

TAXONOMY_VERSION = "boxing-taxonomy@2"
KNOWLEDGE_SCHEMA_VERSION = "learning-kb@1"

# ---------------------------------------------------------------- 枚举（8.1）

ActionCode = Literal[
    "jab",
    # taxonomy@2：前手家族细分（jab 为父类，看不清子类时用 jab）
    "jab_flick",
    "jab_power",
    "jab_double",
    "lead_post",
    "lead_paw",
    "lead_feint",
    "cross",
    "lead_hook",
    "rear_hook",
    "lead_uppercut",
    "rear_uppercut",
    "punch_unspecified",
    "block",
    "parry",
    "slip",
    "duck",
    "step_back",
    "defense_unspecified",
    "advance",
    "retreat",
    "lateral_step",
    "pivot",
    "footwork_unspecified",
    "exchange",
    "clinch",
    "separation",
    "neutral",
    "unknown",
]

TopicTag = Literal[
    "punch",
    "defense",
    "footwork",
    "distance",
    "counter",
    "ring_control",
    "clinch",
    "combination",
    "feint",
    "body_work",
]

VisibilityLevel = Literal["clear", "partial", "poor", "unknown"]
CertaintyLevel = Literal["supported", "uncertain", "unknown"]
PotentialLevel = Literal["low", "medium", "high"]
ReobserveReason = Literal["MISSING_EVIDENCE", "FAST_MOTION", "OCCLUSION", "IDENTITY_AMBIGUOUS"]
VerificationVerdict = Literal["supported", "contradicted", "insufficient"]

ACTION_CODES: frozenset[str] = frozenset(get_args(ActionCode))
TOPIC_TAGS: frozenset[str] = frozenset(get_args(TopicTag))
VISIBILITY_LEVELS: frozenset[str] = frozenset(get_args(VisibilityLevel))

#: 明确到具体拳种的动作码：遮挡/看不清时不得声称这类结论。
CONCRETE_PUNCH_CODES: frozenset[str] = frozenset(
    {
        "jab",
        "jab_flick",
        "jab_power",
        "jab_double",
        "cross",
        "lead_hook",
        "rear_hook",
        "lead_uppercut",
        "rear_uppercut",
    }
)

#: 前手非拳动作（伸臂顶架 / 拍挡 / 虚晃）：同样是具体结论，看不清时不得断言；且绝不能叫「刺拳」。
LEAD_NON_PUNCH_CODES: frozenset[str] = frozenset({"lead_post", "lead_paw", "lead_feint"})

#: 前手家族子类 → 父类
ACTION_PARENT: dict[str, str] = {
    "jab_flick": "jab",
    "jab_power": "jab",
    "jab_double": "jab",
    "lead_post": "jab",
    "lead_paw": "jab",
    "lead_feint": "jab",
}

#: 允许「看不清」的动作码：仅描述可观察的运动趋势或干脆 abstain。
SAFE_WHEN_OCCLUDED_CODES: frozenset[str] = frozenset(
    {"punch_unspecified", "defense_unspecified", "footwork_unspecified", "neutral", "unknown"}
)

EVIDENCE_ALIAS_PATTERN = r"^F\d{3,}$"
_EVIDENCE_ALIAS_RE = re.compile(EVIDENCE_ALIAS_PATTERN)

#: 持续动作判定阈值（8.3：至少两张时序相关帧支持）
SUSTAINED_ACTION_MIN_MS = 200
DEFAULT_EVIDENCE_TOLERANCE_MS = 250


def _is_evidence_alias(value: str) -> bool:
    return bool(_EVIDENCE_ALIAS_RE.match(value))


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- 候选发现（8.2）


class CandidateDraft(_StrictModel):
    """单窗口候选草稿：此阶段不产生正式动作事件，每窗口最多 3 个。"""

    start_ms: int = Field(ge=0)
    end_ms: int
    topic_tags: list[TopicTag] = Field(min_length=1, max_length=4)
    potential: PotentialLevel
    visibility: VisibilityLevel
    evidence_aliases: list[str] = Field(min_length=1)
    reason: str = Field(max_length=200)
    replay_suspected: bool = False

    @model_validator(mode="after")
    def _check(self) -> "CandidateDraft":
        if self.end_ms <= self.start_ms:
            raise ValueError(f"end_ms（{self.end_ms}）必须大于 start_ms（{self.start_ms}）")
        for alias in self.evidence_aliases:
            if not _is_evidence_alias(alias):
                raise ValueError(f"证据别名 {alias!r} 不合法，必须匹配 {EVIDENCE_ALIAS_PATTERN}")
        if len(set(self.topic_tags)) != len(self.topic_tags):
            raise ValueError("topic_tags 不允许重复")
        return self


class WindowDiscoveryResult(_StrictModel):
    candidates: list[CandidateDraft] = Field(default_factory=list, max_length=3)


class SuggestedReobserve(_StrictModel):
    """模型不能自行执行复看，只能提出**一次**可执行的复看建议。"""

    reason: ReobserveReason
    start_ms: int = Field(ge=0)
    end_ms: int
    target_fps: int = Field(ge=8, le=30)
    crop_norm_bbox: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def _check(self) -> "SuggestedReobserve":
        if self.end_ms <= self.start_ms:
            raise ValueError(f"end_ms（{self.end_ms}）必须大于 start_ms（{self.start_ms}）")
        if self.end_ms - self.start_ms > 4_500:
            raise ValueError("复看区间跨度不得超过 4500 ms（设计文档 4.4：复看 A/B 最长 4s/2s）")
        bbox = self.crop_norm_bbox
        if bbox is not None:
            x, y, w, h = bbox
            for name, value in (("x", x), ("y", y), ("w", w), ("h", h)):
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"crop_norm_bbox 的 {name}={value} 必须落在 [0, 1]")
            if w < 0.2 or h < 0.2:
                raise ValueError("crop_norm_bbox 的宽高不得小于 0.2（避免裁剪出无法定位人物的碎片）")
            if x + w > 1.0 + 1e-9 or y + h > 1.0 + 1e-9:
                raise ValueError("crop_norm_bbox 超出画面范围（x+w 或 y+h 大于 1）")
        return self


class ObservedFact(_StrictModel):
    fact_id: str
    start_ms: int = Field(ge=0)
    end_ms: int
    actor_label: str
    hand: Literal["left", "right", "both", "none", "unknown"] = "unknown"
    action: ActionCode
    description: str = Field(max_length=240)
    visibility: VisibilityLevel
    certainty: CertaintyLevel
    evidence_aliases: list[str] = Field(min_length=1)
    feet_visible: Literal["visible", "not_visible", "unknown"] = "unknown"

    @model_validator(mode="after")
    def _anti_hallucination(self) -> "ObservedFact":
        if self.end_ms < self.start_ms:
            raise ValueError(f"end_ms（{self.end_ms}）不得小于 start_ms（{self.start_ms}）")
        if (
            self.visibility in ("poor", "unknown")
            and self.certainty == "supported"
            and (self.action in CONCRETE_PUNCH_CODES or self.action in LEAD_NON_PUNCH_CODES)
        ):
            raise ValueError(
                f"反幻觉规则：visibility={self.visibility!r} 时不得以 certainty='supported' "
                f"断言具体拳种 {self.action!r}；请改用 punch_unspecified/unknown 或标 uncertain"
            )
        return self


class ObservationResult(_StrictModel):
    schema_version: str = "1.0"
    facts: list[ObservedFact] = Field(default_factory=list, max_length=12)
    limitations: list[str] = Field(default_factory=list)
    suggested_reobserve: SuggestedReobserve | None = None


class FactVerificationItem(_StrictModel):
    fact_id: str
    verdict: VerificationVerdict
    evidence_aliases: list[str] = Field(default_factory=list)
    rationale: str = Field(max_length=200)
    feet_visible: Literal["visible", "not_visible", "unknown"] = "unknown"


class VerificationResult(_StrictModel):
    items: list[FactVerificationItem] = Field(default_factory=list)


# ------------------------------------------------- 服务端领域证据校验器（8.3）


def validate_observation_against_manifest(
    obs: ObservationResult,
    window_start_ms: int,
    window_end_ms: int,
    alias_to_ms: dict[str, int],
    tolerance_ms: int = DEFAULT_EVIDENCE_TOLERANCE_MS,
) -> list[str]:
    """校验观察结果是否被本次 manifest 的真实帧支持。

    返回错误原因列表；空列表表示全部合法。**绝不**把越界时间 clamp 成合法事实，
    而是把问题原样报出来交给上层拒绝 / 复看 / 降级。
    """

    if tolerance_ms < 0:
        raise ValueError("tolerance_ms 不得为负")
    if window_end_ms < window_start_ms:
        raise ValueError("window_end_ms 不得小于 window_start_ms")

    errors: list[str] = []
    lower = window_start_ms - tolerance_ms
    upper = window_end_ms + tolerance_ms

    for fact in obs.facts:
        label = fact.fact_id or "<empty>"
        # 1) 时间必须落在窗口内（含容差），越界不 clamp
        if fact.start_ms < lower or fact.end_ms > upper:
            errors.append(
                f"fact {label}: 时间 [{fact.start_ms}, {fact.end_ms}] 超出观察窗口 "
                f"[{window_start_ms}, {window_end_ms}]（容差 {tolerance_ms} ms，"
                f"合法范围 [{lower}, {upper}]）"
            )
        # 2) 证据别名必须真实存在
        missing = [alias for alias in fact.evidence_aliases if alias not in alias_to_ms]
        if missing:
            errors.append(f"fact {label}: 引用了不存在的证据帧 {', '.join(sorted(missing))}")
        if missing:
            continue
        # 3) 持续动作需要至少两张不同时刻且与事实区间有交集的证据帧
        if fact.end_ms - fact.start_ms >= SUSTAINED_ACTION_MIN_MS and fact.action != "neutral":
            in_range = {
                alias_to_ms[alias]
                for alias in fact.evidence_aliases
                if fact.start_ms - tolerance_ms <= alias_to_ms[alias] <= fact.end_ms + tolerance_ms
            }
            if len(in_range) < 2:
                errors.append(
                    f"fact {label}: 持续动作 {fact.action!r}（跨度 "
                    f"{fact.end_ms - fact.start_ms} ms）需要至少 2 张不同时刻的证据帧，"
                    f"当前只有 {len(in_range)} 张落在 [{fact.start_ms - tolerance_ms}, "
                    f"{fact.end_ms + tolerance_ms}] 内"
                )
    return errors


# ---------------------------------------------------------------- 静态词典（15.1）


class KnowledgeEntry(_StrictModel):
    knowledge_id: str
    term_zh: str
    term_en: str
    action_codes: list[str] = Field(default_factory=list)
    topic_tags: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    definition: str
    amateur_mistake: str
    drill_tip: str
    reviewed: bool = True

    @model_validator(mode="after")
    def _check(self) -> "KnowledgeEntry":
        if not self.knowledge_id.startswith("kb-"):
            raise ValueError(f"knowledge_id {self.knowledge_id!r} 必须以 'kb-' 开头")
        unknown_actions = [code for code in self.action_codes if code not in ACTION_CODES]
        if unknown_actions:
            raise ValueError(
                f"{self.knowledge_id}: action_codes 含词典外动作 {unknown_actions}"
                f"（词典版本 {TAXONOMY_VERSION}）"
            )
        unknown_tags = [tag for tag in self.topic_tags if tag not in TOPIC_TAGS]
        if unknown_tags:
            raise ValueError(f"{self.knowledge_id}: topic_tags 含词典外主题 {unknown_tags}")
        return self


DEFAULT_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "knowledge" / "boxing_terms.json"


@lru_cache(maxsize=8)
def _load_raw(path_str: str) -> tuple[str, tuple[KnowledgeEntry, ...]]:
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    taxonomy = raw.get("taxonomy_version")
    if taxonomy is not None and taxonomy != TAXONOMY_VERSION:
        raise ValueError(
            f"{path_str}: knowledge 词典版本 {taxonomy!r} 与代码 {TAXONOMY_VERSION!r} 不一致"
        )
    entries = tuple(KnowledgeEntry.model_validate(item) for item in raw["entries"])
    seen: set[str] = set()
    for entry in entries:
        if entry.knowledge_id in seen:
            raise ValueError(f"{path_str}: knowledge_id 重复：{entry.knowledge_id}")
        seen.add(entry.knowledge_id)
    return raw.get("schema_version", KNOWLEDGE_SCHEMA_VERSION), entries


def load_knowledge_entries(path: Path | None = None) -> list[KnowledgeEntry]:
    """加载静态词典（进程内缓存，返回新的 list 副本）。"""

    target = Path(path) if path is not None else DEFAULT_KNOWLEDGE_PATH
    _, entries = _load_raw(str(target))
    return list(entries)


def get_knowledge_by_id(kid: str) -> KnowledgeEntry | None:
    for entry in load_knowledge_entries():
        if entry.knowledge_id == kid:
            return entry
    return None


def _entry_match_score(entry: KnowledgeEntry, tokens: list[str]) -> int:
    """稳定、可解释的精确/别名匹配打分（P0 不做 embedding）。"""

    score = 0
    aliases = [alias.casefold() for alias in entry.aliases]
    term_zh = entry.term_zh.casefold()
    term_en = entry.term_en.casefold()
    haystack = " ".join(
        [entry.definition, entry.amateur_mistake, entry.drill_tip]
    ).casefold()

    for token in tokens:
        best = 0
        if token in aliases or token == term_zh or token == term_en:
            best = 5
        elif token in entry.action_codes:
            best = 4
        elif token in entry.topic_tags:
            best = 3
        elif any(token in alias or alias in token for alias in aliases if alias):
            best = 2
        elif token and (token in term_zh or token in term_en):
            best = 2
        elif token and token in haystack:
            best = 1
        score += best
    return score


def search_knowledge(query_tags_or_terms: list[str], *, limit: int = 5) -> list[KnowledgeEntry]:
    """按精确 ``action_codes`` / ``topic_tags`` / ``aliases`` / 中文关键词检索。

    只返回 ``reviewed=True`` 的条目；没有命中就返回空列表（绝不凑数）。
    """

    if limit < 0:
        raise ValueError("limit 不得为负")
    tokens = [str(token).strip().casefold() for token in query_tags_or_terms if str(token).strip()]
    if not tokens or limit == 0:
        return []

    scored: list[tuple[int, str, KnowledgeEntry]] = []
    for entry in load_knowledge_entries():
        if not entry.reviewed:
            continue
        score = _entry_match_score(entry, tokens)
        if score > 0:
            scored.append((score, entry.knowledge_id, entry))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [entry for _, _, entry in scored[:limit]]
