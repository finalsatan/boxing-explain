"""拳种中文术语规范（boxing-taxonomy@2）与台词术语检测。

背景：解说里把「轻点刺 / 带步重刺（前手直拳）/ 伸臂顶架 / 后手直拳」混成一个「刺拳」或「直拳」，
观众会认为解说没有分清刺拳控距与直拳控距。这里给出**唯一**的机器标签 → 中文说法对照，
并提供纯文本术语检测，供 linter 与 P04 写稿共同使用（纯标准库，可离线单测）。
"""

from __future__ import annotations

import re
from typing import Literal, get_args

PunchType = Literal["straight", "hook", "uppercut", "overhand", "unknown"]
HandRole = Literal["lead", "rear", "unknown"]
LeadSubtype = Literal[
    "jab_flick",  # 轻点刺：出收快、几乎不送重心
    "jab_power",  # 重刺 / 前手直拳：前脚带步、送肩送重心
    "jab_double",  # 双刺 / 连刺
    "post",  # 伸臂顶架 / 前手卡位：伸直停住不收，不是拳
    "paw",  # 前手拍挡 / 遮眼：贴拳套横向拨挡
    "feint",  # 前手虚晃 / 假动作
    "none",
    "unknown",
]

PUNCH_TYPES: frozenset[str] = frozenset(get_args(PunchType))
HAND_ROLES: frozenset[str] = frozenset(get_args(HandRole))
LEAD_SUBTYPES: frozenset[str] = frozenset(get_args(LeadSubtype))

#: 机器子类 → 推荐中文说法（第一个为首选）
SUBTYPE_ZH: dict[str, tuple[str, ...]] = {
    "jab_flick": ("轻刺", "点刺", "前手轻点"),
    "jab_power": ("重刺", "前手直拳", "带步刺拳"),
    "jab_double": ("双刺", "连刺"),
    "post": ("伸臂顶架", "前手卡位", "长臂定距"),
    "paw": ("前手拍挡", "前手遮眼"),
    "feint": ("前手假动作", "虚招"),
    "unknown": ("前手", "前手出拳"),
}

#: 子类 → 对应的 taxonomy@2 动作码
SUBTYPE_ACTION_CODE: dict[str, str] = {
    "jab_flick": "jab_flick",
    "jab_power": "jab_power",
    "jab_double": "jab_double",
    "post": "lead_post",
    "paw": "lead_paw",
    "feint": "lead_feint",
}

# ---- 台词术语词典：最长匹配优先，命中后屏蔽该片段，避免「前手直拳」再被「直拳」重复命中 ----
_LEXICON: tuple[tuple[str, str], ...] = (
    # 前手直线拳的强语义说法
    ("前手直拳", "jab_power"),
    ("带步刺拳", "jab_power"),
    ("重刺", "jab_power"),
    ("轻刺", "jab_flick"),
    ("点刺", "jab_flick"),
    ("轻点", "jab_flick"),
    ("双刺", "jab_double"),
    ("连刺", "jab_double"),
    ("伸臂顶架", "post"),
    ("长臂定距", "post"),
    ("前手卡位", "post"),
    ("顶架", "post"),
    ("前手拍挡", "paw"),
    ("前手拍", "paw"),
    ("遮眼", "paw"),
    ("假动作", "feint"),
    ("虚招", "feint"),
    ("虚探", "feint"),
    ("虚晃", "feint"),
    # 后手直拳
    ("后手直拳", "rear_straight"),
    ("后手右直", "rear_straight"),
    ("后手直", "rear_straight"),
    ("右直拳", "right_straight"),
    ("右手直拳", "right_straight"),
    ("右直", "right_straight"),
    # 左右手直拳：取决于站架，单看文字有歧义
    ("左手直拳", "left_straight"),
    ("左直拳", "left_straight"),
    ("左直", "left_straight"),
    # 刺拳家族（未细分）
    ("刺拳", "jab"),
    ("左刺", "jab"),
    ("前手刺", "jab"),
    # 其它拳型
    ("上勾", "uppercut"),
    ("勾拳", "hook"),
    ("摆拳", "hook"),
    ("左勾", "hook"),
    ("右勾", "hook"),
    ("直拳", "straight_generic"),
)

_JAB_CATS = frozenset({"jab", "jab_flick", "jab_power", "jab_double"})
_REAR_STRAIGHT_CATS = frozenset({"rear_straight"})
_HIT_WORDS = ("打中", "命中", "砸在", "打仰", "打得", "击中", "打进")
_TYPE_CHARS_RE = re.compile(r"(刺|直|勾|摆|上勾|抄)")
_UNCLASSIFIED_HEAVY_RE = re.compile(r"(左|右|前|后)手[^，。；！？、]{0,10}?(重拳|一拳|重炮)")
_CLAUSE_RE = re.compile(r"[，。；！？,.;!?]")


def detect_terms(text: str) -> list[tuple[str, str]]:
    """返回 [(命中词, 类别)]，按最长匹配、不重叠。"""

    masked = text
    hits: list[tuple[int, str, str]] = []
    for word, cat in sorted(_LEXICON, key=lambda kv: -len(kv[0])):
        start = 0
        while True:
            idx = masked.find(word, start)
            if idx < 0:
                break
            hits.append((idx, word, cat))
            masked = masked[:idx] + "\0" * len(word) + masked[idx + len(word):]
            start = idx + len(word)
    hits.sort()
    return [(w, c) for _, w, c in hits]


def term_categories(text: str) -> set[str]:
    return {cat for _, cat in detect_terms(text)}


def unclassified_heavy_phrases(text: str) -> list[str]:
    """「左手一记重拳」这类只说了手和力度、没说拳型的短语。"""

    out: list[str] = []
    for clause in _CLAUSE_RE.split(text):
        for m in _UNCLASSIFIED_HEAVY_RE.finditer(clause):
            if not _TYPE_CHARS_RE.search(m.group(0)):
                out.append(m.group(0))
    return out


def subtype_conflicts(
    text: str,
    *,
    hand_role: str | None = None,
    punch_type: str | None = None,
    lead_subtype: str | None = None,
) -> list[str]:
    """根据结构化标签检查台词用词是否冲突，返回问题描述列表（空 = 一致）。"""

    cats = term_categories(text)
    problems: list[str] = []

    if lead_subtype == "post":
        if cats & _JAB_CATS:
            problems.append("lead_subtype=post（伸臂顶架）不是拳，台词不能叫刺拳/轻刺/重刺")
        hits = [w for w in _HIT_WORDS if w in text]
        if hits:
            problems.append(f"lead_subtype=post 不能写成命中：{hits}")
    elif lead_subtype == "paw":
        if cats & _JAB_CATS:
            problems.append("lead_subtype=paw（前手拍挡）不是刺拳")
    elif lead_subtype == "jab_flick":
        if "jab_power" in cats:
            problems.append("lead_subtype=jab_flick（轻点刺）却写成重刺/前手直拳")
    elif lead_subtype == "jab_power":
        if "jab_flick" in cats:
            problems.append("lead_subtype=jab_power（带步重刺）却写成轻刺/点刺")
    elif lead_subtype == "jab_double":
        pass

    if hand_role == "rear" and cats & _JAB_CATS:
        problems.append("hand_role=rear（后手）却出现刺拳类词")
    if hand_role == "lead" and cats & _REAR_STRAIGHT_CATS:
        problems.append("hand_role=lead（前手）却出现后手直拳")
    if punch_type in ("hook", "uppercut") and cats & (_JAB_CATS | _REAR_STRAIGHT_CATS):
        problems.append(f"punch_type={punch_type} 却出现直线拳术语")
    if punch_type == "straight" and "hook" in cats and not (cats & (_JAB_CATS | _REAR_STRAIGHT_CATS)):
        problems.append("punch_type=straight 却只出现勾/摆拳术语")
    return problems
