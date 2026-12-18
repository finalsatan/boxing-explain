"""Pre-TTS 文本与教学脚本预检器（Linter）。

在消耗 GPU/API 合成配音之前，自动拦截高频踩坑点：
1. Qwen3-TTS 易误读多音字（扎/霰/晃/弹 等），给出无歧义口语替换建议；
2. 句首叹气词（哎/唉）与密集感叹号（易导致情绪跳变）；
3. 过长无标点子句（> 26 字易错断句或触发大口吸气）；
4. 讲步法却强行放大（易裁脚）、单帧标注过多（> 2 个）；
5. 联动 verify.check_analysis_alignment 的静态时间轴与剧透红线检查；
6. 手性与拳重强门禁：`HAND_CHIRALITY_MISMATCH`（左右手写反）、
   `POWER_LEVEL_MISMATCH`（虚探/顶架写成重拳）、`FACT_DWELL_CONFLICT`
   （实测接触驻留 >= 200ms 却被标成 heavy_power）、`MISSING_STEP_FACT`（分拍缺手性/拳重）。
"""

from __future__ import annotations

import re

from .punch_terms import (
    detect_terms,
    subtype_conflicts,
    term_categories,
    unclassified_heavy_phrases,
)
from .schemas import LintIssue, PunchEvent, RoundAnalysis, RoundPerception, RoundPhysicalFacts
from .quality import FOOTWORK_RE, MAX_ACTION_HOLD, beat_evidence_issues
from .verify import check_analysis_alignment

_POLYPHONE_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"扎(进|入|向|到|在)"), "高危多音字「扎」易读错", "建议替换为「捅进 / 顶进 / 钉在」"),
    (re.compile(r"霰弹枪"), "高危词「霰弹枪」易误读为 sǎn", "建议替换为「连发刺拳 / 机关枪式刺拳」"),
    (re.compile(r"虚晃"), "高危词「虚晃」易误读声调", "建议替换为「虚招晃一下 / 假动作」"),
    (re.compile(r"弹(开|出|回|起)"), "高危多音字「弹」易误读为 dàn", "建议替换为「崩开 / 撤回 / 垫步弹起」并实听确认"),
    (re.compile(r"手长刺"), "高危连写「手长」易误读为「手掌(zhǎng)」", "建议替换为「闪电左刺拳 / 远距左刺拳」"),
]

_LEADING_SIGH_RE = re.compile(r"^\s*[哎唉诶啊][，,！!、\s]?")
_MULTI_EXCL_RE = re.compile(r"[！!]{2,}")
_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；、：,.!?;:\s]+")
_SPATIAL_DEIXIS_RE = re.compile(
    r"(右下角|左下角|右上角|左上角|屏幕角落|屏幕上亮出|屏幕亮出|刚弹出来|刚弹出|刚打出)"
)

# ---- 强门禁词表（反浮夸 + 防左右颠倒）----
_HEAVY_POWER_WORDS = (
    "重拳", "重直", "重摆", "重勾", "重炮", "猛甩", "猛砸", "硬砸", "硬接",
    "暴击", "势大力沉", "全力", "砸穿", "重击",
)
_SOFT_POWER_LEVELS = ("feint_post", "light_probe", "defense_move")
_FAINT_HIT_WORDS = ("硬砸", "打中", "重重", "砸在")
_RIGHT_HAND_WORDS = (
    "右直", "右手", "右摆", "右勾", "右拳", "右重拳",
    "后手直拳", "后手重拳", "后手摆拳", "后手勾", "后手上勾", "后手追击",
)
_LEFT_HAND_WORDS = (
    "左直", "左手", "左摆", "左勾", "左拳", "左刺",
    "前手刺拳", "前手左", "前手虚探", "前手轻刺", "前手摆拳", "前手上勾",
)


def _hits(text: str, words: tuple[str, ...]) -> list[str]:
    return [w for w in words if w in text]


def _lint_text(text: str, location: str) -> list[LintIssue]:
    issues: list[LintIssue] = []
    t = text.strip()
    if not t:
        issues.append(LintIssue(severity="error", code="EMPTY_TEXT", location=location, message="解说词为空"))
        return issues

    if _LEADING_SIGH_RE.search(t):
        issues.append(
            LintIssue(
                severity="warning",
                code="LEADING_SIGH",
                location=location,
                message=f"句首含易触发沉重叹气的语气词：「{t[:12]}」",
                suggestion="删除句首「哎/唉」，改为平实切入词（如「注意看」「你看这一下」）",
            )
        )

    if _MULTI_EXCL_RE.search(t) or (t.count("！") + t.count("!")) >= 2:
        issues.append(
            LintIssue(
                severity="warning",
                code="EXCESSIVE_EXCLAMATION",
                location=location,
                message=f"感叹号过多，容易引发 TTS 情绪跳变：「{t[:24]}」",
                suggestion="改用句号或逗号保持老朋友聊天般平稳语调",
            )
        )

    for pat, msg, sugg in _POLYPHONE_RULES:
        if pat.search(t):
            issues.append(
                LintIssue(
                    severity="warning",
                    code="POLYPHONE_RISK",
                    location=location,
                    message=f"{msg}：「{t[:28]}」",
                    suggestion=sugg,
                )
            )

    for clause in _CLAUSE_SPLIT_RE.split(t):
        if len(clause) > 26:
            issues.append(
                LintIssue(
                    severity="warning",
                    code="LONG_UNBROKEN_CLAUSE",
                    location=location,
                    message=f"无标点连续子句长达 {len(clause)} 字（> 26），易导致错断句：「{clause[:24]}...」",
                    suggestion="在主谓或意群边界补一个逗号",
                )
            )
    return issues


def _lint_beat_physics(b, location: str) -> list[LintIssue]:
    """强门禁一：拳重浮夸（虚探/顶架写成重拳）与左右手颠倒。"""
    issues: list[LintIssue] = []
    text = b.text

    if b.power_level in _SOFT_POWER_LEVELS:
        heavy = _hits(text, _HEAVY_POWER_WORDS)
        if heavy:
            issues.append(
                LintIssue(
                    severity="error",
                    code="POWER_LEVEL_MISMATCH",
                    location=location,
                    message=(
                        f"标注 power_level={b.power_level}（非发力），台词却出现重拳发力词 {heavy}："
                        f"「{text[:26]}」"
                    ),
                    suggestion="重命名为轻点/顶架/虚探描述，或确认确有蹬转发力后改为 heavy_power",
                )
            )
    if b.power_level == "feint_post":
        hits = _hits(text, _FAINT_HIT_WORDS)
        if hits:
            issues.append(
                LintIssue(
                    severity="error",
                    code="POWER_LEVEL_MISMATCH",
                    location=location,
                    message=f"power_level=feint_post（伸臂顶架/虚探）却被写成实击命中词 {hits}：「{text[:26]}」",
                    suggestion="顶架/虚探不可写成击打命中；若真命中请改标 crisp_snap / heavy_power",
                )
            )

    if b.hand == "unknown" or b.hand_verified is False:
        specific_hits = _hits(text, _LEFT_HAND_WORDS) + _hits(text, _RIGHT_HAND_WORDS)
        if specific_hits:
            issues.append(
                LintIssue(
                    severity="error",
                    code="UNVERIFIED_HAND_SPECIFICITY",
                    location=location,
                    message=(
                        f"手性未确认（hand={b.hand}, hand_verified={b.hand_verified}），"
                        f"台词却出现明确左右/前后手词 {specific_hits}：「{text[:26]}」"
                    ),
                    suggestion="在完成逐帧手性核验前降级为中性描述（如「直拳」「摆拳」「勾拳」），或核验后补齐 hand 与 hand_verified=True",
                )
            )
    elif b.hand == "left":
        hits = _hits(text, _RIGHT_HAND_WORDS)
        if hits:
            issues.append(
                LintIssue(
                    severity="error",
                    code="HAND_CHIRALITY_MISMATCH",
                    location=location,
                    message=f"标注 hand=left（左手/前手），台词却出现右手出拳词 {hits}：「{text[:26]}」",
                    suggestion="核对帧画面后改正手别；若一句内先后各出一拳，请填 hand=\"both\" 或拆成两拍",
                )
            )
    elif b.hand == "right":
        hits = _hits(text, _LEFT_HAND_WORDS)
        if hits:
            issues.append(
                LintIssue(
                    severity="error",
                    code="HAND_CHIRALITY_MISMATCH",
                    location=location,
                    message=f"标注 hand=right（右手/后手），台词却出现左手出拳词 {hits}：「{text[:26]}」",
                    suggestion="核对帧画面后改正手别；若一句内先后各出一拳，请填 hand=\"both\" 或拆成两拍",
                )
            )

    if b.mode == "step" and (b.hand is None or b.power_level is None):
        issues.append(
            LintIssue(
                severity="warning",
                code="MISSING_STEP_FACT",
                location=location,
                message=(
                    "点刻分拍缺少结构化物理字段："
                    f"hand={b.hand}, power_level={b.power_level}（建议补齐以免手性/拳重没人管）"
                ),
                suggestion="补齐 actor / hand / power_level 三个字段，便于与 facts.json 实测交叉校验",
            )
        )
    return issues


def _lint_beat_against_facts(
    b,
    location: str,
    facts: RoundPhysicalFacts,
    moment_index: int,
    beat_index: int,
) -> list[LintIssue]:
    """强门禁二：用实测运动学/声学数据校验脚本标签（防“无发力虚探写成重拳”）。"""
    bf = facts.beat_facts(moment_index, beat_index)
    if bf is None:
        return []
    issues: list[LintIssue] = []
    if (
        bf.contact_dwell_ms >= 200
        and bf.impact_transient_db < 5.5
        and b.power_level == "heavy_power"
    ):
        issues.append(
            LintIssue(
                severity="error",
                code="FACT_DWELL_CONFLICT",
                location=location,
                message=(
                    f"实测接触驻留 {bf.contact_dwell_ms}ms（>=200ms）且击打声突显仅 "
                    f"{bf.impact_transient_db:+.1f}dB（<5.5），却被标成 heavy_power："
                    f"疑似伸臂顶架/推挡而非蹬转发力重拳"
                ),
                suggestion="必看 facts/moment_XX_slow8x.mp4 后改为 feint_post / light_probe 或 crisp_snap",
            )
        )
    if b.power_level == "heavy_power" and bf.suggested_power_level in (
        "feint_post",
        "light_probe",
        "defense_move",
    ):
        issues.append(
            LintIssue(
                severity="warning",
                code="FACT_POWER_HINT",
                location=location,
                message=(
                    f"实测物理量不支持重拳（speed={bf.peak_motion_speed:.1f}, "
                    f"dwell={bf.contact_dwell_ms}ms, impact={bf.impact_transient_db:+.1f}dB → "
                    f"建议 {bf.suggested_power_level}），脚本却标注 heavy_power"
                ),
                suggestion="目检 facts/moment_XX_slow8x.mp4 与 1.0x 原声切片后复核拳重描述",
            )
        )
    if bf.dominant_hand in ("left", "right") and b.hand in ("left", "right") and bf.dominant_hand != b.hand:
        issues.append(
            LintIssue(
                severity="error",
                code="FACT_HAND_CONFLICT",
                location=location,
                message=(
                    f"实测主导运动手别 dominant_hand={bf.dominant_hand}，但脚本标注 hand={b.hand}，"
                    f"疑似左右手写反"
                ),
                suggestion="复核逐帧画面与 facts/moment_XX_slow8x.mp4 后修正 hand 与台词手别",
            )
        )
    return issues


_CONCRETE_TERM_CATS = frozenset(
    {
        "jab",
        "jab_flick",
        "jab_power",
        "jab_double",
        "post",
        "paw",
        "rear_straight",
        "right_straight",
        "left_straight",
        "hook",
        "uppercut",
    }
)
_SUBTYPE_TERM_CATS = frozenset({"jab_flick", "jab_power", "jab_double", "post", "paw", "feint"})
_OUTCOME_LANDED_WORDS = ("打中", "命中", "打仰", "击中", "砸中", "重创")


def _lint_text_punch_terms(
    text: str,
    location: str,
    *,
    hand_role: str | None = None,
    punch_type: str | None = None,
    lead_subtype: str | None = None,
) -> list[LintIssue]:
    """taxonomy@2 术语门禁（不依赖感知层即可拦截未定类重拳与子类冲突）。"""

    issues: list[LintIssue] = []
    unclassified = unclassified_heavy_phrases(text)
    if unclassified:
        issues.append(
            LintIssue(
                severity="error",
                code="AMBIGUOUS_TERM",
                location=location,
                message=f"出现未定类手部重拳说法 {unclassified}：「{text[:28]}」",
                suggestion="明确写出具体拳型（如后手直拳/前手勾拳/上勾拳），若看不清则降级为「出拳」",
            )
        )

    cats = term_categories(text)
    # 明确写出「左手直拳 / 前手直拳」但结构化标签不支持 jab_power
    if ("jab_power" in cats or "left_straight" in cats) and lead_subtype not in (None, "jab_power"):
        issues.append(
            LintIssue(
                severity="error",
                code="AMBIGUOUS_TERM",
                location=location,
                message=(
                    f"台词出现「前手直拳/重刺/左直」，但标注 lead_subtype={lead_subtype!r} 不支持带步重刺："
                    f"「{text[:28]}」"
                ),
                suggestion="轻点刺请用「轻刺/刺拳」，顶架请用「伸臂顶架」，确认带步送重心才标 jab_power",
            )
        )

    for conflict in subtype_conflicts(
        text,
        hand_role=hand_role,
        punch_type=punch_type,
        lead_subtype=lead_subtype,
    ):
        code = "LEAD_SUBTYPE_MISMATCH" if "lead_subtype" in conflict else "PUNCH_TYPE_MISMATCH"
        issues.append(
            LintIssue(
                severity="error",
                code=code,
                location=location,
                message=f"{conflict}：「{text[:28]}」",
                suggestion="对齐感知层事件标签或降级为中性描述",
            )
        )
    return issues


def _lint_beat_against_perception(
    b,
    location: str,
    perception: RoundPerception,
) -> list[LintIssue]:
    """强门禁三：基于感知层 RoundPerception 校验分拍事件绑定、拳型、子类、命中与置信度。"""

    issues: list[LintIssue] = []
    text = b.text
    cats = term_categories(text)
    concrete_hits = [w for w, c in detect_terms(text) if c in _CONCRETE_TERM_CATS]

    bound_events: list[PunchEvent] = []
    missing_ids: list[str] = []
    for eid in b.event_ids:
        ev = perception.event_by_id(eid)
        if ev is None:
            missing_ids.append(eid)
        else:
            bound_events.append(ev)

    if missing_ids:
        issues.append(
            LintIssue(
                severity="error",
                code="PUNCH_CLAIM_UNBOUND",
                location=location,
                message=f"分拍引用了感知层中不存在的事件 ID {missing_ids}",
                suggestion="运行 perceive 更新 perception.json 并核对 event_ids",
            )
        )

    if concrete_hits and not bound_events:
        issues.append(
            LintIssue(
                severity="error",
                code="PUNCH_CLAIM_UNBOUND",
                location=location,
                message=f"台词断言具体拳种 {concrete_hits}，但分拍未绑定任何感知层 event_ids：「{text[:28]}」",
                suggestion="绑定对应时间窗内的 PunchEvent.event_id，或降级为中性描述",
            )
        )
        return issues

    if not bound_events:
        return issues

    # 检查台词拳种/子类是否至少与一个绑定事件相容
    all_event_conflicts: list[list[str]] = []
    for ev in bound_events:
        all_event_conflicts.append(
            subtype_conflicts(
                text,
                hand_role=ev.hand_role if ev.hand_role != "unknown" else None,
                punch_type=ev.punch_type if ev.punch_type != "unknown" else None,
                lead_subtype=ev.lead_subtype if ev.lead_subtype not in ("none", "unknown") else None,
            )
        )
    if all(all_event_conflicts):
        # 没有一个绑定事件能解释台词里的拳种说法
        first_conflicts = all_event_conflicts[0]
        for conflict in first_conflicts:
            code = "LEAD_SUBTYPE_MISMATCH" if "lead_subtype" in conflict else "PUNCH_TYPE_MISMATCH"
            issues.append(
                LintIssue(
                    severity="error",
                    code=code,
                    location=location,
                    message=f"与绑定事件 {bound_events[0].event_id} 冲突：{conflict}：「{text[:28]}」",
                    suggestion="以感知事件或人工复核后的标签为准修正台词",
                )
            )

    # 出现「左手直拳 / 前手直拳」要求至少有一个 jab_power 事件支撑
    if ("jab_power" in cats or "left_straight" in cats) and not any(
        ev.lead_subtype == "jab_power" or (ev.hand_role == "rear" and ev.punch_type == "straight")
        for ev in bound_events
    ):
        issues.append(
            LintIssue(
                severity="error",
                code="AMBIGUOUS_TERM",
                location=location,
                message=f"台词出现「前手直拳/重刺/左直」，但绑定事件无 jab_power 支撑：「{text[:28]}」",
                suggestion="改用「轻刺/刺拳/伸臂顶架」或核验是否为带步重刺",
            )
        )

    # 命中主张检查
    landed_hits = [w for w in _OUTCOME_LANDED_WORDS if w in text]
    if landed_hits and not any(ev.outcome == "landed" for ev in bound_events):
        outcomes = [ev.outcome for ev in bound_events]
        issues.append(
            LintIssue(
                severity="error",
                code="OUTCOME_UNVERIFIED",
                location=location,
                message=(
                    f"台词声称命中 {landed_hits}，但绑定事件 outcome={outcomes}（未确认 landed）："
                    f"「{text[:28]}」"
                ),
                suggestion="改为「点在抱架上 / 伸手试探 / 发起进攻」，或人工核验确有命中后改为 landed",
            )
        )

    # 低置信度子类提示
    if cats & _SUBTYPE_TERM_CATS:
        max_sub_conf = max(
            (ev.confidence.get("lead_subtype", 1.0) for ev in bound_events),
            default=1.0,
        )
        if max_sub_conf < 0.7 and not any(ev.human_verified for ev in bound_events):
            issues.append(
                LintIssue(
                    severity="warning",
                    code="LOW_CONFIDENCE_CLAIM",
                    location=location,
                    message=(
                        f"台词使用了细分前手子类词，但绑定事件 lead_subtype 最高置信度仅 {max_sub_conf:.2f}（< 0.70）"
                    ),
                    suggestion="在 Studio 中人工复核该事件，或降级为「前手/刺拳」",
                )
            )

    return issues


def lint_analysis(
    analysis: RoundAnalysis,
    *,
    est_cps: float = 4.5,
    facts: RoundPhysicalFacts | None = None,
    perception: RoundPerception | None = None,
) -> list[LintIssue]:
    """对 RoundAnalysis 执行全量 Pre-TTS 文本、教学、手性/拳重与静态对齐预检。"""
    issues: list[LintIssue] = []

    for msg in check_analysis_alignment(analysis, est_cps=est_cps):
        issues.append(
            LintIssue(
                severity="error",
                code="ALIGNMENT_ERROR",
                location=f"round_{analysis.number:02d}",
                message=msg,
            )
        )

    for idx, line in enumerate(analysis.commentary, 1):
        c_loc = f"commentary[{idx}]@{line.start:.1f}s"
        issues.extend(_lint_text(line.text, c_loc))
        if _SPATIAL_DEIXIS_RE.search(line.text) and line.visual_anchor_ms is None:
            issues.append(
                LintIssue(
                    severity="error",
                    code="UNANCHORED_SPATIAL_DEIXIS",
                    location=c_loc,
                    message=f"伴随解说指向屏幕角落/转播弹窗但未绑定 visual_anchor_ms：「{line.text[:28]}」",
                    suggestion="先核验转播 HUD 出现区间并填写 visual_anchor_ms，或改用 stat_card / 移除屏幕指向词",
                )
            )
        if line.visual_anchor_ms is not None:
            a0, a1 = line.visual_anchor_ms
            if not (a0 < a1 and (a0 / 1000.0 - 0.5) <= line.start <= (a1 / 1000.0)):
                issues.append(
                    LintIssue(
                        severity="error",
                        code="ANCHOR_OUT_OF_RANGE",
                        location=c_loc,
                        message=(
                            f"伴随解说起播时间 {line.start:.2f}s 超出 visual_anchor_ms=({a0}, {a1}) "
                            f"允许范围 [{a0 / 1000.0 - 0.5:.2f}s, {a1 / 1000.0:.2f}s]"
                        ),
                        suggestion="确保 a0 < a1 且 a0/1000 - 0.5 <= line.start <= a1/1000",
                    )
                )

    for m_idx, m in enumerate(analysis.moments, 1):
        if not m.enabled:
            continue
        loc = f"moment[{m_idx}]({m.title})"
        if m.category == "footwork" and m.zoom is not None and m.zoom.scale > 1.2:
            issues.append(
                LintIssue(
                    severity="warning",
                    code="ZOOM_FOOTWORK_CONFLICT",
                    location=loc,
                    message=f"步法类精讲设置了 {m.zoom.scale:.2f}x 放大，极易裁掉选手脚部",
                    suggestion="建议将 zoom 设为 null 保留全景步法视角",
                )
            )
        enabled_idx = sum(1 for mm in analysis.moments[:m_idx] if mm.enabled)
        if m.beats:
            for b_idx, b in enumerate(m.beats, 1):
                b_loc = f"{loc}.beat[{b_idx}]"
                issues.extend(_lint_text(b.text, b_loc))
                issues.extend(beat_evidence_issues(b, m.verified_facts, b_loc, strict=bool(m.manifest_id or m.verified_facts)))
                if FOOTWORK_RE.search(b.text) and m.zoom is not None and b.zoom is None and m.zoom.scale > 1.01:
                    issues.append(LintIssue(severity="error", code="FOOTWORK_CROP", location=b_loc,
                                            message="步法分拍继承了整段局部裁剪", suggestion="取消裁剪并复核全景脚部证据"))
                if b.mode == "step" and b.end is not None:
                    chars = len(re.sub(r"[\W_]", "", b.text))
                    estimated_hold = chars / max(1.0, est_cps) + .22 - (b.end - b.start) / b.play_speed
                    if estimated_hold > MAX_ACTION_HOLD:
                        issues.append(LintIssue(severity="error", code="STEP_TEXT_TOO_LONG", location=b_loc,
                            message=f"预计定格 {estimated_hold:.1f}s，超过 {MAX_ACTION_HOLD}s；台词长于动作窗口",
                            suggestion="只保留单一动作短句；把通用总结移到连续慢放或片尾，不要截断配音"))
                if len(b.annotations) > 2:
                    issues.append(
                        LintIssue(
                            severity="warning",
                            code="ANNOTATION_OVERLOAD",
                            location=b_loc,
                            message=f"单帧定格标注多达 {len(b.annotations)} 个（建议 <= 2 个，避免画面杂乱）",
                            suggestion="保留最关键的 1-2 个视觉焦点标注",
                        )
                    )
                issues.extend(_lint_beat_physics(b, b_loc))
                issues.extend(
                    _lint_text_punch_terms(
                        b.text,
                        b_loc,
                        hand_role=b.hand_role,
                        punch_type=b.punch_type,
                        lead_subtype=b.lead_subtype,
                    )
                )
                if facts is not None:
                    issues.extend(_lint_beat_against_facts(b, b_loc, facts, enabled_idx, b_idx))
                if perception is not None:
                    issues.extend(_lint_beat_against_perception(b, b_loc, perception))
        else:
            issues.extend(_lint_text(m.narration, loc))

    if analysis.outro_narration and analysis.outro_narration.strip():
        issues.extend(_lint_text(analysis.outro_narration, "outro"))
    return issues
