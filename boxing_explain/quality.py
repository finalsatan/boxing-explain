"""逐拍证据与节奏规则。只验证可计算的约束，不把模型判断冒充人工验收。"""

from __future__ import annotations

import re
import math

from .schemas import LintIssue, MomentBeat

MAX_ACTION_HOLD = 2.5
MAX_FREEZE_HOLD = 3.5
MAX_HOLD_RATIO = 0.65
MAX_CPS_DEVIATION = 0.12
FOOTWORK_RE = re.compile(r"撤步|后撤步|侧步|滑步|脚下|脚位|前脚|后脚|步法|垫步")
COUNTER_RE = re.compile(r"回敬|反击|迎击")
CAUSE_RE = re.compile(r"骗出|骗开|诱使|引诱|迫使|借着.*遮挡")


def beat_evidence_issues(beat: MomentBeat, facts: list[dict], location: str, *, strict: bool) -> list[LintIssue]:
    issues: list[LintIssue] = []

    def add(code: str, message: str, suggestion: str, severity: str = "error") -> None:
        issues.append(LintIssue(severity=severity, code=code, location=location, message=message, suggestion=suggestion))

    if FOOTWORK_RE.search(beat.text):
        if beat.feet_visible != "visible":
            add("FEET_NOT_VISIBLE", f"讲具体步法但双方脚部可见性为 {beat.feet_visible}",
                "复核源机位与最终裁剪；换全身镜头或改讲可见的上身/距离变化",
                "error" if strict or beat.feet_visible == "not_visible" else "warning")
        if beat.zoom is not None and beat.zoom.scale > 1.01:
            add("FOOTWORK_CROP", "步法分拍仍设置了局部裁剪", "取消裁剪后重新确认双方脚部完整")

    if beat.claim_kind == "theory":
        # 理论不能通过一个标签绕过具体事件校验。
        if not re.search(r"练习时|训练时|一般来说|可以练习", beat.text) or COUNTER_RE.search(beat.text) or CAUSE_RE.search(beat.text):
            add("UNSCOPED_THEORY", "理论拍含具体动作/因果断言或未说明是练习建议", "把已发生的动作拆到有证据的动作拍；理论用明确的通用练习措辞")
        return issues

    by_id = {f.get("fact_id"): f for f in facts}
    if len(by_id) != len(facts):
        add("DUPLICATE_FACT_ID", "复核事实 ID 重复，引用有歧义", "为每个动作分配唯一 ID 后重新绑定")
    if not beat.fact_ids:
        add("MISSING_BEAT_EVIDENCE", "分拍缺少已复核事实引用", "逐拍绑定 fact_ids，并核实实际播放区间覆盖动作全过程", "error" if strict else "warning")
        return issues
    linked: list[dict] = []
    for fid in beat.fact_ids:
        fact = by_id.get(fid)
        if fact is None:
            add("UNKNOWN_BEAT_FACT", f"引用不存在的已复核事实 {fid}", "仅引用本精讲 verified_facts 中的 ID")
            continue
        try:
            start, end = float(fact["start_ms"]) / 1000, float(fact["end_ms"]) / 1000
            if not (math.isfinite(start) and math.isfinite(end) and end >= start):
                raise ValueError("invalid interval")
        except (KeyError, TypeError, ValueError):
            add("INVALID_BEAT_FACT", f"事实 {fid} 缺少有效时间范围", "重新复核事实时间")
            continue
        linked.append({**fact, "start_ms": start * 1000, "end_ms": end * 1000})
        if beat.mode == "freeze":
            covered = start - .04 <= beat.start <= end + .04
        else:
            covered = beat.end is not None and beat.start <= start + .04 and beat.end >= end - .04
        if not covered:
            add("BEAT_FACT_OUTSIDE", f"播放区间没有完整覆盖事实 {fid} [{start:.3f}, {end:.3f}]s", "扩展到完整动作（包括收尾），或删除该断言；不可把事实时间静默裁短")
        if FOOTWORK_RE.search(beat.text) and fact.get("feet_visible", "unknown") != "visible":
            add("FOOTWORK_EVIDENCE_MISSING", f"事实 {fid} 未经复核确认脚部完整可见", "在 P03 复核全景脚部证据")

    sequence = beat.claim_kind in ("counter", "causal") or COUNTER_RE.search(beat.text) or CAUSE_RE.search(beat.text)
    if sequence:
        ordered = sorted(linked, key=lambda f: f.get("start_ms", 0))
        if beat.mode == "freeze" or len({f.get('fact_id') for f in linked}) < 2:
            add("SEQUENCE_EVIDENCE_MISSING", "反击/因果描述需要可播放的前因与后果，单帧或单一事实不足", "补齐两段有先后顺序的事实，或改成不带因果的可见动作描述")
        elif any(a.get("end_ms", 0) > b.get("start_ms", 0) for a, b in zip(ordered, ordered[1:])):
            add("SEQUENCE_ORDER_UNCLEAR", "引用的前因与后果区间重叠，无法证明先后顺序", "重新校准动作边界并独立复核因果；时间有序也不等于因果已被证明")
    return issues
