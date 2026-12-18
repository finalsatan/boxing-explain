"""v2 逐事件拳击动作识别评测集与量化评测引擎（对齐方案 §0.3 与 §7）。

与 eval v1（片段级）相比，eval v2 面向真实逐拳标注：
1. 事件检测 P / R / F1（峰值帧容差 ±2 帧，默认约 ±80 ms）；
2. 执行人准确率、清晰样本前/后手准确率、拳型 Macro-F1、前手子类准确率与混淆矩阵；
3. 命中判定准确率、弃权率与覆盖率、按可见度分桶（clear / partial / poor）；
4. 内容寻址 bundle_hash，防止冻结测试集被静默篡改。
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from .schemas import PunchEvent, RoundPerception

EVAL_V2_VERSION = "eval-v2@1"

# 方案 §0.3 验收门槛（可在基线报告中对照，测试集冻结后不得擅自下调）
V2_GATE_ACTOR_ACC = 0.97
V2_GATE_HAND_ROLE_ACC = 0.95
V2_GATE_PUNCH_TYPE_F1 = 0.85
V2_GATE_LEAD_SUBTYPE_ACC = 0.80
V2_GATE_EVENT_RECALL = 0.85
V2_GATE_MAX_ABSTAIN = 0.25


class GoldPunchEvent(BaseModel):
    event_id: str
    actor: Literal["boxer_A", "boxer_B"]
    hand_side: Literal["left", "right"]
    hand_role: Literal["lead", "rear", "unknown"] = "unknown"
    punch_type: Literal["straight", "hook", "uppercut", "overhand", "unknown"] = "unknown"
    lead_subtype: Literal[
        "jab_flick", "jab_power", "jab_double", "post", "paw", "feint", "none", "unknown"
    ] = "none"
    target: Literal["head", "body", "guard", "unknown"] = "unknown"
    outcome: Literal["landed", "blocked", "missed", "unknown"] = "unknown"
    onset_ms: int = Field(ge=0)
    peak_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    visibility: Literal["clear", "partial", "poor"] = "clear"
    human_verified: bool = False
    notes: str = ""


class EvalV2Case(BaseModel):
    case_id: str
    fight_slug: str
    round_number: int
    start_ms: int = 0
    end_ms: int = 0
    fps: float = 25.0
    split: Literal["dev", "test"] = "dev"
    events: list[GoldPunchEvent] = Field(default_factory=list)


class EvalV2Metrics(BaseModel):
    metrics_version: str = EVAL_V2_VERSION
    bundle_hash: str
    num_cases: int
    num_gold_events: int
    num_pred_events: int
    num_matched_events: int
    event_precision: float
    event_recall: float
    event_f1: float
    actor_accuracy: float
    hand_role_accuracy: float
    punch_type_macro_f1: float
    lead_subtype_accuracy: float
    lead_subtype_confusion: dict[str, dict[str, int]] = Field(default_factory=dict)
    outcome_accuracy: float
    abstain_rate: float
    clear_coverage_rate: float
    visibility_buckets: dict[str, dict[str, float]] = Field(default_factory=dict)
    gates: dict[str, bool] = Field(default_factory=dict)


def compute_v2_bundle_hash(cases: Sequence[EvalV2Case], tolerance_frames: int = 2) -> str:
    payload = {
        "version": EVAL_V2_VERSION,
        "tolerance_frames": int(tolerance_frames),
        "cases": [c.model_dump(mode="json") for c in sorted(cases, key=lambda x: x.case_id)],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def export_perception_to_eval_v2_case(
    perception: RoundPerception,
    *,
    fight_slug: str,
    split: Literal["dev", "test"] = "dev",
    only_verified: bool = False,
) -> EvalV2Case:
    """将 RoundPerception 导出为 eval v2 标注用例（可直接作为预标注底稿交人工复核）。"""

    evs = [
        GoldPunchEvent(
            event_id=e.event_id,
            actor=e.actor,
            hand_side=e.hand_side,
            hand_role=e.hand_role,
            punch_type=e.punch_type,
            lead_subtype=e.lead_subtype,
            target=e.target,
            outcome=e.outcome,
            onset_ms=e.onset_ms,
            peak_ms=e.peak_ms,
            end_ms=e.end_ms,
            visibility=e.visibility,
            human_verified=e.human_verified,
            notes=e.notes,
        )
        for e in perception.events
        if (not only_verified or e.human_verified)
    ]
    return EvalV2Case(
        case_id=f"{fight_slug}-r{perception.round_number:02d}",
        fight_slug=fight_slug,
        round_number=perception.round_number,
        start_ms=perception.start_ms,
        end_ms=perception.end_ms,
        fps=perception.fps,
        split=split,
        events=evs,
    )


def _match_events(
    golds: Sequence[GoldPunchEvent],
    preds: Sequence[PunchEvent],
    tol_ms: float,
) -> list[tuple[GoldPunchEvent, PunchEvent]]:
    """一对一贪心事件匹配（优先按时间差最小 + 同执行人 + 同手别匹配）。"""

    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(golds):
        for pi, p in enumerate(preds):
            dt = abs(g.peak_ms - p.peak_ms)
            if dt > tol_ms:
                continue
            penalty = 0.0
            if g.actor != p.actor:
                penalty += 0.45 * tol_ms
            if g.hand_side != p.hand_side:
                penalty += 0.25 * tol_ms
            pairs.append((dt + penalty, gi, pi))

    pairs.sort(key=lambda x: x[0])
    used_g: set[int] = set()
    used_p: set[int] = set()
    matched: list[tuple[GoldPunchEvent, PunchEvent]] = []
    for _, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((golds[gi], preds[pi]))
    return matched


def _macro_f1_labels(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        if tp + fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def evaluate_perception_v2(
    gold_cases: Sequence[EvalV2Case],
    pred_by_case: dict[str, Sequence[PunchEvent]],
    *,
    tolerance_frames: int = 2,
) -> EvalV2Metrics:
    """运行 eval v2 逐事件全维度评测。"""

    bundle_hash = compute_v2_bundle_hash(gold_cases, tolerance_frames=tolerance_frames)

    total_gold = 0
    total_pred = 0
    all_matched: list[tuple[GoldPunchEvent, PunchEvent]] = []
    vis_gold_counts: Counter[str] = Counter()
    vis_matched_counts: Counter[str] = Counter()
    vis_type_correct: Counter[str] = Counter()

    for case in gold_cases:
        tol_ms = max(40.0, float(tolerance_frames) * (1000.0 / max(1.0, case.fps)))
        preds = list(pred_by_case.get(case.case_id, ()))
        total_gold += len(case.events)
        total_pred += len(preds)
        for g in case.events:
            vis_gold_counts[g.visibility] += 1

        matched = _match_events(case.events, preds, tol_ms=tol_ms)
        all_matched.extend(matched)
        for g, p in matched:
            vis_matched_counts[g.visibility] += 1
            if g.punch_type == p.punch_type:
                vis_type_correct[g.visibility] += 1

    n_m = len(all_matched)
    ev_prec = n_m / total_pred if total_pred > 0 else 0.0
    ev_rec = n_m / total_gold if total_gold > 0 else 0.0
    ev_f1 = (2.0 * ev_prec * ev_rec / (ev_prec + ev_rec)) if (ev_prec + ev_rec) > 0 else 0.0

    actor_acc = sum(1 for g, p in all_matched if g.actor == p.actor) / n_m if n_m else 0.0

    clear_matched = [(g, p) for g, p in all_matched if g.visibility == "clear"]
    role_pairs = [(g, p) for g, p in clear_matched if g.hand_role != "unknown"]
    hand_role_acc = (
        sum(1 for g, p in role_pairs if g.hand_role == p.hand_role) / len(role_pairs)
        if role_pairs
        else 0.0
    )

    type_pairs = [(g, p) for g, p in clear_matched if g.punch_type != "unknown"]
    pt_f1 = _macro_f1_labels(
        [g.punch_type for g, _ in type_pairs],
        [p.punch_type for _, p in type_pairs],
        ("straight", "hook", "uppercut", "overhand"),
    )

    # 前手直线家族子类准确率与混淆矩阵
    sub_pairs = [
        (g, p)
        for g, p in clear_matched
        if g.hand_role == "lead" and g.punch_type == "straight" and g.lead_subtype not in ("none", "unknown")
    ]
    sub_acc = (
        sum(1 for g, p in sub_pairs if g.lead_subtype == p.lead_subtype) / len(sub_pairs)
        if sub_pairs
        else 1.0
    )
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for g, p in sub_pairs:
        confusion[g.lead_subtype][p.lead_subtype] += 1

    out_pairs = [(g, p) for g, p in all_matched if g.outcome != "unknown"]
    outcome_acc = (
        sum(1 for g, p in out_pairs if g.outcome == p.outcome) / len(out_pairs)
        if out_pairs
        else 0.0
    )

    # 弃权率（在预测事件中被标为 unknown 的比例）
    abstained = sum(
        1
        for _, p in all_matched
        if p.punch_type == "unknown" or (p.hand_role == "lead" and p.punch_type == "straight" and p.lead_subtype == "unknown")
    )
    abstain_rate = abstained / n_m if n_m else 0.0
    clear_covered = sum(1 for g, p in clear_matched if p.punch_type != "unknown")
    clear_cov_rate = clear_covered / len(clear_matched) if clear_matched else 0.0

    buckets: dict[str, dict[str, float]] = {}
    for vis in ("clear", "partial", "poor"):
        g_cnt = vis_gold_counts.get(vis, 0)
        m_cnt = vis_matched_counts.get(vis, 0)
        buckets[vis] = {
            "gold": float(g_cnt),
            "recall": round(m_cnt / g_cnt, 4) if g_cnt else 0.0,
            "punch_type_acc": round(vis_type_correct.get(vis, 0) / m_cnt, 4) if m_cnt else 0.0,
        }

    gates = {
        "event_recall": ev_rec >= V2_GATE_EVENT_RECALL,
        "actor_accuracy": actor_acc >= V2_GATE_ACTOR_ACC,
        "hand_role_accuracy": hand_role_acc >= V2_GATE_HAND_ROLE_ACC,
        "punch_type_macro_f1": pt_f1 >= V2_GATE_PUNCH_TYPE_F1,
        "lead_subtype_accuracy": sub_acc >= V2_GATE_LEAD_SUBTYPE_ACC,
        "abstain_rate": abstain_rate <= V2_GATE_MAX_ABSTAIN,
    }

    return EvalV2Metrics(
        bundle_hash=bundle_hash,
        num_cases=len(gold_cases),
        num_gold_events=total_gold,
        num_pred_events=total_pred,
        num_matched_events=n_m,
        event_precision=round(ev_prec, 4),
        event_recall=round(ev_rec, 4),
        event_f1=round(ev_f1, 4),
        actor_accuracy=round(actor_acc, 4),
        hand_role_accuracy=round(hand_role_acc, 4),
        punch_type_macro_f1=round(pt_f1, 4),
        lead_subtype_accuracy=round(sub_acc, 4),
        lead_subtype_confusion={k: dict(v) for k, v in confusion.items()},
        outcome_accuracy=round(outcome_acc, 4),
        abstain_rate=round(abstain_rate, 4),
        clear_coverage_rate=round(clear_cov_rate, 4),
        visibility_buckets=buckets,
        gates=gates,
    )


def load_v2_cases(path: Path) -> list[EvalV2Case]:
    cases: list[EvalV2Case] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(EvalV2Case.model_validate_json(line))
    return cases


def save_v2_cases(cases: Sequence[EvalV2Case], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(c.model_dump_json() for c in cases) + ("\n" if cases else "")
    path.write_text(text, encoding="utf-8")
    return path


def format_v2_report(m: EvalV2Metrics) -> str:
    lines = [
        f"=== Eval v2 逐事件评测报告 ({m.metrics_version}) ===",
        f"bundle_hash: {m.bundle_hash[:16]}  cases={m.num_cases}  gold={m.num_gold_events}  pred={m.num_pred_events}  matched={m.num_matched_events}",
        f"Event P/R/F1:      P={m.event_precision:.3f}  R={m.event_recall:.3f}  F1={m.event_f1:.3f}",
        f"Actor / HandRole:  actor={m.actor_accuracy:.3f}  hand_role={m.hand_role_accuracy:.3f}",
        f"Type / Subtype:    punch_type_F1={m.punch_type_macro_f1:.3f}  lead_subtype_acc={m.lead_subtype_accuracy:.3f}",
        f"Outcome / Abstain: outcome={m.outcome_accuracy:.3f}  abstain={m.abstain_rate:.3f}  clear_cov={m.clear_coverage_rate:.3f}",
        "Visibility buckets:",
    ]
    for vis, d in m.visibility_buckets.items():
        lines.append(f"  - {vis:7s}: gold={int(d['gold']):3d}  recall={d['recall']:.3f}  type_acc={d['punch_type_acc']:.3f}")
    gate_str = "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in m.gates.items())
    lines.append(f"Gates: {gate_str}")
    return "\n".join(lines)
