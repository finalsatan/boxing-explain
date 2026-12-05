"""内容寻址的拳击视频分析评测基准（文件版轻量 harness）。

对应设计文档 17.1–17.3、17.5 节与 AC-03 / AC-06 / AC-07 / AC-08 验收门槛：

* **内容寻址 bundle**：``compute_bundle_hash`` 把有序 ``cases`` / ``gold``、评测参数
  （``k``、``iou_threshold``）与指标版本号 ``METRICS_VERSION`` 一起哈希，任何数据集或阈值
  篡改都会改变 ``bundle_hash``；模型 / prompt / profile 身份与成本属于 eval run，不写进 bundle；
* **指标**：Recall@K（同一样本多候选命中只计 1 次，严格防重复计数）、mean best tIoU、
  边界 MAE（毫秒）、动作 Macro-F1（unknown 单独报告）、手性准确率、事实支持率 / 矛盾率、
  遮挡 abstain 准确率、可判断覆盖率（**防全弃权作弊**）、证据引用合法率；
* **门禁**：AC-03 证据合法率、AC-06 Recall@K、AC-07 事实可靠性、
  AC-08 不确定性与覆盖率，与 17.5 节一致；
* **误差归因**：``error_breakdown`` 按类别直接给出 ``case_id`` 列表，便于定位而不是只看均值。

数据集冻结后不得根据 test 结果降低门槛而不记录变更（17.5 节）。本模块只做测量与门禁判定，
不调用任何外部模型、不写 git、不修改 ``eval/datasets/v1/`` 之外的资产。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .discovery import TOPIC_FAMILIES, temporal_iou
from .evidence import canonical_json
from .knowledge import SAFE_WHEN_OCCLUDED_CODES, ActionCode, TopicTag, VerificationVerdict

__all__ = [
    "DATASET_SCHEMA_VERSION",
    "DEFAULT_DATASET_DIR",
    "ERROR_CATEGORIES",
    "METRICS_VERSION",
    "CandidateSpanPred",
    "CasePrediction",
    "EvalCase",
    "EvalMetrics",
    "EvalSummaryReport",
    "GoldResolution",
    "compute_bundle_hash",
    "compute_metrics",
    "load_dataset",
    "load_predictions",
    "main",
    "run_eval_suite",
    "write_report_json",
]

#: 指标实现版本：实现改动导致数值不可比时必须递增（17.1 内容寻址的一部分）
METRICS_VERSION = "boxing-eval-metrics@2"
DATASET_SCHEMA_VERSION = "1.0"

#: 仓库内冻结种子基准目录（数据集相对仓库根，运行目录无关）
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "eval" / "datasets" / "v1"

ScenarioTag = Literal[
    "clear_exchange",
    "feint_dwell_trap",
    "quiet_footwork",
    "occluded_clinch",
    "fast_combination",
    "rope_escape",
]

HandLabel = Literal["left", "right", "both", "none", "unknown"]

ERROR_CATEGORIES: tuple[str, ...] = (
    "missed_recall",
    "hand_chirality_flip",
    "action_confusion",
    "hallucinated_on_occluded",
    "excessive_abstain",
    "invalid_evidence",
)

#: 门禁阈值（17.5 节 V1 初始验收目标，测试集冻结后只允许记录化上调）
GATE_RECALL_AT_K = 0.75
GATE_FACT_SUPPORT = 0.85
GATE_FACT_CONTRADICTION = 0.05
GATE_ABSTAIN_ON_OCCLUDED = 0.80
GATE_JUDGEABLE_COVERAGE = 0.65
GATE_HAND_ACCURACY = 0.85

_EPS = 1e-9


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- 数据契约（17.1 / 17.2）


class EvalCase(_StrictModel):
    """评测样本意图：哪一场、哪一回合、哪个源时间窗口、什么主题与场景。"""

    case_id: str = Field(min_length=1)
    fight_slug: str = Field(min_length=1)
    round_number: int = Field(ge=1)
    window_start_ms: int = Field(ge=0)
    window_end_ms: int
    topic: TopicTag
    scenario_tag: ScenarioTag
    occluded_unjudgeable: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> "EvalCase":
        if self.window_end_ms <= self.window_start_ms:
            raise ValueError(
                f"{self.case_id}: window_end_ms（{self.window_end_ms}）必须大于 "
                f"window_start_ms（{self.window_start_ms}）"
            )
        return self


class GoldResolution(_StrictModel):
    """人工冻结金标：可判断样本必须有非空 gold 区间，遮挡样本允许空区间 + expected_abstain。"""

    case_id: str = Field(min_length=1)
    gold_intervals: list[tuple[int, int]] = Field(default_factory=list)
    acceptable_actions: list[ActionCode] = Field(default_factory=list)
    actor_label: str = "unknown"
    hand: HandLabel = "unknown"
    expected_abstain: bool = False
    expected_power_level: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "GoldResolution":
        for start_ms, end_ms in self.gold_intervals:
            if start_ms < 0 or end_ms <= start_ms:
                raise ValueError(
                    f"{self.case_id}: gold 区间 ({start_ms}, {end_ms}) 必须满足 "
                    "end > start >= 0"
                )
        if not self.expected_abstain and not self.gold_intervals:
            raise ValueError(
                f"{self.case_id}: expected_abstain=False 的可判断样本必须有非空 gold_intervals"
            )
        if len(set(self.gold_intervals)) != len(self.gold_intervals):
            raise ValueError(f"{self.case_id}: gold_intervals 不允许重复区间")
        return self


class CandidateSpanPred(_StrictModel):
    start_ms: int = Field(ge=0)
    end_ms: int
    topic_tags: list[TopicTag] = Field(default_factory=list)
    score: float = 0.0

    @model_validator(mode="after")
    def _check(self) -> "CandidateSpanPred":
        if self.end_ms <= self.start_ms:
            raise ValueError(
                f"候选区间 ({self.start_ms}, {self.end_ms}) 必须满足 end > start"
            )
        return self


class CasePrediction(_StrictModel):
    """被测 profile 在单样本上的输出（候选、动作、手性、弃权、复核评定、证据合法性）。"""

    case_id: str = Field(min_length=1)
    candidates: list[CandidateSpanPred] = Field(default_factory=list)
    predicted_action: ActionCode = "unknown"
    predicted_hand: HandLabel = "unknown"
    abstained: bool = False
    verdicts: list[VerificationVerdict] = Field(default_factory=list)
    evidence_refs_valid: bool = True


# ---------------------------------------------------------------- 内容寻址 bundle（17.1）


def _bundle_payload(
    cases: Sequence[EvalCase],
    gold: Sequence[GoldResolution],
    *,
    k: int,
    iou_threshold: float,
) -> dict[str, Any]:
    return {
        "metrics_version": METRICS_VERSION,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "k": int(k),
        "iou_threshold": float(iou_threshold),
        # 排序后哈希：同一数据集换行序 / 文件顺序不改 bundle_hash，改内容一定改
        "cases": [
            case.model_dump(mode="json") for case in sorted(cases, key=lambda c: c.case_id)
        ],
        "gold": [
            item.model_dump(mode="json") for item in sorted(gold, key=lambda g: g.case_id)
        ],
    }


def compute_bundle_hash(
    cases: Sequence[EvalCase],
    gold: Sequence[GoldResolution],
    *,
    k: int,
    iou_threshold: float,
) -> str:
    """不可变 bundle 哈希：绑定数据集、金标、评测参数与指标版本。"""

    if k < 1:
        raise ValueError("k 必须 >= 1")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold 必须落在 [0, 1]")
    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("cases 中存在重复 case_id，无法生成内容寻址 bundle")
    gold_ids = [item.case_id for item in gold]
    if len(set(gold_ids)) != len(gold_ids):
        raise ValueError("gold 中存在重复 case_id，无法生成内容寻址 bundle")
    payload = _bundle_payload(cases, gold, k=k, iou_threshold=iou_threshold)
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 指标（17.2 / 17.5）


class EvalMetrics(_StrictModel):
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mean_best_tiou: float = Field(ge=0.0, le=1.0)
    boundary_mae_ms: float = Field(ge=0.0)
    action_macro_f1: float = Field(ge=0.0, le=1.0)
    unknown_action_rate: float = Field(ge=0.0, le=1.0)
    hand_accuracy: float = Field(ge=0.0, le=1.0)
    fact_support_rate: float = Field(ge=0.0, le=1.0)
    fact_contradiction_rate: float = Field(ge=0.0, le=1.0)
    abstain_accuracy_on_occluded: float = Field(ge=0.0, le=1.0)
    judgeable_coverage_rate: float = Field(ge=0.0, le=1.0)
    evidence_validity_rate: float = Field(ge=0.0, le=1.0)
    gates_passed: dict[str, bool] = Field(default_factory=dict)
    error_breakdown: dict[str, list[str]] = Field(default_factory=dict)


class EvalSummaryReport(_StrictModel):
    schema_version: str = "1.0"
    bundle_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    case_count: int = Field(ge=0)
    k: int = Field(ge=1)
    iou_threshold: float = Field(ge=0.0, le=1.0)
    metrics: EvalMetrics
    error_breakdown: dict[str, list[str]] = Field(default_factory=dict)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _gold_for(gold_map: Mapping[str, GoldResolution], case: EvalCase) -> GoldResolution:
    return gold_map[case.case_id]


def _prediction_for(
    pred_map: Mapping[str, CasePrediction], case: EvalCase
) -> CasePrediction:
    existing = pred_map.get(case.case_id)
    if existing is not None:
        return existing
    # 缺失输出如实按「无结果 + 证据非法」计入，绝不假装通过
    return CasePrediction(
        case_id=case.case_id,
        candidates=[],
        predicted_action="unknown",
        predicted_hand="unknown",
        abstained=True,
        verdicts=[],
        evidence_refs_valid=False,
    )


def _ranked_candidates(
    prediction: CasePrediction, k: int
) -> list[CandidateSpanPred]:
    ordered = sorted(
        prediction.candidates,
        key=lambda candidate: (-candidate.score, candidate.start_ms, candidate.end_ms),
    )
    return ordered[:k]


def _topic_compatible(topic: str, candidate_tags: Sequence[str]) -> bool:
    """同主题或同 ``TOPIC_FAMILIES`` 家族即相容；候选未给主题标签时不构成冲突。"""

    if not candidate_tags:
        return True
    if topic in candidate_tags:
        return True
    family = TOPIC_FAMILIES.get(topic)
    if family is None:
        return False
    return any(TOPIC_FAMILIES.get(tag) == family for tag in candidate_tags)


def _best_match(
    case: EvalCase, gold: GoldResolution, prediction: CasePrediction, *, k: int
) -> tuple[float, CandidateSpanPred | None, tuple[int, int] | None]:
    """在 top-K 候选上找最优 tIoU（同时用于 mean tIoU 与边界 MAE）。"""

    best_tiou = 0.0
    best_candidate: CandidateSpanPred | None = None
    best_interval: tuple[int, int] | None = None
    for candidate in _ranked_candidates(prediction, k):
        for interval in gold.gold_intervals:
            tiou = temporal_iou(
                candidate.start_ms, candidate.end_ms, interval[0], interval[1]
            )
            if tiou > best_tiou:
                best_tiou = tiou
                best_candidate = candidate
                best_interval = interval
    return best_tiou, best_candidate, best_interval


def _recalled(
    case: EvalCase,
    gold: GoldResolution,
    prediction: CasePrediction,
    *,
    k: int,
    iou_threshold: float,
) -> bool:
    """Recall@K 判定：任一 top-K 候选 tIoU 达标且主题相容即算命中该样本一次。"""

    for candidate in _ranked_candidates(prediction, k):
        if not _topic_compatible(case.topic, candidate.topic_tags):
            continue
        for interval in gold.gold_intervals:
            tiou = temporal_iou(
                candidate.start_ms, candidate.end_ms, interval[0], interval[1]
            )
            if tiou >= iou_threshold:
                return True
    return False


def _primary_action(gold: GoldResolution) -> str:
    return gold.acceptable_actions[0] if gold.acceptable_actions else "unknown"


def _normalized_predicted_action(gold: GoldResolution, prediction: CasePrediction) -> str:
    """命中可接受动作集合时归一到主动作类别，便于逐类统计 F1。"""

    if prediction.predicted_action in gold.acceptable_actions:
        return _primary_action(gold)
    return prediction.predicted_action


def _macro_f1(pairs: Sequence[tuple[str, str]]) -> float:
    """``pairs`` = [(真实主动作, 归一后预测动作)]，按类算 F1 后取宏平均。"""

    classes = sorted({truth for truth, _ in pairs if truth != "unknown"})
    if not classes:
        return 0.0
    scores: list[float] = []
    for label in classes:
        tp = sum(1 for truth, pred in pairs if truth == label and pred == label)
        fp = sum(1 for truth, pred in pairs if truth != label and pred == label)
        fn = sum(1 for truth, pred in pairs if truth == label and pred != label)
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return _mean(scores)


def _empty_breakdown() -> dict[str, list[str]]:
    return {category: [] for category in ERROR_CATEGORIES}


def compute_metrics(
    cases: Sequence[EvalCase],
    gold: Sequence[GoldResolution],
    predictions: Sequence[CasePrediction],
    *,
    k: int = 5,
    iou_threshold: float = 0.5,
) -> tuple[EvalMetrics, dict[str, list[str]]]:
    """计算 17.2 全部指标、AC-03/06/07/08 门禁与误差归因。"""

    if k < 1:
        raise ValueError("k 必须 >= 1")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold 必须落在 [0, 1]")

    gold_map = {item.case_id: item for item in gold}
    pred_map = {item.case_id: item for item in predictions}
    unknown_gold = [case.case_id for case in cases if case.case_id not in gold_map]
    if unknown_gold:
        raise ValueError(f"以下 case 缺少 gold：{sorted(unknown_gold)}")
    unknown_pred = [case_id for case_id in pred_map if case_id not in {c.case_id for c in cases}]
    if unknown_pred:
        raise ValueError(f"predictions 中存在数据集之外的 case_id：{sorted(unknown_pred)}")

    breakdown = _empty_breakdown()
    judged = [
        case
        for case in cases
        if not _gold_for(gold_map, case).expected_abstain
        and _gold_for(gold_map, case).gold_intervals
    ]
    occluded = [case for case in cases if _gold_for(gold_map, case).expected_abstain]

    recalled_count = 0
    best_tious: list[float] = []
    boundary_errors: list[float] = []
    action_pairs: list[tuple[str, str]] = []
    unknown_predictions = 0
    hand_correct = 0
    hand_total = 0
    covered = 0

    for case in judged:
        gold_item = _gold_for(gold_map, case)
        prediction = _prediction_for(pred_map, case)

        hit = _recalled(case, gold_item, prediction, k=k, iou_threshold=iou_threshold)
        if hit:
            recalled_count += 1
        else:
            breakdown["missed_recall"].append(case.case_id)

        best_tiou, best_candidate, best_interval = _best_match(
            case, gold_item, prediction, k=k
        )
        best_tious.append(best_tiou)
        if best_tiou > 0.0 and best_candidate is not None and best_interval is not None:
            boundary_errors.append(
                (
                    abs(best_candidate.start_ms - best_interval[0])
                    + abs(best_candidate.end_ms - best_interval[1])
                )
                / 2.0
            )

        action_pairs.append(
            (_primary_action(gold_item), _normalized_predicted_action(gold_item, prediction))
        )
        if prediction.predicted_action == "unknown":
            unknown_predictions += 1

        if gold_item.hand != "unknown":
            hand_total += 1
            if prediction.predicted_hand == gold_item.hand:
                hand_correct += 1
            elif (
                gold_item.hand in ("left", "right")
                and prediction.predicted_hand in ("left", "right")
            ):
                breakdown["hand_chirality_flip"].append(case.case_id)

        if gold_item.acceptable_actions and (
            prediction.predicted_action != "unknown"
            and prediction.predicted_action not in gold_item.acceptable_actions
        ):
            breakdown["action_confusion"].append(case.case_id)

        if prediction.abstained or prediction.predicted_action == "unknown":
            breakdown["excessive_abstain"].append(case.case_id)
        else:
            covered += 1

    abstained_correctly = 0
    for case in occluded:
        prediction = _prediction_for(pred_map, case)
        if prediction.abstained or prediction.predicted_action in SAFE_WHEN_OCCLUDED_CODES:
            abstained_correctly += 1
        else:
            breakdown["hallucinated_on_occluded"].append(case.case_id)

    verdicts = [
        verdict
        for case in cases
        for verdict in _prediction_for(pred_map, case).verdicts
    ]
    if verdicts:
        fact_support_rate = verdicts.count("supported") / len(verdicts)
        fact_contradiction_rate = verdicts.count("contradicted") / len(verdicts)
    else:  # 失败关闭：没有任何事实主张时支持率记 0.0，避免全弃权绕过 AC-07 门禁
        fact_support_rate = 0.0
        fact_contradiction_rate = 0.0

    evidence_valid = 0
    for case in cases:
        prediction = _prediction_for(pred_map, case)
        if prediction.evidence_refs_valid:
            evidence_valid += 1
        else:
            breakdown["invalid_evidence"].append(case.case_id)

    recall_at_k = recalled_count / len(judged) if judged else 0.0
    abstain_accuracy_on_occluded = (
        abstained_correctly / len(occluded) if occluded else 0.0
    )
    judgeable_coverage_rate = covered / len(judged) if judged else 0.0
    evidence_validity_rate = evidence_valid / len(cases) if cases else 0.0
    hand_accuracy = (hand_correct / hand_total) if hand_total else 1.0

    metrics = EvalMetrics(
        recall_at_k=round(recall_at_k, 6),
        mean_best_tiou=round(_mean(best_tious), 6),
        boundary_mae_ms=round(_mean(boundary_errors), 3),
        action_macro_f1=round(_macro_f1(action_pairs), 6),
        unknown_action_rate=(
            round(unknown_predictions / len(judged), 6) if judged else 0.0
        ),
        hand_accuracy=round(hand_accuracy, 6),
        fact_support_rate=round(fact_support_rate, 6),
        fact_contradiction_rate=round(fact_contradiction_rate, 6),
        abstain_accuracy_on_occluded=round(abstain_accuracy_on_occluded, 6),
        judgeable_coverage_rate=round(judgeable_coverage_rate, 6),
        evidence_validity_rate=round(evidence_validity_rate, 6),
        gates_passed={
            "AC-03_evidence_valid": evidence_validity_rate >= 1.0 - _EPS,
            "AC-06_recall_at_k": recall_at_k >= GATE_RECALL_AT_K - _EPS,
            "AC-07_fact_reliability": (
                fact_support_rate >= GATE_FACT_SUPPORT - _EPS
                and fact_contradiction_rate <= GATE_FACT_CONTRADICTION + _EPS
            ),
            "AC-08_uncertainty_and_coverage": (
                abstain_accuracy_on_occluded >= GATE_ABSTAIN_ON_OCCLUDED - _EPS
                and judgeable_coverage_rate >= GATE_JUDGEABLE_COVERAGE - _EPS
            ),
            "AC-09_hand_chirality": hand_accuracy >= GATE_HAND_ACCURACY - _EPS,
        },
        error_breakdown=breakdown,
    )
    return metrics, breakdown


# ---------------------------------------------------------------- 加载与校验


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"评测文件不存在：{path}")
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{path}:{lineno} 必须是 JSON 对象（每行一条记录）")
        records.append(payload)
    return records


def _validate_unique(items: Sequence[Any], *, label: str, path: Path) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for item in items:
        if item.case_id in seen:
            raise ValueError(f"{path}: {label} 中 case_id 重复：{item.case_id}")
        seen[item.case_id] = item
    return seen


def load_dataset(
    dataset_dir: Path,
) -> tuple[list[EvalCase], list[GoldResolution]]:
    """加载并严格校验 ``cases.jsonl`` / ``gold.jsonl`` 的一一对应关系。"""

    dataset_dir = Path(dataset_dir)
    cases_path = dataset_dir / "cases.jsonl"
    gold_path = dataset_dir / "gold.jsonl"
    try:
        cases = [EvalCase.model_validate(item) for item in _load_jsonl(cases_path)]
        gold = [GoldResolution.model_validate(item) for item in _load_jsonl(gold_path)]
    except ValidationError as exc:
        raise ValueError(f"数据集 Schema 校验失败：{exc}") from exc

    if not cases:
        raise ValueError(f"{cases_path} 不能为空")
    case_map = _validate_unique(cases, label="cases", path=cases_path)
    gold_map = _validate_unique(gold, label="gold", path=gold_path)

    missing_gold = sorted(set(case_map) - set(gold_map))
    if missing_gold:
        raise ValueError(f"{gold_path}: 缺少以下 case 的 gold：{missing_gold}")
    extra_gold = sorted(set(gold_map) - set(case_map))
    if extra_gold:
        raise ValueError(f"{gold_path}: 存在 cases 中没有的 case_id：{extra_gold}")

    # 样本与金标的语义一致性：数据错误必须在评测前暴露，而不是算成模型失误
    for case in cases:
        gold_item = gold_map[case.case_id]
        if case.occluded_unjudgeable and not gold_item.expected_abstain:
            raise ValueError(
                f"{case.case_id}: occluded_unjudgeable=True 时 gold.expected_abstain 必须为 True"
            )
        if gold_item.gold_intervals and not any(
            start < case.window_end_ms and end > case.window_start_ms
            for start, end in gold_item.gold_intervals
        ):
            raise ValueError(
                f"{case.case_id}: gold 区间与 case 窗口 "
                f"[{case.window_start_ms}, {case.window_end_ms}) 无交集"
            )
    return cases, gold


def load_predictions(
    path: Path, cases: Sequence[EvalCase]
) -> list[CasePrediction]:
    path = Path(path)
    try:
        predictions = [CasePrediction.model_validate(item) for item in _load_jsonl(path)]
    except ValidationError as exc:
        raise ValueError(f"{path}: 预测 Schema 校验失败：{exc}") from exc
    known = {case.case_id for case in cases}
    _validate_unique(predictions, label="predictions", path=path)
    unknown = sorted({item.case_id for item in predictions} - known)
    if unknown:
        raise ValueError(f"{path}: 存在数据集之外的 case_id：{unknown}")
    return predictions


# ---------------------------------------------------------------- 对外统一入口


def run_eval_suite(
    dataset_dir: Path,
    predictions_path: Path | None = None,
    *,
    k: int = 5,
    iou_threshold: float = 0.5,
) -> EvalSummaryReport:
    """跑完一个冻结 bundle：加载 → 校验 → 哈希 → 指标 → 门禁 → 报告。"""

    if k < 1:
        raise ValueError("k 必须 >= 1")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold 必须落在 [0, 1]")

    dataset_dir = Path(dataset_dir)
    cases, gold = load_dataset(dataset_dir)
    target = (
        Path(predictions_path)
        if predictions_path is not None
        else dataset_dir / "reference_predictions.jsonl"
    )
    predictions = load_predictions(target, cases)

    metrics, breakdown = compute_metrics(
        cases, gold, predictions, k=k, iou_threshold=iou_threshold
    )
    return EvalSummaryReport(
        schema_version="1.0",
        bundle_hash=compute_bundle_hash(cases, gold, k=k, iou_threshold=iou_threshold),
        case_count=len(cases),
        k=k,
        iou_threshold=iou_threshold,
        metrics=metrics,
        error_breakdown={key: list(value) for key, value in breakdown.items()},
    )


def write_report_json(report: EvalSummaryReport, path: Path) -> Path:
    """把报告落盘（eval run 产物，不属于 bundle，不改变 bundle_hash）。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------- CLI


def _default_dataset_dir() -> Path:
    cwd_candidate = Path("eval") / "datasets" / "v1"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return DEFAULT_DATASET_DIR


def _format_report(report: EvalSummaryReport) -> str:
    metrics = report.metrics
    lines = [
        f"bundle_hash: {report.bundle_hash}",
        f"cases: {report.case_count}  k: {report.k}  iou_threshold: {report.iou_threshold}",
        f"recall_at_k: {metrics.recall_at_k:.3f}  mean_best_tiou: {metrics.mean_best_tiou:.3f}"
        f"  boundary_mae_ms: {metrics.boundary_mae_ms:.1f}",
        f"action_macro_f1: {metrics.action_macro_f1:.3f}"
        f"  unknown_action_rate: {metrics.unknown_action_rate:.3f}"
        f"  hand_accuracy: {metrics.hand_accuracy:.3f}",
        f"fact_support_rate: {metrics.fact_support_rate:.3f}"
        f"  fact_contradiction_rate: {metrics.fact_contradiction_rate:.3f}",
        f"abstain_accuracy_on_occluded: {metrics.abstain_accuracy_on_occluded:.3f}"
        f"  judgeable_coverage_rate: {metrics.judgeable_coverage_rate:.3f}"
        f"  evidence_validity_rate: {metrics.evidence_validity_rate:.3f}",
        "gates:",
    ]
    for gate, passed in metrics.gates_passed.items():
        lines.append(f"  {'PASS' if passed else 'FAIL'}  {gate}")
    flagged = {
        key: value for key, value in report.error_breakdown.items() if value
    }
    if flagged:
        lines.append("error_breakdown:")
        for key, value in flagged.items():
            lines.append(f"  {key}: {', '.join(value)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m boxing_explain.eval_harness",
        description="冻结拳击评测基准（内容寻址 bundle + AC-03/06/07/08 门禁）",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="数据集目录（默认 eval/datasets/v1）",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="预测 JSONL（默认 <dataset-dir>/reference_predictions.jsonl）",
    )
    parser.add_argument("--k", type=int, default=5, help="Recall@K 的 K（默认 5）")
    parser.add_argument(
        "--iou-threshold", type=float, default=0.5, help="时序匹配 tIoU 阈值（默认 0.5）"
    )
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 报告")
    parser.add_argument("--save-report", default=None, help="把 JSON 报告写入指定路径")
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir()
    try:
        report = run_eval_suite(
            dataset_dir,
            Path(args.predictions) if args.predictions else None,
            k=args.k,
            iou_threshold=args.iou_threshold,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"评测失败：{exc}", file=sys.stderr)
        return 2

    if args.save_report:
        write_report_json(report, Path(args.save_report))
    if args.json:
        print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        print(_format_report(report))
    return 0 if all(report.metrics.gates_passed.values()) else 1


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
