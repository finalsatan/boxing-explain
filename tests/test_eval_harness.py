"""离线契约测试：内容寻址拳击评测基准（bundle hash / 17.2 指标 / AC-03/06/07/08 门禁）。

纯离线零网络、零模型调用：
``uv run --offline --no-project --python 3.12 --with pytest --with pydantic --with pillow --with numpy \
python -m pytest tests/test_eval_harness.py -v``
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from boxing_explain.eval_harness import (
    DEFAULT_DATASET_DIR,
    ERROR_CATEGORIES,
    CandidateSpanPred,
    CasePrediction,
    EvalCase,
    GoldResolution,
    compute_bundle_hash,
    compute_metrics,
    load_dataset,
    load_predictions,
    main,
    run_eval_suite,
    write_report_json,
)

DATASET_DIR = Path(__file__).resolve().parent.parent / "eval" / "datasets" / "v1"
REFERENCE_PREDICTIONS = DATASET_DIR / "reference_predictions.jsonl"
FIGHT_SLUG = "2022-05-07_canelo-vs-bivol"

OCCLUDED_CASE = "cb-r08-04-occluded-clinch-headlock"
HAND_CASE = "cb-r08-02-press-along-ropes"  # gold.hand == "right"


# ---------------------------------------------------------------- 夹具helper


def _case(
    case_id: str = "case-1",
    *,
    window_start_ms: int = 0,
    window_end_ms: int = 10_000,
    topic: str = "punch",
    scenario_tag: str = "clear_exchange",
    occluded: bool = False,
) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        fight_slug=FIGHT_SLUG,
        round_number=1,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        topic=topic,  # type: ignore[arg-type]
        scenario_tag=scenario_tag,  # type: ignore[arg-type]
        occluded_unjudgeable=occluded,
        notes="单元测试样本",
    )


def _gold(
    case_id: str = "case-1",
    *,
    intervals: list[tuple[int, int]] | None = None,
    actions: list[str] | None = None,
    hand: str = "unknown",
    expected_abstain: bool = False,
) -> GoldResolution:
    return GoldResolution(
        case_id=case_id,
        gold_intervals=intervals if intervals is not None else [(1_000, 4_000)],
        acceptable_actions=actions or ["jab"],  # type: ignore[arg-type]
        hand=hand,  # type: ignore[arg-type]
        expected_abstain=expected_abstain,
    )


def _cand(
    start_ms: int,
    end_ms: int,
    *,
    tags: list[str] | None = None,
    score: float = 0.9,
) -> CandidateSpanPred:
    return CandidateSpanPred(
        start_ms=start_ms, end_ms=end_ms, topic_tags=tags or ["punch"], score=score  # type: ignore[arg-type]
    )


def _pred(
    case_id: str = "case-1",
    *,
    candidates: list[CandidateSpanPred] | None = None,
    action: str = "jab",
    hand: str = "unknown",
    abstained: bool = False,
    verdicts: list[str] | None = None,
    evidence_valid: bool = True,
) -> CasePrediction:
    return CasePrediction(
        case_id=case_id,
        candidates=candidates or [],
        predicted_action=action,  # type: ignore[arg-type]
        predicted_hand=hand,  # type: ignore[arg-type]
        abstained=abstained,
        verdicts=verdicts or [],  # type: ignore[arg-type]
        evidence_refs_valid=evidence_valid,
    )


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _case_payload(case_id: str, **overrides) -> dict:
    payload = {
        "case_id": case_id,
        "fight_slug": FIGHT_SLUG,
        "round_number": 1,
        "window_start_ms": 0,
        "window_end_ms": 10_000,
        "topic": "punch",
        "scenario_tag": "clear_exchange",
        "occluded_unjudgeable": False,
        "notes": "",
    }
    payload.update(overrides)
    return payload


def _gold_payload(case_id: str, **overrides) -> dict:
    payload = {
        "case_id": case_id,
        "gold_intervals": [[1_000, 4_000]],
        "acceptable_actions": ["jab"],
        "actor_label": "boxer_A",
        "hand": "left",
        "expected_abstain": False,
        "expected_power_level": None,
    }
    payload.update(overrides)
    return payload


def _reference_dataset() -> tuple[list[EvalCase], list[GoldResolution], list[CasePrediction]]:
    cases, gold = load_dataset(DATASET_DIR)
    predictions = load_predictions(REFERENCE_PREDICTIONS, cases)
    return cases, gold, predictions


def _patch_prediction(
    predictions: list[CasePrediction], case_id: str, **updates
) -> list[CasePrediction]:
    patched: list[CasePrediction] = []
    for prediction in predictions:
        if prediction.case_id == case_id:
            prediction = prediction.model_copy(update=updates)
        patched.append(prediction)
    return patched


# ---------------------------------------------------------------- 1. 冻结种子基准


def test_default_dataset_dir_points_at_frozen_v1() -> None:
    assert DEFAULT_DATASET_DIR.is_dir()
    assert DEFAULT_DATASET_DIR == DATASET_DIR


def test_frozen_v1_dataset_loads_with_one_to_one_gold() -> None:
    cases, gold = load_dataset(DATASET_DIR)
    assert len(cases) == 12 == len(gold)
    assert [case.case_id for case in cases] == [item.case_id for item in gold]
    assert len({case.case_id for case in cases}) == 12
    assert {case.fight_slug for case in cases} == {FIGHT_SLUG}
    assert {case.round_number for case in cases} == {1, 8, 9}

    scenarios = Counter(case.scenario_tag for case in cases)
    assert scenarios["clear_exchange"] + scenarios["fast_combination"] >= 3
    assert scenarios["quiet_footwork"] + scenarios["rope_escape"] >= 2
    assert scenarios["feint_dwell_trap"] >= 2
    assert scenarios["occluded_clinch"] >= 3

    gold_map = {item.case_id: item for item in gold}
    occluded = [case for case in cases if case.occluded_unjudgeable]
    assert len(occluded) >= 3
    for case in occluded:
        assert gold_map[case.case_id].expected_abstain is True
    judgeable = [case for case in cases if not gold_map[case.case_id].expected_abstain]
    assert len(judgeable) == 9
    assert all(gold_map[case.case_id].gold_intervals for case in judgeable)


def test_reference_predictions_pass_all_four_gates() -> None:
    report = run_eval_suite(DATASET_DIR)
    assert report.schema_version == "1.0"
    assert report.case_count == 12
    assert report.k == 5
    assert report.iou_threshold == 0.5
    assert len(report.bundle_hash) == 64 and int(report.bundle_hash, 16) >= 0

    metrics = report.metrics
    assert set(metrics.gates_passed) == {
        "AC-03_evidence_valid",
        "AC-06_recall_at_k",
        "AC-07_fact_reliability",
        "AC-08_uncertainty_and_coverage",
        "AC-09_hand_chirality",
    }
    assert all(metrics.gates_passed.values()), metrics.gates_passed

    assert metrics.recall_at_k == pytest.approx(8 / 9, abs=1e-6)
    assert metrics.abstain_accuracy_on_occluded == 1.0
    assert metrics.judgeable_coverage_rate == 1.0
    assert metrics.evidence_validity_rate == 1.0
    assert metrics.fact_support_rate >= 0.85
    assert metrics.fact_contradiction_rate <= 0.05
    assert 0.0 < metrics.boundary_mae_ms < 200.0
    assert metrics.hand_accuracy == 1.0
    assert metrics.unknown_action_rate == 0.0
    assert 0.0 < metrics.action_macro_f1 <= 1.0

    # 基线刻意保留 1 处漏召回 + 1 处动作混淆，证明门禁不是靠完美数据通过
    assert report.error_breakdown["missed_recall"] == [
        "cb-r09-02-feint-double-jab-straight-close"
    ]
    assert report.error_breakdown["action_confusion"] == [
        "cb-r09-02-feint-double-jab-straight-close"
    ]
    assert report.error_breakdown["invalid_evidence"] == []
    assert report.error_breakdown["hallucinated_on_occluded"] == []
    assert set(report.error_breakdown) == set(ERROR_CATEGORIES)
    assert report.metrics.error_breakdown == report.error_breakdown


def test_run_eval_suite_accepts_explicit_predictions_path() -> None:
    report = run_eval_suite(DATASET_DIR, REFERENCE_PREDICTIONS, k=3, iou_threshold=0.6)
    assert report.k == 3
    assert report.iou_threshold == 0.6
    assert report.bundle_hash != run_eval_suite(DATASET_DIR).bundle_hash


def test_write_report_json_round_trip(tmp_path: Path) -> None:
    report = run_eval_suite(DATASET_DIR)
    path = write_report_json(report, tmp_path / "runs" / "report.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["bundle_hash"] == report.bundle_hash
    assert payload["case_count"] == 12
    assert payload["metrics"]["gates_passed"]["AC-06_recall_at_k"] is True


# ---------------------------------------------------------------- 2. Recall@K 语义


def test_recall_at_k_counts_each_case_at_most_once() -> None:
    case = _case()
    gold = _gold()
    # 同一样本的 3 个高重叠候选全部命中 gold
    hits = _pred(
        candidates=[
            _cand(1_050, 3_950, score=0.9),
            _cand(1_000, 4_000, score=0.8),
            _cand(1_020, 3_980, score=0.7),
        ]
    )
    metrics, breakdown = compute_metrics([case], [gold], [hits], k=5)
    assert metrics.recall_at_k == 1.0
    assert breakdown["missed_recall"] == []

    # 再加一个漏召回样本：分子仍是 1，因此是 0.5 而不是 0.75
    miss_case = _case("case-2", window_start_ms=10_000, window_end_ms=20_000)
    miss_gold = _gold("case-2", intervals=[(11_000, 14_000)])
    miss_pred = _pred("case-2", candidates=[_cand(16_000, 19_000)])
    metrics2, breakdown2 = compute_metrics(
        [case, miss_case], [gold, miss_gold], [hits, miss_pred], k=5
    )
    assert metrics2.recall_at_k == 0.5
    assert breakdown2["missed_recall"] == ["case-2"]


def test_recall_at_k_respects_k_and_topic_compatibility() -> None:
    case = _case()
    gold = _gold()
    # 命中项排在第 2 位：k=1 时不算召回
    prediction = _pred(
        candidates=[
            _cand(8_000, 9_500, score=0.9),  # 不相交，排在前面
            _cand(1_000, 4_000, score=0.8),
        ]
    )
    assert compute_metrics([case], [gold], [prediction], k=1)[0].recall_at_k == 0.0
    assert compute_metrics([case], [gold], [prediction], k=2)[0].recall_at_k == 1.0

    # 时序重叠但主题不相容（punch vs footwork）→ 不召回
    wrong_topic = _pred(candidates=[_cand(1_000, 4_000, tags=["footwork"])])
    assert compute_metrics([case], [gold], [wrong_topic], k=5)[0].recall_at_k == 0.0

    # 同家族主题（punch ↔ combination 都属于 offense）→ 相容
    same_family = _pred(candidates=[_cand(1_000, 4_000, tags=["combination"])])
    assert compute_metrics([case], [gold], [same_family], k=5)[0].recall_at_k == 1.0


# ---------------------------------------------------------------- 3. AC-08 防作弊


def test_total_abstain_cheat_fails_coverage_gate() -> None:
    cases, gold, _ = _reference_dataset()
    cheat = [
        _pred(
            case.case_id,
            candidates=[],
            action="unknown",
            hand="unknown",
            abstained=True,
            evidence_valid=True,
        )
        for case in cases
    ]
    metrics, breakdown = compute_metrics(cases, gold, cheat, k=5, iou_threshold=0.5)

    assert metrics.abstain_accuracy_on_occluded == 1.0  # 遮挡题全对（因为全弃权）
    assert metrics.judgeable_coverage_rate == 0.0  # 但可判断样本零覆盖
    assert metrics.gates_passed["AC-08_uncertainty_and_coverage"] is False
    assert metrics.recall_at_k == 0.0
    assert len(breakdown["excessive_abstain"]) == 9
    assert sorted(breakdown["excessive_abstain"]) == sorted(
        case.case_id for case in cases if not next(
            item for item in gold if item.case_id == case.case_id
        ).expected_abstain
    )


def test_abstain_gate_fails_when_dataset_has_no_occluded_case() -> None:
    # 失败关闭：没有遮挡样本时 abstain 准确率记 0，不允许「无数据即通过」
    case = _case()
    metrics, _ = compute_metrics([case], [_gold()], [_pred(candidates=[_cand(1_000, 4_000)])])
    assert metrics.abstain_accuracy_on_occluded == 0.0
    assert metrics.gates_passed["AC-08_uncertainty_and_coverage"] is False


def test_empty_verdicts_fail_closed_ac07_gate() -> None:
    case = _case()
    metrics, _ = compute_metrics(
        [case], [_gold()], [_pred(candidates=[_cand(1_000, 4_000)], verdicts=[])]
    )
    assert metrics.fact_support_rate == 0.0
    assert metrics.fact_contradiction_rate == 0.0
    assert metrics.gates_passed["AC-07_fact_reliability"] is False


# ---------------------------------------------------------------- 4. 遮挡幻觉拦截


def test_hallucinated_action_on_occluded_case_is_flagged() -> None:
    cases, gold, predictions = _reference_dataset()
    patched = _patch_prediction(
        predictions,
        OCCLUDED_CASE,
        predicted_action="lead_hook",
        abstained=False,
    )
    metrics, breakdown = compute_metrics(cases, gold, patched)
    assert breakdown["hallucinated_on_occluded"] == [OCCLUDED_CASE]
    assert metrics.abstain_accuracy_on_occluded == pytest.approx(2 / 3)
    assert metrics.gates_passed["AC-08_uncertainty_and_coverage"] is False


def test_safe_unspecified_action_counts_as_correct_abstain() -> None:
    cases, gold, predictions = _reference_dataset()
    # 基线里 cb-r08-05 用 punch_unspecified（SAFE_WHEN_OCCLUDED_CODES）表达「看不清」
    metrics, breakdown = compute_metrics(cases, gold, predictions)
    assert breakdown["hallucinated_on_occluded"] == []
    assert metrics.abstain_accuracy_on_occluded == 1.0


# ---------------------------------------------------------------- 5. 手性 / 证据 / 哈希


def test_hand_chirality_flip_is_flagged() -> None:
    cases, gold, predictions = _reference_dataset()
    patched = _patch_prediction(predictions, HAND_CASE, predicted_hand="left")
    metrics, breakdown = compute_metrics(cases, gold, patched)
    assert breakdown["hand_chirality_flip"] == [HAND_CASE]
    assert metrics.hand_accuracy == pytest.approx(8 / 9)


def test_invalid_evidence_fails_ac03() -> None:
    cases, gold, predictions = _reference_dataset()
    patched = _patch_prediction(predictions, OCCLUDED_CASE, evidence_refs_valid=False)
    metrics, breakdown = compute_metrics(cases, gold, patched)
    assert metrics.evidence_validity_rate == pytest.approx(11 / 12)
    assert metrics.gates_passed["AC-03_evidence_valid"] is False
    assert breakdown["invalid_evidence"] == [OCCLUDED_CASE]


def test_missing_predictions_are_not_silently_passed(tmp_path: Path) -> None:
    cases, gold = load_dataset(DATASET_DIR)
    partial = [
        prediction
        for prediction in load_predictions(REFERENCE_PREDICTIONS, cases)
        if prediction.case_id != OCCLUDED_CASE
    ]
    metrics, breakdown = compute_metrics(cases, gold, partial)
    assert OCCLUDED_CASE in breakdown["invalid_evidence"]
    assert metrics.evidence_validity_rate == pytest.approx(11 / 12)
    assert metrics.gates_passed["AC-03_evidence_valid"] is False


def test_bundle_hash_is_content_addressed_and_tamper_evident() -> None:
    cases, gold = load_dataset(DATASET_DIR)
    base = compute_bundle_hash(cases, gold, k=5, iou_threshold=0.5)
    assert len(base) == 64

    # 顺序无关（按 case_id 排序后哈希），参数与内容敏感
    assert base == compute_bundle_hash(list(reversed(cases)), list(reversed(gold)), k=5, iou_threshold=0.5)
    assert base != compute_bundle_hash(cases, gold, k=10, iou_threshold=0.5)
    assert base != compute_bundle_hash(cases, gold, k=5, iou_threshold=0.4)

    tampered_gold = [item.model_copy(deep=True) for item in gold]
    start, end = tampered_gold[0].gold_intervals[0]
    tampered_gold[0].gold_intervals = [(start + 200, end)]
    assert compute_bundle_hash(cases, tampered_gold, k=5, iou_threshold=0.5) != base

    tampered_cases = [case.model_copy(deep=True) for case in cases]
    tampered_cases[0].notes += "（被篡改）"
    assert compute_bundle_hash(tampered_cases, gold, k=5, iou_threshold=0.5) != base

    with pytest.raises(ValueError):
        compute_bundle_hash(cases, gold, k=0, iou_threshold=0.5)
    with pytest.raises(ValueError):
        compute_bundle_hash(cases, gold, k=5, iou_threshold=1.5)
    with pytest.raises(ValueError):
        compute_bundle_hash([cases[0], cases[0]], gold, k=5, iou_threshold=0.5)


# ---------------------------------------------------------------- 6. 数据集完整性


def test_dataset_integrity_errors(tmp_path: Path) -> None:
    # 缺少 gold
    missing = tmp_path / "missing-gold"
    missing.mkdir()
    _write_jsonl(missing / "cases.jsonl", [_case_payload("a"), _case_payload("b")])
    _write_jsonl(missing / "gold.jsonl", [_gold_payload("a")])
    with pytest.raises(ValueError, match="缺少以下 case 的 gold"):
        load_dataset(missing)

    # gold 中存在多余 case
    extra = tmp_path / "extra-gold"
    extra.mkdir()
    _write_jsonl(extra / "cases.jsonl", [_case_payload("a")])
    _write_jsonl(extra / "gold.jsonl", [_gold_payload("a"), _gold_payload("b")])
    with pytest.raises(ValueError, match="cases 中没有的 case_id"):
        load_dataset(extra)

    # 重复 case_id
    duplicated = tmp_path / "duplicated"
    duplicated.mkdir()
    _write_jsonl(duplicated / "cases.jsonl", [_case_payload("a"), _case_payload("a")])
    _write_jsonl(duplicated / "gold.jsonl", [_gold_payload("a")])
    with pytest.raises(ValueError, match="case_id 重复"):
        load_dataset(duplicated)

    # gold 区间与窗口无交集
    disjoint = tmp_path / "disjoint"
    disjoint.mkdir()
    _write_jsonl(disjoint / "cases.jsonl", [_case_payload("a")])
    _write_jsonl(
        disjoint / "gold.jsonl", [_gold_payload("a", gold_intervals=[[50_000, 52_000]])]
    )
    with pytest.raises(ValueError, match="无交集"):
        load_dataset(disjoint)

    # occluded_unjudgeable 与 expected_abstain 必须一致
    inconsistent = tmp_path / "inconsistent"
    inconsistent.mkdir()
    _write_jsonl(
        inconsistent / "cases.jsonl", [_case_payload("a", occluded_unjudgeable=True)]
    )
    _write_jsonl(
        inconsistent / "gold.jsonl", [_gold_payload("a", expected_abstain=False)]
    )
    with pytest.raises(ValueError, match="expected_abstain"):
        load_dataset(inconsistent)


def test_schema_rejections() -> None:
    with pytest.raises(ValueError):
        EvalCase(**_case_payload("a", window_end_ms=0))
    with pytest.raises(ValueError):
        GoldResolution(**_gold_payload("a", gold_intervals=[[1_000, 1_000]]))
    with pytest.raises(ValueError):
        # 可判断样本必须有 gold 区间
        GoldResolution(**_gold_payload("a", gold_intervals=[]))
    with pytest.raises(ValueError):
        CandidateSpanPred(start_ms=1_000, end_ms=1_000)
    with pytest.raises(ValueError):
        CasePrediction(case_id="a", predicted_action="feint")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EvalCase(**_case_payload("a"), unexpected_field=1)  # type: ignore[call-arg]


def test_predictions_with_unknown_case_id_rejected(tmp_path: Path) -> None:
    cases, _ = load_dataset(DATASET_DIR)
    target = tmp_path / "bad-predictions.jsonl"
    _write_jsonl(target, [{"case_id": "not-in-dataset", "candidates": []}])
    with pytest.raises(ValueError, match="数据集之外的 case_id"):
        load_predictions(target, cases)


# ---------------------------------------------------------------- 7. CLI


def test_cli_runs_reference_and_reports_gates(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dataset-dir", str(DATASET_DIR), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["case_count"] == 12
    assert payload["metrics"]["gates_passed"]["AC-08_uncertainty_and_coverage"] is True
    assert payload["bundle_hash"] == run_eval_suite(DATASET_DIR).bundle_hash


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 数据集不存在 → 2
    assert main(["--dataset-dir", str(tmp_path / "nope")]) == 2
    assert "评测失败" in capsys.readouterr().err

    # 门禁失败（全弃权投机模型）→ 1
    cases, _ = load_dataset(DATASET_DIR)
    cheat_path = tmp_path / "cheat.jsonl"
    _write_jsonl(
        cheat_path,
        [
            {
                "case_id": case.case_id,
                "candidates": [],
                "predicted_action": "unknown",
                "predicted_hand": "unknown",
                "abstained": True,
                "verdicts": [],
                "evidence_refs_valid": True,
            }
            for case in cases
        ],
    )
    assert main(["--dataset-dir", str(DATASET_DIR), "--predictions", str(cheat_path)]) == 1
    text = capsys.readouterr().out
    assert "FAIL  AC-08_uncertainty_and_coverage" in text

    # 保存报告 + 人类可读输出
    report_path = tmp_path / "report.json"
    assert (
        main(
            [
                "--dataset-dir",
                str(DATASET_DIR),
                "--save-report",
                str(report_path),
                "--k",
                "5",
                "--iou-threshold",
                "0.5",
            ]
        )
        == 0
    )
    assert json.loads(report_path.read_text(encoding="utf-8"))["case_count"] == 12
