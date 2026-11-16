"""Unit tests for evaluation metrics, latency, OCR accuracy and safety gates.

These tests use synthetic rows only.  They deliberately avoid loading the real
gallery so the metric definitions can be checked quickly and deterministically.
"""

from __future__ import annotations

import json

from src.evaluate import (
    _ocr_accuracy,
    _parts_match,
    _row_is_claimed,
    character_accuracy,
    check_wrong_confident_regression,
    compute_metrics,
    compute_wrong_confident_rates,
    latency_summary,
    percentile,
)
from src.metadata_utils import ReferenceCandidate


def row(
    *,
    tier_key: str = "no_match",
    correct_top1: bool = False,
    correct_top3: bool = False,
    split: str = "closed_set",
    ground_truth_imprint: str = "",
    ocr_character_accuracy: float | None = None,
) -> dict:
    return {
        "tier_key": tier_key,
        "match_status": "candidate" if tier_key == "match" else tier_key,
        "correct_top1": correct_top1,
        "correct_top3": correct_top3,
        "split": split,
        "ground_truth_imprint": ground_truth_imprint,
        "ocr_character_accuracy": ocr_character_accuracy,
    }


def test_percentile_uses_linear_interpolation():
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0.0) == 10.0
    assert percentile(values, 0.5) == 25.0
    assert percentile(values, 1.0) == 40.0
    assert percentile(values, 0.95) == 38.5
    assert percentile([], 0.5) is None
    assert percentile([7.0], 0.95) == 7.0


def test_latency_summary_reports_warm_percentiles():
    summary = latency_summary([100.0, 200.0, 300.0])
    assert summary["status"] == "ok"
    assert summary["samples"] == 3
    assert summary["p50_ms"] == 200.0
    assert summary["p95_ms"] == 290.0
    assert latency_summary([])["status"] == "insufficient_data"


def test_character_accuracy_ignores_spacing_and_punctuation():
    assert character_accuracy("APO 250", "APO250") == 1.0
    assert character_accuracy("APO-250", "APO 250") == 1.0
    assert character_accuracy("", "APO250") == 0.0
    assert character_accuracy("APO250", "") is None

    score = character_accuracy("APO 260", "APO 250")
    assert score is not None
    assert abs(score - (5.0 / 6.0)) < 1e-9


def test_compute_metrics_reports_safety_and_retrieval_metrics():
    rows = [
        row(tier_key="match", correct_top1=True, correct_top3=True),
        row(tier_key="match", correct_top1=False, correct_top3=True),
        row(tier_key="uncertain", correct_top1=True, correct_top3=True),
        row(tier_key="no_match", correct_top1=False, correct_top3=False, split="open_set"),
    ]

    metrics = compute_metrics(rows, top_k=3)

    assert metrics["status"] == "ok"
    assert metrics["queries"] == 4
    assert metrics["top1_accuracy"] == 0.5
    assert metrics["top3_accuracy"] == 0.75
    assert metrics["claimed"] == 2
    assert metrics["coverage"] == 0.5
    assert metrics["abstention_rate"] == 0.5
    assert metrics["wrong_confident"] == 1
    assert metrics["wrong_confident_rate"] == 0.25
    assert metrics["wrong_confident_rate_claimed"] == 0.5
    assert metrics["selective_accuracy"] == 0.5
    assert metrics["selective_risk"] == 0.5
    assert metrics["tier_counts"] == {"match": 2, "uncertain": 1, "no_match": 1}
    assert metrics["tier_confusion"]["match"] == {
        "total": 2,
        "correct": 1,
        "incorrect": 1,
    }
    assert metrics["unknown_queries"] == 1
    assert metrics["unknown_rejection_rate"] == 1.0


def test_compute_metrics_empty_is_explicit_not_fabricated():
    metrics = compute_metrics([], top_k=3)
    assert metrics["status"] == "insufficient_data"
    assert metrics["queries"] == 0
    assert metrics["top1_accuracy"] is None
    assert metrics["coverage"] is None
    assert metrics["wrong_confident_rate"] is None
    assert metrics["selective_accuracy"] is None


def test_claimed_detection_handles_new_and_legacy_rows():
    assert _row_is_claimed({"tier_key": "match", "correct_top1": False}) is True
    assert _row_is_claimed({"tier_key": "uncertain"}) is False
    assert _row_is_claimed({"match_status": "candidate"}) is True
    assert _row_is_claimed({"match_status": "uncertain", "abstained": True}) is False
    assert _row_is_claimed({"abstained": False}) is True
    assert _row_is_claimed({"claimed": False, "tier_key": "match"}) is False


def test_parts_match_only_compares_part_when_both_are_present():
    truth = ReferenceCandidate(
        image_path=None,  # type: ignore[arg-type]
        pill_name="Example",
        ndc11="60505130801",
        part="1",
    )
    assert _parts_match({"ndc11": "60505130801", "part": "1"}, truth) is True
    assert _parts_match({"ndc11": "60505130801", "part": "2"}, truth) is False
    assert _parts_match({"ndc11": "60505130801", "part": ""}, truth) is True
    assert _parts_match({"ndc11": "00000000000", "part": "1"}, truth) is False


def test_ocr_accuracy_requires_annotations():
    rows = [row(), row()]
    result = _ocr_accuracy(rows)
    assert result["status"] == "insufficient_annotations"
    assert result["annotated_queries"] == 0
    assert result["mean_character_accuracy"] is None

    annotated = [
        row(ground_truth_imprint="APO 250", ocr_character_accuracy=1.0),
        row(ground_truth_imprint="L484", ocr_character_accuracy=0.5),
        row(),
    ]
    result = _ocr_accuracy(annotated)
    assert result["status"] == "ok"
    assert result["annotated_queries"] == 2
    assert result["mean_character_accuracy"] == 0.75
    assert result["exact_match_rate"] == 0.5


def _baseline(tmp_path, per_image):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"per_image": per_image}), encoding="utf-8")
    return path


def test_regression_gate_passes_when_no_wrong_claim_is_added(tmp_path):
    baseline = _baseline(
        tmp_path,
        [
            {"abstained": True, "correct_top1": True},
            {"abstained": True, "correct_top1": False},
        ],
    )
    observed = [
        row(tier_key="no_match", correct_top1=True),
        row(tier_key="uncertain", correct_top1=False),
    ]
    result = check_wrong_confident_regression(observed, baseline_path=baseline)
    assert result["baseline_rate"] == 0.0
    assert result["observed_rate"] == 0.0
    assert result["failed"] is False
    assert result["status"] == "ok"


def test_regression_gate_fails_on_new_wrong_claim(tmp_path):
    baseline = _baseline(tmp_path, [{"abstained": True, "correct_top1": True}])
    observed = [
        row(tier_key="match", correct_top1=False),
        row(tier_key="no_match", correct_top1=True),
    ]
    result = check_wrong_confident_regression(observed, baseline_path=baseline)
    assert result["observed_rate"] == 0.5
    assert result["failed"] is True
    assert result["status"] == "regression"


def test_regression_gate_respects_baseline_and_tolerance(tmp_path):
    baseline = _baseline(
        tmp_path,
        [
            {"tier_key": "match", "correct_top1": False},
            {"abstained": True, "correct_top1": True},
        ],
    )
    observed = [
        row(tier_key="match", correct_top1=False),
        row(tier_key="no_match", correct_top1=False),
        row(tier_key="no_match", correct_top1=False),
        row(tier_key="no_match", correct_top1=False),
    ]
    strict = check_wrong_confident_regression(observed, baseline_path=baseline)
    assert strict["baseline_rate"] == 0.5
    assert strict["observed_rate"] == 0.25
    assert strict["failed"] is False

    allowed = check_wrong_confident_regression(
        observed,
        baseline_path=baseline,
        tolerance=0.25,
    )
    assert allowed["ceiling"] == 0.75
    assert allowed["failed"] is False

    worse = [
        row(tier_key="match", correct_top1=False),
        row(tier_key="match", correct_top1=False),
        row(tier_key="match", correct_top1=False),
        row(tier_key="no_match", correct_top1=False),
    ]
    tripped = check_wrong_confident_regression(worse, baseline_path=baseline)
    assert tripped["observed_rate"] == 0.75
    assert tripped["failed"] is True


def test_wrong_confident_rates_keep_both_denominators():
    rates = compute_wrong_confident_rates(
        [
            row(tier_key="match", correct_top1=False),
            row(tier_key="match", correct_top1=True),
            row(tier_key="uncertain", correct_top1=False),
            row(tier_key="no_match", correct_top1=False),
        ]
    )
    assert rates["queries"] == 4
    assert rates["claimed"] == 2
    assert rates["wrong_confident"] == 1
    assert rates["rate"] == 0.25
    assert rates["rate_claimed"] == 0.5
