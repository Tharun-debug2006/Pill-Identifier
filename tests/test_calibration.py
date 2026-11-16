import json

import numpy as np

from src.calibration import FEATURE_NAMES, CalibrationModel, compute_tier_result
from src.config import TIER_MATCH_LABEL, TIER_NO_MATCH_LABEL
from src.splits import assign_group_splits
from src.train_calibration import _ocr_query_variants


def _imprint(status="compatible", similarity=0.9):
    return {
        "status": status,
        "similarity": similarity,
        "tokens": [
            {"normalized": "APO", "reliable": True},
            {"normalized": "250", "reliable": True},
        ],
        "query_token_count": 2,
        "reference_token_count": 3,
        "reliable_token_count": 2,
        "weak_tokens": [],
    }


def _trained_model():
    return CalibrationModel(
        coefficients=np.array([5.0] + [0.0] * (len(FEATURE_NAMES) - 1)),
        intercept=-1.0,
        calibration_x=[-10.0, 4.0],
        calibration_y=[0.0, 1.0],
        trained=True,
    )


def test_untrained_fallback_can_never_match():
    result = compute_tier_result(
        visual_similarity=0.95,
        imprint=_imprint(),
        shape_color_similarity=1.0,
        ocr_confidence=0.95,
        query_imprint="APO 250",
        reference_imprint="APO CIP 250",
        coverage=1.0,
        margin=0.5,
        calibration_model=CalibrationModel.default(),
    )
    assert result.tier != TIER_MATCH_LABEL
    assert "calibration_model_missing" in result.reason_codes


def test_all_evidence_can_match_with_trained_calibrator():
    result = compute_tier_result(
        visual_similarity=0.95,
        imprint=_imprint(),
        shape_color_similarity=1.0,
        ocr_confidence=0.95,
        query_imprint="APO 250",
        reference_imprint="APO CIP 250",
        coverage=1.0,
        margin=0.5,
        calibration_model=_trained_model(),
    )
    assert result.tier == TIER_MATCH_LABEL
    assert result.tier_key == "match"
    assert all(result.gates_passed.values())


def test_single_token_cannot_match_even_with_strong_visual_evidence():
    imprint = _imprint()
    imprint.update(
        {
            "tokens": [{"normalized": "2", "reliable": False, "reason_codes": ["token_too_short"]}],
            "query_token_count": 1,
            "reliable_token_count": 0,
            "weak_tokens": ["2"],
        }
    )
    result = compute_tier_result(
        visual_similarity=0.99,
        imprint=imprint,
        shape_color_similarity=1.0,
        ocr_confidence=0.99,
        query_imprint="2",
        reference_imprint="APO CIP 250",
        coverage=1.0,
        margin=0.8,
        calibration_model=_trained_model(),
    )
    assert result.tier == TIER_NO_MATCH_LABEL
    assert result.gates_passed["imprint_token_count"] is False
    assert result.gates_passed["no_weak_token"] is False


def test_failed_segmentation_cannot_match():
    result = compute_tier_result(
        visual_similarity=0.99,
        imprint=_imprint(),
        shape_color_similarity=1.0,
        ocr_confidence=0.95,
        query_imprint="APO 250",
        reference_imprint="APO CIP 250",
        coverage=1.0,
        segmentation_ok=False,
        segmentation_reason_codes=["multiple_pills_detected"],
        margin=0.8,
        calibration_model=_trained_model(),
    )
    assert result.tier == TIER_NO_MATCH_LABEL
    assert "multiple_pills_detected" in result.reason_codes


def test_calibration_artifact_round_trip(tmp_path):
    path = tmp_path / "calibration.json"
    model = _trained_model()
    model.save(path)
    loaded = CalibrationModel.load(path)
    assert loaded is not None
    assert loaded.trained is True
    assert loaded.feature_names == model.feature_names
    expected_features = np.array([0.9] + [0.0] * (len(FEATURE_NAMES) - 1))
    assert loaded.predict_proba(expected_features) == model.predict_proba(
        expected_features
    )


def test_ocr_omission_augmentation_is_generic_and_token_based():
    variants = _ocr_query_variants("APO CIP 250")
    assert variants[0] == ("APO CIP 250", 1.0, "full")
    partial_queries = {text for text, _confidence, kind in variants if kind != "full"}
    assert partial_queries == {"CIP 250", "APO 250", "APO CIP"}
    assert all(len(query.split()) >= 2 for query in partial_queries)


def test_group_splits_are_deterministic_and_disjoint():
    groups = [f"ndc11:{index}|part:1" for index in range(500)]
    first = assign_group_splits(groups)
    second = assign_group_splits(list(reversed(groups)))
    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}
    assert all(group in first for group in groups)
