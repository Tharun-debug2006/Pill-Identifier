from src.config import (
    OCR_RELIABLE_CONFIDENCE,
    TOTAL_BASE_WEIGHT,
    WEIGHT_OCR,
    WEIGHT_SHAPE_COLOR,
    WEIGHT_VISUAL,
)
from src.matcher import imprint_comparison, score_candidate


def test_missing_imprint_does_not_boost_score():
    scoring = score_candidate(
        visual_similarity=0.95,
        imprint={"status": "missing", "similarity": None},
        shape_color_similarity=None,
    )
    # Fixed denominator: 0.95*0.6 / 1.0 = 0.57
    assert abs(scoring["score"] - 0.57) < 1e-6
    assert scoring["rejected"] is False
    assert "imprint" in scoring["missing_information"]


def test_conflict_rejected():
    scoring = score_candidate(
        visual_similarity=0.99,
        imprint={"status": "conflict", "similarity": 0.1},
        shape_color_similarity=0.9,
    )
    assert scoring["rejected"] is True
    assert scoring["evidence_status"] == "rejected"


def test_weights_sum_matches_config():
    assert abs((WEIGHT_VISUAL + WEIGHT_OCR + WEIGHT_SHAPE_COLOR) - TOTAL_BASE_WEIGHT) < 1e-12


def test_high_confidence_exact_is_candidate():
    scoring = score_candidate(
        visual_similarity=0.95,
        imprint=imprint_comparison("L484", "L484"),
        shape_color_similarity=1.0,
        imprint_confidence=0.95,
    )
    assert scoring["evidence_status"] == "candidate"
    assert scoring["imprint_reliable"] is True


def test_low_confidence_exact_is_uncertain_and_penalized():
    scoring = score_candidate(
        visual_similarity=0.99,
        imprint=imprint_comparison("L484", "L484"),
        shape_color_similarity=1.0,
        imprint_confidence=0.404,
    )
    assert scoring["evidence_status"] == "uncertain"
    assert scoring["confidence_label"] == "low_ocr_confidence"
    assert scoring["imprint_reliable"] is False
    assert scoring["weights_used"]["imprint"] == 0.0
    assert scoring["score"] < 0.80
    assert "reliable OCR imprint" in scoring["missing_information"]


def test_low_confidence_does_not_override_conflict():
    scoring = score_candidate(
        visual_similarity=0.99,
        imprint=imprint_comparison("L484", "GLYBUR"),
        shape_color_similarity=1.0,
        imprint_confidence=OCR_RELIABLE_CONFIDENCE - 0.2,
    )
    assert scoring["rejected"] is True
    assert scoring["evidence_status"] == "rejected"
    assert scoring["score"] == 0.0

