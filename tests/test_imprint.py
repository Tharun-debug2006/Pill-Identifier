import pytest

from src.imprint_utils import canonical_imprint, normalize_imprint, normalize_ndc11
from src.matcher import imprint_comparison, imprint_similarity, score_candidate


def test_missing_imprint_not_match():
    result = imprint_comparison("L484", "")
    assert result["status"] == "missing"
    assert result["similarity"] is None


def test_imprint_contradiction_rejects():
    result = imprint_comparison("L484", "GG 575")
    assert result["status"] == "conflict"
    assert result["similarity"] is not None


def test_exact_imprint_match():
    result = imprint_comparison("GG 575", "GG 575")
    assert result["status"] == "exact"
    assert result["similarity"] == 1.0


def test_normalization_not_fabricate():
    assert normalize_imprint("") == ""
    assert imprint_similarity("", "GG 575") is None


def test_ndc_normalization():
    assert normalize_ndc11("00781-2823-13") == "00781282313"
    assert normalize_ndc11("") == ""


def test_l484_exact():
    result = imprint_comparison("L484", "L484")
    assert result["status"] == "exact"
    assert result["similarity"] == 1.0


def test_l484_versus_single_character_is_partial():
    result = imprint_comparison("L484", "L")
    assert result["status"] == "uncertain"
    assert result["similarity"] is not None
    assert result["similarity"] <= 0.60
    assert "partial" in result["reason"].lower() or "short" in result["reason"].lower()


@pytest.mark.parametrize("reference", ["GLYBUR", "H144", "4"])
def test_l484_contradictions_are_rejected(reference):
    result = imprint_comparison("L484", reference)
    assert result["status"] == "conflict"
    # A contradiction must not display a deceptively high imprint score.
    assert result["similarity"] == 0.0
    assert result["raw_similarity"] is not None


def test_missing_ocr_is_insufficient_evidence():
    result = imprint_comparison("", "L484")
    assert result["status"] == "missing"
    assert result["similarity"] is None
    scoring = score_candidate(
        visual_similarity=0.99,
        imprint=result,
        shape_color_similarity=1.0,
    )
    assert scoring["evidence_status"] == "uncertain"
    assert scoring["coverage"] < 1.0

