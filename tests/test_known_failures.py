"""End-to-end regressions for the four locally recovered consumer images.

These tests intentionally use the real gallery and OCR pipeline.  They lock
both sides of the safety contract: the compatible APO/CIP reading may be
reported as a candidate, while ambiguous, visual-only, and low-confidence
readings must abstain.
"""

from pathlib import Path

import pytest

from src.config import TIER_MATCH_LABEL, TIER_NO_MATCH_LABEL
from src.matcher import PillMatcher
from src.pill_pipeline import analyze_pill, warm_up

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "known_failures"


@pytest.fixture(scope="module")
def matcher() -> PillMatcher:
    warm_up(run_ocr=True)
    return PillMatcher()


def _diagnose(matcher: PillMatcher, filename: str) -> dict:
    analysis = analyze_pill(FIXTURES / filename, run_ocr=True)
    return matcher.diagnose(analysis, top_k=10)


def test_compatible_apo_cip_reading_keeps_correct_candidate(
    matcher: PillMatcher,
) -> None:
    result = _diagnose(matcher, "apo_cip_250_correct.jpg")
    assert result["tier"] == TIER_MATCH_LABEL
    assert result["match_status"] == "candidate"
    assert result["reason_codes"] == []
    assert result["matches"]
    best = result["matches"][0]
    assert best["ndc11"] == "60505130801"
    assert best["imprint"] == "APO CIP 250"
    assert best["imprint_status"] == "compatible"
    assert all(result["gates_passed"].values())


@pytest.mark.parametrize(
    ("filename", "expected_reason"),
    [
        ("blue_white_capsule_stock.jpg", "imprint_not_reliable"),
        ("l484_stock.jpg", "ocr_confidence_too_low"),
        ("red_g2_stock.jpg", "single_token_only"),
    ],
)
def test_known_ambiguous_failures_never_produce_a_match(
    matcher: PillMatcher,
    filename: str,
    expected_reason: str,
) -> None:
    result = _diagnose(matcher, filename)
    assert result["tier"] == TIER_NO_MATCH_LABEL
    assert result["match_status"] == "no_match"
    assert expected_reason in result["reason_codes"]
    assert result["matches"]
    assert result["matches"][0]["tier"] == TIER_NO_MATCH_LABEL
    assert not all(result["gates_passed"].values())
