from src.pill_pipeline import _build_token_evidence


def test_length_one_token_is_not_reliable():
    tokens, confidence, reasons = _build_token_evidence(
        [{"raw_text": "2", "normalized": "2", "confidence": 0.99, "quality": 0.9}]
    )
    assert confidence == 0.99
    assert tokens[0]["reliable"] is False
    assert "token_too_short" in tokens[0]["reason_codes"]
    assert "single_token_only" in reasons


def test_low_confidence_token_is_not_reliable():
    tokens, _confidence, reasons = _build_token_evidence(
        [{"raw_text": "L484", "normalized": "L484", "confidence": 0.40, "quality": 0.9}]
    )
    assert tokens[0]["reliable"] is False
    assert "low_token_confidence" in tokens[0]["reason_codes"]
    assert "insufficient_reliable_tokens" in reasons


def test_numeric_ocr_spacing_is_repaired_without_inventing_characters():
    tokens, _confidence, reasons = _build_token_evidence(
        [
            {"raw_text": "APO", "normalized": "APO", "confidence": 0.88, "quality": 0.8},
            {
                "raw_text": "25 0",
                "normalized": "25 0",
                "confidence": 0.74,
                "quality": 0.7,
            },
        ]
    )
    assert [token["normalized"] for token in tokens] == ["APO", "250"]
    assert all(token["reliable"] for token in tokens)
    assert tokens[1]["reason_codes"] == ["ocr_spacing_repaired"]
    assert "weak_token_present" not in reasons
