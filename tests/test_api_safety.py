import io

from fastapi.testclient import TestClient

import app as app_module
from src.config import TIER_MATCH_LABEL


class _FakeAnalysis:
    imprint = "APO 250"
    imprint_confidence = 0.9
    color = "White"
    shape = "Round"

    def to_dict(self):
        return {
            "imprint": self.imprint,
            "imprint_confidence": self.imprint_confidence,
            "color": self.color,
            "shape": self.shape,
            "segmentation_success": True,
            "segmentation_reason_codes": [],
            "original_size": [100, 100],
        }


class _FakeMatcher:
    def diagnose(self, analysis, top_k):
        return {
            "matches": [],
            "rejected_candidates": [],
            "counts": {},
            "match_status": "candidate",
            "reason": "test",
            "tier": TIER_MATCH_LABEL,
            "tier_key": "match",
            "calibrated_score": 0.91,
            "reason_codes": [],
            "tier_reason_codes": [],
            "evidence": {"imprint": {"status": "compatible"}},
            "gates_passed": {"imprint_readable": True},
            "segmentation": {"ok": True},
            "calibration": {"trained": True, "status": "trained"},
            "uncertainty": {},
            "missing_information": [],
            "imprint_reliable": True,
            "query_imprint": "APO 250",
            "query_imprint_confidence": 0.9,
        }

    def stats(self):
        return {
            "model": "test",
            "embedding_dim": 512,
            "gallery_images": 1,
            "gallery_classes": 1,
            "imprint_coverage": 1.0,
            "base_weights": {},
            "scoring_policy": "test",
        }


def test_identify_response_keeps_safety_contract(monkeypatch):
    monkeypatch.setattr(app_module, "analyze_pill", lambda payload, run_ocr=True: _FakeAnalysis())
    app_module.app.state.matcher = _FakeMatcher()
    app_module.app.state.startup_error = None
    client = TestClient(app_module.app)
    response = client.post(
        "/api/v1/identify",
        files={"file": ("pill.jpg", io.BytesIO(b"not-a-real-jpeg"), "image/jpeg")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["disclaimer"]
    assert payload["tier"] == TIER_MATCH_LABEL
    assert "reason_codes" in payload
    assert "evidence" in payload
    assert response.headers["X-Pill-Disclaimer"] == payload["disclaimer"]


def test_json_error_keeps_disclaimer():
    client = TestClient(app_module.app, raise_server_exceptions=False)
    response = client.get("/api/v1/reference-image/999999999")
    assert response.status_code == 404
    assert response.json()["disclaimer"]
