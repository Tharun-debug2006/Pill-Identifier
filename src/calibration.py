"""Learned, calibrated evidence scoring and conservative tier gates.

The fixed visual/imprint/shape score remains useful as an explainability
feature, but it is **not** the final ranking score or a medical probability.
A trained logistic combiner orders evidence candidates, an isotonic stage
calibrates that combiner on a product-group validation split, and hard gates
decide whether a result may be described as a candidate match.

Only a validated, schema-compatible model can enable the match tier.  The
fallback model is explicitly untrained and may rank reference rows only.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.config import (
    IMPRINT_MIN_RELIABLE_TOKEN_CHARS,
    IMPRINT_PARTIAL_MAX_SIMILARITY,
    IMPRINT_RELIABLE_CONFIDENCE,
    MARGIN_MIN,
    MIN_TOKENS_FOR_IMPRINT_EVIDENCE,
    OCR_RELIABLE_CONFIDENCE,
    SEGMENTATION_MAX_AREA_RATIO,
    SEGMENTATION_MIN_AREA_RATIO,
    TIER_MATCH_LABEL,
    TIER_MATCH_THRESHOLD,
    TIER_NO_MATCH_LABEL,
    TIER_UNCERTAIN_LABEL,
    TIER_UNCERTAIN_THRESHOLD,
    VISUAL_MIN_FOR_EVIDENCE,
)
from src.imprint_utils import canonical_imprint, normalize_imprint

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "visual",
    "imprint_similarity",
    "shape_color",
    "ocr_reliable",
    "imprint_exact",
    "imprint_compatible",
    "imprint_missing",
    "imprint_conflict",
    "imprint_uncertain",
    "query_token_coverage",
    "reference_token_coverage",
    "imprint_reliable",
    "single_token",
    "coverage",
]
_SCHEMA_VERSION = "pill-calibration-v3"


def _sigmoid(value: float) -> float:
    """Numerically stable logistic function."""
    if value >= 0:
        return float(1.0 / (1.0 + np.exp(-min(value, 60.0))))
    exp_value = np.exp(max(value, -60.0))
    return float(exp_value / (1.0 + exp_value))


@dataclass
class CalibrationModel:
    """Versioned logistic + isotonic calibration artifact."""

    coefficients: np.ndarray
    intercept: float
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    calibration_x: list[float] = field(default_factory=list)
    calibration_y: list[float] = field(default_factory=list)
    trained: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = _SCHEMA_VERSION

    def _raw_score(self, features: np.ndarray) -> float:
        values = np.asarray(features, dtype=np.float64).reshape(-1)
        if values.shape != (len(self.coefficients),):
            raise ValueError(
                f"Expected {len(self.coefficients)} calibration features, got {values.size}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Calibration features must be finite")
        return float(self.intercept + np.dot(self.coefficients, values))

    def predict_proba(self, features: np.ndarray) -> float:
        """Return the calibrated evidence score in ``[0, 1]``."""
        raw_score = self._raw_score(features)
        if self.trained and self.calibration_x and self.calibration_y:
            calibrated = float(
                np.interp(
                    raw_score,
                    np.asarray(self.calibration_x, dtype=np.float64),
                    np.asarray(self.calibration_y, dtype=np.float64),
                )
            )
            return float(np.clip(calibrated, 0.0, 1.0))
        return _sigmoid(raw_score)

    def save(self, path: Path | str) -> None:
        """Save a non-executable JSON artifact with strict schema metadata."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "trained": bool(self.trained),
            "coefficients": [float(value) for value in self.coefficients],
            "intercept": float(self.intercept),
            "feature_names": list(self.feature_names),
            "calibration_x": [float(value) for value in self.calibration_x],
            "calibration_y": [float(value) for value in self.calibration_y],
            "metadata": self.metadata,
        }
        temp = destination.with_suffix(destination.suffix + ".tmp")
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(destination)
        logger.info("Saved calibration model to %s", destination)

    @classmethod
    def load(cls, path: Path | str) -> "CalibrationModel | None":
        """Load and validate a local JSON calibration artifact."""
        source = Path(path)
        if not source.is_file():
            return None
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
            if payload.get("schema_version") != _SCHEMA_VERSION:
                raise ValueError("unsupported calibration schema")
            names = [str(value) for value in payload.get("feature_names", [])]
            if names != FEATURE_NAMES:
                raise ValueError("calibration feature schema does not match runtime")
            coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
            intercept = float(payload["intercept"])
            calibration_x = [float(value) for value in payload.get("calibration_x", [])]
            calibration_y = [float(value) for value in payload.get("calibration_y", [])]
            trained = bool(payload.get("trained", False))
            if coefficients.shape != (len(FEATURE_NAMES),):
                raise ValueError("calibration coefficient count does not match schema")
            if not np.all(np.isfinite(coefficients)) or not np.isfinite(intercept):
                raise ValueError("calibration model contains non-finite values")
            if len(calibration_x) != len(calibration_y):
                raise ValueError("isotonic calibration knots are inconsistent")
            if trained and not calibration_x:
                raise ValueError("trained model is missing its calibration stage")
            return cls(
                coefficients=coefficients,
                intercept=intercept,
                feature_names=names,
                calibration_x=calibration_x,
                calibration_y=calibration_y,
                trained=trained,
                metadata=dict(payload.get("metadata") or {}),
                schema_version=_SCHEMA_VERSION,
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring invalid calibration model %s: %s", source, exc)
            return None

    @classmethod
    def default(cls) -> "CalibrationModel":
        """Return an explicitly untrained ranking-only fallback."""
        return cls(
            coefficients=np.array(
                [
                    2.5,
                    1.5,
                    0.8,
                    1.0,
                    1.2,
                    1.2,
                    -2.0,
                    -5.0,
                    -1.0,
                    1.2,
                    0.2,
                    2.0,
                    -1.5,
                    1.0,
                ],
                dtype=np.float64,
            ),
            intercept=-2.0,
            feature_names=list(FEATURE_NAMES),
            trained=False,
            metadata={
                "status": "untrained_fallback",
                "policy": "ranking_only_no_match_tier",
            },
        )


@dataclass
class TierResult:
    """Three-tier decision output."""

    tier: str
    tier_key: str
    calibrated_score: float
    reason_codes: list[str]
    evidence: dict[str, Any]
    gates_passed: dict[str, bool]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _count_tokens(text: str) -> int:
    normalized = normalize_imprint(text)
    return len([token for token in normalized.split() if token])


def _has_single_token(query: str, reference: str) -> bool:
    threshold = max(1, MIN_TOKENS_FOR_IMPRINT_EVIDENCE)
    return (
        _count_tokens(query) < threshold
        or _count_tokens(reference) < threshold
    )


def _canonical_token_set(text: str) -> set[str]:
    """Return the same confusion-normalized token form used for matching."""
    return {
        token
        for token in canonical_imprint(normalize_imprint(text)).split()
        if token
    }


def _token_coverage(query: str, reference: str) -> tuple[float, float]:
    """Return query-token and reference-token containment ratios."""
    query_tokens = _canonical_token_set(query)
    reference_tokens = _canonical_token_set(reference)
    if not query_tokens or not reference_tokens:
        return 0.0, 0.0
    shared = query_tokens & reference_tokens
    return (
        float(len(shared) / len(query_tokens)),
        float(len(shared) / len(reference_tokens)),
    )


def _token_summary(imprint: dict[str, Any]) -> dict[str, Any]:
    tokens = list(imprint.get("tokens") or [])
    query_count = int(imprint.get("query_token_count") or len(tokens))
    reference_count = int(imprint.get("reference_token_count") or 0)
    if "reliable_token_count" in imprint:
        reliable_count = int(imprint.get("reliable_token_count") or 0)
    else:
        reliable_count = sum(1 for token in tokens if bool(token.get("reliable")))
    weak_tokens = [
        str(token.get("normalized") or "")
        for token in tokens
        if "token_too_short" in (token.get("reason_codes") or [])
    ]
    return {
        "tokens": tokens,
        "query_token_count": query_count,
        "reference_token_count": reference_count,
        "reliable_token_count": reliable_count,
        "weak_tokens": weak_tokens,
    }


def extract_features(
    *,
    visual_similarity: float,
    imprint: dict[str, Any],
    shape_color_similarity: float | None,
    ocr_confidence: float | None,
    query_imprint: str = "",
    reference_imprint: str = "",
    coverage: float = 0.0,
) -> np.ndarray:
    """Extract the versioned feature vector used by the learned combiner.

    ``imprint_reliable`` is deliberately learned from structured OCR evidence
    rather than being a hand-set ranking priority.  Token-containment ratios
    let the model distinguish a compatible reading from a partial reading
    that happens to share one numeric token.
    """
    status = str(imprint.get("status", "missing"))
    similarity = float(imprint.get("similarity") or 0.0)
    if status == "uncertain":
        similarity = min(similarity, IMPRINT_PARTIAL_MAX_SIMILARITY)

    status_map = {
        "exact": 0,
        "compatible": 1,
        "missing": 2,
        "conflict": 3,
        "uncertain": 4,
    }
    status_idx = status_map.get(status, 4)
    status_onehot = np.zeros(5, dtype=np.float64)
    status_onehot[status_idx] = 1.0
    single_token = 1.0 if _has_single_token(query_imprint, reference_imprint) else 0.0

    summary = _token_summary(imprint)
    query_count = int(summary["query_token_count"])
    reference_count = int(summary["reference_token_count"])
    weak_tokens = list(summary["weak_tokens"])

    # Gallery training samples contain strings rather than live OCR token
    # objects.  Infer the same conservative reliability properties there.
    query_tokens = normalize_imprint(query_imprint).split()
    inferred_reliable_count = sum(
        1
        for token in query_tokens
        if sum(character.isalnum() for character in token)
        >= IMPRINT_MIN_RELIABLE_TOKEN_CHARS
    )
    inferred_weak_tokens = [
        token
        for token in query_tokens
        if sum(character.isalnum() for character in token)
        < IMPRINT_MIN_RELIABLE_TOKEN_CHARS
    ]
    if not summary["tokens"]:
        weak_tokens = list(dict.fromkeys(weak_tokens + inferred_weak_tokens))
        if "reliable_token_count" not in imprint:
            summary["reliable_token_count"] = inferred_reliable_count

    confidence_floor = max(OCR_RELIABLE_CONFIDENCE, IMPRINT_RELIABLE_CONFIDENCE)
    ocr_reliable = bool(
        ocr_confidence is None or float(ocr_confidence) >= confidence_floor
    )
    minimum_tokens = max(1, MIN_TOKENS_FOR_IMPRINT_EVIDENCE)
    imprint_reliable = bool(
        status in {"exact", "compatible"}
        and ocr_reliable
        and query_count >= minimum_tokens
        and reference_count >= minimum_tokens
        and int(summary["reliable_token_count"]) >= minimum_tokens
        and not weak_tokens
    )
    query_token_coverage, reference_token_coverage = _token_coverage(
        query_imprint,
        reference_imprint,
    )

    return np.array(
        [
            float(visual_similarity),
            similarity,
            float(shape_color_similarity) if shape_color_similarity is not None else 0.0,
            1.0 if ocr_reliable else 0.0,
            *status_onehot,
            query_token_coverage,
            reference_token_coverage,
            1.0 if imprint_reliable else 0.0,
            single_token,
            float(coverage),
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Tier assignment with hard gates
# ---------------------------------------------------------------------------
def evaluate_gates(
    *,
    segmentation_ok: bool,
    segmentation_area_ratio: float | None,
    imprint: dict[str, Any],
    visual_similarity: float,
    shape_color_similarity: float | None,
    ocr_confidence: float | None,
    margin: float,
    calibrated_score: float,
    calibration_trained: bool = False,
    evidence_status: str = "candidate",
    segmentation_reason_codes: Sequence[str] | None = None,
) -> tuple[dict[str, bool], list[str]]:
    """Evaluate the non-bypassable gates for a candidate match."""
    gates: dict[str, bool] = {}
    reasons: list[str] = []

    gates["calibration_trained"] = bool(calibration_trained)
    if not calibration_trained:
        reasons.append("calibration_model_missing")

    gates["segmentation_ok"] = bool(segmentation_ok)
    if not segmentation_ok:
        for reason in segmentation_reason_codes or ["segmentation_failed"]:
            if reason not in reasons:
                reasons.append(reason)
        if "segmentation_failed" not in reasons:
            reasons.append("segmentation_failed")
    elif segmentation_area_ratio is not None:
        if segmentation_area_ratio < SEGMENTATION_MIN_AREA_RATIO:
            gates["segmentation_ok"] = False
            reasons.append("pill_too_small")
        elif segmentation_area_ratio > SEGMENTATION_MAX_AREA_RATIO:
            gates["segmentation_ok"] = False
            reasons.append("pill_too_large")

    summary = _token_summary(imprint)
    confidence_floor = max(OCR_RELIABLE_CONFIDENCE, IMPRINT_RELIABLE_CONFIDENCE)
    confidence_ok = (
        ocr_confidence is not None and float(ocr_confidence) >= confidence_floor
    )
    status_ok = str(imprint.get("status", "missing")) in {"exact", "compatible"}
    gates["imprint_readable"] = bool(status_ok and confidence_ok)
    if not status_ok:
        reasons.append("imprint_not_reliable")
    if not confidence_ok:
        reasons.append("ocr_confidence_too_low")

    minimum_tokens = max(1, MIN_TOKENS_FOR_IMPRINT_EVIDENCE)
    query_tokens = int(summary["query_token_count"])
    reference_tokens = int(summary["reference_token_count"])
    gates["imprint_token_count"] = bool(
        query_tokens >= minimum_tokens and reference_tokens >= minimum_tokens
    )
    if not gates["imprint_token_count"]:
        reasons.append("single_token_only")

    weak_tokens = summary["weak_tokens"]
    gates["no_weak_token"] = bool(not weak_tokens)
    if weak_tokens:
        reasons.append("weak_token_present")

    gates["visual_ok"] = bool(visual_similarity >= VISUAL_MIN_FOR_EVIDENCE)
    if not gates["visual_ok"]:
        reasons.append("low_visual")

    gates["shape_color_ok"] = bool(
        shape_color_similarity is not None and float(shape_color_similarity) >= 0.70
    )
    if not gates["shape_color_ok"]:
        reasons.append("low_shape_color_agreement")

    gates["margin_ok"] = bool(float(margin) >= MARGIN_MIN)
    if not gates["margin_ok"]:
        reasons.append("low_margin")

    gates["calibrated_ok"] = bool(float(calibrated_score) >= TIER_MATCH_THRESHOLD)
    if not gates["calibrated_ok"]:
        reasons.append("low_calibrated_score")

    gates["evidence_ok"] = bool(evidence_status == "candidate")
    if not gates["evidence_ok"]:
        reasons.append("insufficient_evidence")

    # Preserve order while removing duplicate reason codes.
    reasons = list(dict.fromkeys(reasons))
    return gates, reasons


def assign_tier(
    *,
    all_gates_pass: bool,
    calibrated_score: float,
    imprint_status: str,
    single_token: bool,
    gate_reasons: Sequence[str] | None = None,
    confirmation_blocked: bool = False,
) -> tuple[str, str, list[str]]:
    """Assign the authoritative three-tier result."""
    reasons = list(gate_reasons or [])
    if all_gates_pass:
        return "match", TIER_MATCH_LABEL, []

    if confirmation_blocked:
        if imprint_status == "missing":
            reasons.append("imprint_missing")
        if imprint_status == "uncertain":
            reasons.append("imprint_partial")
        if single_token:
            reasons.append("single_token_only")
        return "no_match", TIER_NO_MATCH_LABEL, list(dict.fromkeys(reasons))

    if float(calibrated_score) >= TIER_UNCERTAIN_THRESHOLD:
        if imprint_status == "missing":
            reasons.append("imprint_missing")
        if imprint_status == "uncertain":
            reasons.append("imprint_partial")
        if single_token:
            reasons.append("single_token_only")
        return "uncertain", TIER_UNCERTAIN_LABEL, list(dict.fromkeys(reasons))

    if imprint_status == "conflict":
        reasons.append("imprint_conflict")
    if single_token:
        reasons.append("single_token_only")
    return "no_match", TIER_NO_MATCH_LABEL, list(dict.fromkeys(reasons))


def compute_tier_result(
    *,
    visual_similarity: float,
    imprint: dict[str, Any],
    shape_color_similarity: float | None,
    ocr_confidence: float | None,
    query_imprint: str,
    reference_imprint: str,
    coverage: float,
    segmentation_ok: bool = True,
    segmentation_area_ratio: float | None = None,
    segmentation_reason_codes: Sequence[str] | None = None,
    margin: float = 1.0,
    calibration_model: CalibrationModel | None = None,
    evidence_status: str = "candidate",
) -> TierResult:
    """Compute the learned score, hard-gate evidence, and tier."""
    model = calibration_model or CalibrationModel.default()
    features = extract_features(
        visual_similarity=visual_similarity,
        imprint=imprint,
        shape_color_similarity=shape_color_similarity,
        ocr_confidence=ocr_confidence,
        query_imprint=query_imprint,
        reference_imprint=reference_imprint,
        coverage=coverage,
    )
    calibrated_score = float(model.predict_proba(features))
    gates, gate_reasons = evaluate_gates(
        segmentation_ok=segmentation_ok,
        segmentation_area_ratio=segmentation_area_ratio,
        imprint=imprint,
        visual_similarity=visual_similarity,
        shape_color_similarity=shape_color_similarity,
        ocr_confidence=ocr_confidence,
        margin=margin,
        calibrated_score=calibrated_score,
        calibration_trained=model.trained,
        evidence_status=evidence_status,
        segmentation_reason_codes=segmentation_reason_codes,
    )
    single_token = _has_single_token(query_imprint, reference_imprint)
    confirmation_blocked = bool(
        not gates["segmentation_ok"]
        or not gates["imprint_readable"]
        or not gates["imprint_token_count"]
        or not gates["no_weak_token"]
        or not gates["evidence_ok"]
    )
    tier_key, tier_label, tier_reasons = assign_tier(
        all_gates_pass=all(gates.values()),
        calibrated_score=calibrated_score,
        imprint_status=str(imprint.get("status", "missing")),
        single_token=single_token,
        gate_reasons=gate_reasons,
        confirmation_blocked=confirmation_blocked,
    )
    reason_codes = list(dict.fromkeys(gate_reasons + tier_reasons))
    token_summary = _token_summary(imprint)
    query_token_coverage, reference_token_coverage = _token_coverage(
        query_imprint,
        reference_imprint,
    )
    evidence = {
        "visual": {
            "similarity": round(float(visual_similarity), 4),
            "min_threshold": VISUAL_MIN_FOR_EVIDENCE,
            "passes": bool(gates["visual_ok"]),
        },
        "imprint": {
            "status": imprint.get("status", "missing"),
            "similarity": imprint.get("similarity"),
            "raw_similarity": imprint.get("raw_similarity"),
            "shared_tokens": imprint.get("shared_tokens", []),
            "ocr_confidence": ocr_confidence,
            "reliable": bool(gates["imprint_readable"]),
            "learned_reliable": bool(features[FEATURE_NAMES.index("imprint_reliable")]),
            "query_token_coverage": round(query_token_coverage, 4),
            "reference_token_coverage": round(reference_token_coverage, 4),
            **token_summary,
        },
        "shape_color": {
            "similarity": shape_color_similarity,
            "passes": bool(gates["shape_color_ok"]),
        },
        "segmentation": {
            "passes": bool(gates["segmentation_ok"]),
            "area_ratio": segmentation_area_ratio,
            "reason_codes": list(segmentation_reason_codes or []),
        },
        "calibration": {
            "trained": bool(model.trained),
            "score": round(calibrated_score, 4),
            "match_threshold": TIER_MATCH_THRESHOLD,
            "uncertain_threshold": TIER_UNCERTAIN_THRESHOLD,
        },
        "coverage": round(float(coverage), 4),
        "note": (
            "The calibrated score summarizes image/evidence agreement only; "
            "it is not a medical probability and cannot verify composition."
        ),
    }
    return TierResult(
        tier=tier_label,
        tier_key=tier_key,
        calibrated_score=round(calibrated_score, 4),
        reason_codes=reason_codes,
        evidence=evidence,
        gates_passed={key: bool(value) for key, value in gates.items()},
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_calibration(
    features: Sequence[np.ndarray],
    labels: Sequence[int],
    *,
    validation_features: Sequence[np.ndarray] | None = None,
    validation_labels: Sequence[int] | None = None,
    path: Path | str | None = None,
    metadata: dict[str, Any] | None = None,
) -> CalibrationModel:
    """Train a grouped logistic combiner and isotonic validation calibrator.

    ``validation_features``/``validation_labels`` are required for a model to
    be marked trained.  Callers are responsible for supplying a product-group
    disjoint validation split.
    """
    if not features or len(features) != len(labels):
        raise ValueError("Calibration training requires non-empty aligned features/labels")
    x_train = np.stack([np.asarray(value, dtype=np.float64) for value in features])
    y_train = np.asarray(labels, dtype=np.int64)
    if x_train.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Calibration training feature schema does not match runtime")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Calibration training requires both positive and negative labels")

    try:
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import brier_score_loss, roc_auc_score
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError(
            "scikit-learn is required to train a validated calibration model"
        ) from exc

    estimator = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        C=1.0,
        class_weight="balanced",
        random_state=1729,
    )
    estimator.fit(x_train, y_train)
    coefficients = estimator.coef_[0].astype(np.float64)
    intercept = float(estimator.intercept_[0])

    calibration_x: list[float] = []
    calibration_y: list[float] = []
    trained = False
    validation_metrics: dict[str, Any] = {}
    if validation_features is not None and validation_labels is not None:
        x_validation = np.stack(
            [np.asarray(value, dtype=np.float64) for value in validation_features]
        )
        y_validation = np.asarray(validation_labels, dtype=np.int64)
        if x_validation.shape[1] != len(FEATURE_NAMES):
            raise ValueError("Validation feature schema does not match runtime")
        if len(y_validation) == 0 or len(np.unique(y_validation)) < 2:
            raise ValueError("Validation split must contain both classes")

        raw_scores = estimator.decision_function(x_validation)
        calibrator = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            increasing=True,
            out_of_bounds="clip",
        )
        calibrator.fit(raw_scores, y_validation)
        calibration_x = [float(value) for value in calibrator.X_thresholds_]
        calibration_y = [float(value) for value in calibrator.y_thresholds_]
        calibrated = calibrator.predict(raw_scores)
        validation_metrics = {
            "queries": int(len(y_validation)),
            "base_accuracy": round(float(estimator.score(x_validation, y_validation)), 6),
            "roc_auc": round(float(roc_auc_score(y_validation, raw_scores)), 6),
            "brier_score": round(float(brier_score_loss(y_validation, calibrated)), 6),
            "positive_rate": round(float(np.mean(y_validation)), 6),
        }
        trained = True

    model = CalibrationModel(
        coefficients=coefficients,
        intercept=intercept,
        feature_names=list(FEATURE_NAMES),
        calibration_x=calibration_x,
        calibration_y=calibration_y,
        trained=trained,
        metadata={
            "schema_version": _SCHEMA_VERSION,
            "training_examples": int(len(y_train)),
            "training_positive_rate": round(float(np.mean(y_train)), 6),
            "validation": validation_metrics,
            **(metadata or {}),
        },
    )
    if path:
        model.save(path)
    return model
