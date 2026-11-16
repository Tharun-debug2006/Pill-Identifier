"""Evidence-aware gallery search with imprint-contradiction rejection.

Scoring
-------
The base weights are fixed::

    visual 0.60 + imprint 0.25 + shape/colour 0.15

A missing signal contributes **zero** evidence and is *not* renormalized away.
This is intentional: a visual-only match can no longer be reported as a 75%+
identification when the imprint is missing or contradicts the query.

Imprint handling
----------------
Both imprints are normalized, then compared in an OCR-confusion-canonical form
(O/0, I/1, S/5).  A candidate is rejected from ranking when both imprints are
present and clearly contradict each other.  A missing imprint is reported as
``missing``, never as an exact match.

Outputs
-------
The composite ``score`` is a *ranking score*, not a probability.  Every result
also carries separate visual/imprint/shape-colour values, coverage, missing
information and a qualitative evidence label.  The API never converts the
ranking score into a medical confidence percentage.

Calibrated scoring (new)
------------------------
A logistic regression calibration model combines visual, imprint, shape/color,
OCR confidence, and missing-signal flags into a calibrated probability.
Three tiers are produced:
  - "match": Candidate match with supporting evidence (all gates pass)
  - "uncertain": Uncertain evidence (not confirmed)
  - "no_match": No reliable match

Hard gates before "match" tier:
  1. Segmentation OK (area ratio within bounds)
  2. Imprint readable with high OCR confidence OR (high visual + color/shape agree)
  3. Top-1 beats top-2 by clear margin
  4. Calibrated probability above threshold

The tier is *additional* evidence, never a replacement for the fixed-weight
score above: it can only demote a row, never promote one.  The margin gate
compares the leader with the best *other* pill, so several reference views of
the same pill are not mistaken for a competing candidate.
"""

from __future__ import annotations

import argparse
import difflib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

import src.db as db
from src.calibration import (
    CalibrationModel,
    compute_tier_result,
    extract_features,
)
from src.config import (
    DB_PATH,
    DEFAULT_TOP_K,
    DISCLAIMER,
    EMBEDDINGS_PATH,
    EMBEDDING_DIM,
    IMPRINT_COMPATIBLE_THRESHOLD,
    IMPRINT_CONFLICT_THRESHOLD,
    IMPRINT_MIN_INFORMATIVE_CHARS,
    IMPRINT_MIN_LENGTH_RATIO,
    IMPRINT_MIN_RELIABLE_TOKEN_CHARS,
    IMPRINT_NO_TOKEN_CONFLICT_BELOW,
    IMPRINT_PARTIAL_MAX_SIMILARITY,
    MAX_REJECTED_CANDIDATES,
    MAX_TOP_K,
    METRIC_MODEL_PATH,
    MIN_COVERAGE_FOR_CANDIDATE,
    OCR_RELIABLE_CONFIDENCE,
    TOTAL_BASE_WEIGHT,
    VISUAL_MIN_FOR_EVIDENCE,
    WEIGHT_OCR,
    WEIGHT_SHAPE_COLOR,
    WEIGHT_VISUAL,
    # New calibration/tier config
    CALIBRATION_MODEL_PATH,
    TIER_MATCH_THRESHOLD,
    TIER_UNCERTAIN_THRESHOLD,
    TIER_MATCH_LABEL,
    TIER_UNCERTAIN_LABEL,
    TIER_NO_MATCH_LABEL,
    MARGIN_MIN,
)
from src.imprint_utils import (
    canonical_imprint,
    imprint_key,
    normalize_imprint,
    shared_imprint_tokens,
)
from src.metric_learning import MetricProjection
from src.pill_pipeline import (
    color_similarity,
    normalize_imprint as _normalize_imprint_compat,
    shape_similarity,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.pill_pipeline import PillAnalysis

try:
    from rapidfuzz import fuzz as _rapidfuzz

    _HAS_RAPIDFUZZ = True
except ImportError:  # graceful fallback
    _rapidfuzz = None
    _HAS_RAPIDFUZZ = False

logger = logging.getLogger(__name__)

# How many ranked rows receive calibrated tier evidence.  The margin gate is
# computed over the whole gallery, so only the rows that can actually be shown
# to the user need the (more expensive) calibrated evaluation.
_TIER_EVIDENCE_LIMIT = 25

# Keep the historical import path working for callers that do
# ``from matcher import normalize_imprint``.
normalize_imprint = _normalize_imprint_compat


class MatcherError(RuntimeError):
    """Raised when the gallery is missing or inconsistent."""


# ---------------------------------------------------------------------------
# Pure text comparison
# ---------------------------------------------------------------------------
def _text_similarity(query: str, reference: str) -> float:
    """Fuzzy string similarity in [0, 1] using RapidFuzz or difflib.

    Deliberately excludes RapidFuzz ``WRatio``/``partial_ratio`` here.  Those
    metrics reward a single matching character (``"L484"`` vs ``"L"`` scores
    0.90), which is unsafe for short pill imprints.  Normalized Levenshtein and
    token-sort ratios keep substitutions and missing characters proportional to
    the imprint length.
    """
    if not query or not reference:
        return 0.0
    if query == reference:
        return 1.0

    if _HAS_RAPIDFUZZ:
        scores = [
            _rapidfuzz.ratio(query, reference),
            _rapidfuzz.token_sort_ratio(query, reference),
        ]
        return float(max(scores)) / 100.0

    return float(difflib.SequenceMatcher(None, query, reference).ratio())


def _numeric_tokens(text: str) -> set[str]:
    """Raw normalized tokens containing digits (used for contradiction checks)."""
    return {
        token
        for token in normalize_imprint(text).split()
        if any(character.isdigit() for character in token)
    }


def _weak_imprint_tokens(text: str) -> list[str]:
    """Return length-one tokens, which cannot independently confirm an imprint."""
    return [
        token
        for token in normalize_imprint(text).split()
        if len(token) < IMPRINT_MIN_RELIABLE_TOKEN_CHARS
    ]


def _compact_normalized(text: str) -> str:
    return normalize_imprint(text).replace(" ", "")


def imprint_similarity(query_imprint: str, reference_imprint: str) -> float | None:
    """Compare normalized imprint strings; ``None`` means 'signal unavailable'."""
    comparison = imprint_comparison(query_imprint, reference_imprint)
    return comparison["similarity"]


def imprint_comparison(query_imprint: str, reference_imprint: str) -> dict[str, Any]:
    """Return a structured, conservative imprint comparison.

    ``status`` is one of ``missing``, ``exact``, ``compatible``, ``uncertain``
    or ``conflict``.  Only ``conflict`` is a hard rejection.  ``missing`` and
    ``uncertain`` reduce evidence coverage and can never confirm a candidate.

    Conflict rows report ``similarity = 0.0`` so a rejected candidate cannot
    display a deceptively high imprint score; the unpenalized fuzzy value is
    preserved separately as ``raw_similarity`` for transparency.
    """
    query_normalized = normalize_imprint(query_imprint)
    reference_normalized = normalize_imprint(reference_imprint)
    query_canonical = canonical_imprint(query_imprint)
    reference_canonical = canonical_imprint(reference_imprint)

    def result(
        status: str,
        similarity: float | None,
        reason: str,
        *,
        raw_similarity: float | None = None,
    ) -> dict[str, Any]:
        if raw_similarity is None:
            raw_similarity = similarity
        return {
            "status": status,
            "similarity": (
                None if similarity is None else round(float(similarity), 6)
            ),
            "raw_similarity": (
                None if raw_similarity is None else round(float(raw_similarity), 6)
            ),
            "query": query_normalized,
            "reference": reference_normalized,
            "query_canonical": query_canonical,
            "reference_canonical": reference_canonical,
            "shared_tokens": [],
            "reason": reason,
            "reason_codes": [],
            "query_token_count": len(query_normalized.split()) if query_normalized else 0,
            "reference_token_count": (
                len(reference_normalized.split()) if reference_normalized else 0
            ),
            "weak_tokens": [],
        }

    if not query_normalized or not reference_normalized:
        payload = result(
            "missing",
            None,
            (
                "No query imprint was read."
                if not query_normalized
                else "Reference record has no imprint."
            ),
        )
        return payload

    query_key = imprint_key(query_imprint)
    reference_key = imprint_key(reference_imprint)
    shared = sorted(shared_imprint_tokens(query_imprint, reference_imprint))
    query_numbers = _numeric_tokens(query_imprint)
    reference_numbers = _numeric_tokens(reference_imprint)
    numeric_conflict = bool(
        query_numbers
        and reference_numbers
        and not (query_numbers & reference_numbers)
    )

    weak_query_tokens = _weak_imprint_tokens(query_imprint)
    weak_reference_tokens = _weak_imprint_tokens(reference_imprint)
    weak_tokens = sorted(set(weak_query_tokens + weak_reference_tokens))
    normalized_key = _compact_normalized(query_imprint)
    reference_normalized_key = _compact_normalized(reference_imprint)

    if normalized_key and normalized_key == reference_normalized_key:
        if (
            weak_tokens
            or min(len(normalized_key), len(reference_normalized_key))
            < IMPRINT_MIN_INFORMATIVE_CHARS
        ):
            payload = result(
                "uncertain",
                min(1.0, IMPRINT_PARTIAL_MAX_SIMILARITY),
                (
                    "Imprints are identical but contain a length-one token or "
                    "are too short to be reliable evidence."
                ),
                raw_similarity=1.0,
            )
            payload["shared_tokens"] = shared
            payload["weak_tokens"] = weak_tokens
            payload["reason_codes"] = ["weak_token_present"]
            return payload
        payload = result(
            "exact",
            1.0,
            "Imprints match exactly after display normalization.",
        )
        payload["shared_tokens"] = shared
        payload["reason_codes"] = ["exact_imprint_match"]
        return payload

    if query_key and query_key == reference_key:
        # OCR-confusion equality is supporting evidence, not an exact read.
        payload = result(
            "compatible",
            0.95,
            "Imprints match only after OCR-confusion normalization.",
            raw_similarity=1.0,
        )
        payload["shared_tokens"] = shared
        payload["weak_tokens"] = weak_tokens
        payload["reason_codes"] = ["ocr_confusion_match"]
        return payload

    canonical_similarity = _text_similarity(query_canonical, reference_canonical)
    if (
        query_canonical == query_normalized
        and reference_canonical == reference_normalized
    ):
        # Both comparison forms are identical; avoid a duplicate fuzzy call.
        similarity = canonical_similarity
    else:
        similarity = max(
            canonical_similarity,
            _text_similarity(query_normalized, reference_normalized),
        )

    if numeric_conflict:
        payload = result(
            "conflict",
            0.0,
            (
                "Numeric imprint tokens differ "
                f"({sorted(query_numbers)} vs {sorted(reference_numbers)})."
            ),
            raw_similarity=similarity,
        )
        payload["shared_tokens"] = shared
        return payload

    query_tokens = {
        token for token in query_canonical.split() if token
    }
    reference_tokens = {
        token for token in reference_canonical.split() if token
    }
    min_length = min(len(query_key), len(reference_key))
    max_length = max(len(query_key), len(reference_key))
    length_ratio = (min_length / max_length) if max_length else 0.0

    # A one/two-character imprint cannot confirm a longer query.  This is the
    # partial-character case: "L484" vs "L" must be uncertain, never 90%.
    if min_length < IMPRINT_MIN_INFORMATIVE_CHARS:
        payload = result(
            "uncertain",
            min(similarity, IMPRINT_PARTIAL_MAX_SIMILARITY),
            (
                "One imprint is too short to be reliable evidence; treat this "
                "as a partial match only."
            ),
            raw_similarity=similarity,
        )
        payload["shared_tokens"] = shared
        return payload

    # Full-token containment (for example "L484" vs "L484 10 MG") is a
    # compatible, non-exact match.  It is not a character-substring shortcut.
    token_subset = bool(
        (query_tokens and reference_tokens)
        and (query_tokens <= reference_tokens or reference_tokens <= query_tokens)
        and shared
    )
    if token_subset:
        payload = result(
            "compatible",
            min(0.90, max(similarity, 0.85)),
            "All informative tokens of one imprint are present in the other.",
            raw_similarity=similarity,
        )
        payload["shared_tokens"] = shared
        return payload

    # Character substring containment without a full token match is partial.
    if query_key in reference_key or reference_key in query_key:
        payload = result(
            "uncertain",
            min(similarity, IMPRINT_PARTIAL_MAX_SIMILARITY),
            (
                "One imprint is a partial character substring of the other; "
                "this cannot confirm an exact pill."
            ),
            raw_similarity=similarity,
        )
        payload["shared_tokens"] = shared
        return payload

    if length_ratio < IMPRINT_MIN_LENGTH_RATIO:
        payload = result(
            "uncertain",
            min(similarity, IMPRINT_PARTIAL_MAX_SIMILARITY),
            (
                "Imprint lengths differ substantially; treat this as partial "
                "evidence only."
            ),
            raw_similarity=similarity,
        )
        payload["shared_tokens"] = shared
        return payload

    if similarity >= IMPRINT_COMPATIBLE_THRESHOLD:
        payload = result(
            "compatible",
            similarity,
            "Imprints are highly similar (not byte-identical).",
        )
        payload["shared_tokens"] = shared
        return payload

    # A shared token does not rescue two clearly different imprints.  This
    # rule runs after the containment/partial checks, so a genuine subset
    # ("L484" vs "L484 10 MG") is never caught by it.
    if shared and similarity < IMPRINT_CONFLICT_THRESHOLD:
        payload = result(
            "conflict",
            0.0,
            "Imprints share a token but are otherwise too different.",
            raw_similarity=similarity,
        )
        payload["shared_tokens"] = shared
        return payload

    # No shared informative token and not similar enough: this is a
    # contradiction, not a fuzzy partial match.
    if not shared and similarity < IMPRINT_NO_TOKEN_CONFLICT_BELOW:
        payload = result(
            "conflict",
            0.0,
            "Imprints share no informative token and are not similar.",
            raw_similarity=similarity,
        )
        payload["shared_tokens"] = shared
        return payload

    payload = result(
        "uncertain",
        min(similarity, IMPRINT_PARTIAL_MAX_SIMILARITY),
        "Imprints are partially similar; no exact confirmation.",
        raw_similarity=similarity,
    )
    payload["shared_tokens"] = shared
    return payload


def combined_shape_color_similarity(
    query_color: str,
    query_shape: str,
    reference_color: str,
    reference_shape: str,
) -> float | None:
    """Combine colour (60%) and shape (40%), skipping unavailable signals."""
    color_score = color_similarity(query_color, reference_color)
    shape_score = shape_similarity(query_shape, reference_shape)

    if color_score is None and shape_score is None:
        return None
    if color_score is None:
        return round(float(shape_score), 6)
    if shape_score is None:
        return round(float(color_score), 6)
    return round(0.60 * color_score + 0.40 * shape_score, 6)


# ---------------------------------------------------------------------------
# Evidence scoring
# ---------------------------------------------------------------------------
def score_candidate(
    *,
    visual_similarity: float,
    imprint: dict[str, Any],
    shape_color_similarity: float | None,
    imprint_confidence: float | None = None,
) -> dict[str, Any]:
    """Compute the fixed-denominator ranking score and evidence status.

    Missing signals contribute zero; the denominator remains the sum of the
    base weights.  Low-confidence OCR is kept as *uncertain evidence* and can
    never produce a candidate, even when its similarity is high.  A hard
    imprint contradiction is still rejected, because low confidence must not
    turn a contradiction into a match.
    """
    visual = max(0.0, min(1.0, float(visual_similarity)))
    visual_component = visual * WEIGHT_VISUAL

    confidence_value: float | None = None
    if imprint_confidence is not None:
        try:
            confidence_value = max(0.0, min(1.0, float(imprint_confidence)))
        except (TypeError, ValueError):
            confidence_value = None
    imprint_reliable = (
        confidence_value is None
        or confidence_value >= OCR_RELIABLE_CONFIDENCE
    )

    imprint_status = str(imprint.get("status", "missing"))
    imprint_similarity_value = imprint.get("similarity")
    imprint_available = (
        imprint_similarity_value is not None and imprint_status != "missing"
    )
    # Low-confidence OCR is shown as a raw imprint value but contributes no
    # confirmation weight.  This prevents a 40% OCR read from producing a
    # near-100% composite score while leaving the visual/shape evidence visible.
    imprint_usable = imprint_available and imprint_reliable
    if imprint_usable:
        imprint_component = float(imprint_similarity_value) * WEIGHT_OCR
        imprint_weight = WEIGHT_OCR
    else:
        imprint_component = 0.0
        imprint_weight = 0.0

    if shape_color_similarity is not None:
        shape_color_component = float(shape_color_similarity) * WEIGHT_SHAPE_COLOR
        shape_color_weight = WEIGHT_SHAPE_COLOR
    else:
        shape_color_component = 0.0
        shape_color_weight = 0.0

    total = visual_component + imprint_component + shape_color_component
    potential_score = total / TOTAL_BASE_WEIGHT
    coverage = (
        WEIGHT_VISUAL + imprint_weight + shape_color_weight
    ) / TOTAL_BASE_WEIGHT

    missing_information: list[str] = []
    if imprint_status == "missing":
        missing_information.append("imprint")
    if not imprint_reliable:
        missing_information.append("reliable OCR imprint")
    if shape_color_similarity is None:
        missing_information.append("shape/colour")

    rejected = imprint_status == "conflict"

    if rejected:
        evidence_status = "rejected"
        confidence_label = "insufficient_evidence"
        # A rejected row is not ranked.  Keep its visual evidence in the
        # components, but do not display a high composite score for it.
        score = 0.0
    elif not imprint_reliable:
        score = potential_score
        evidence_status = "uncertain"
        confidence_label = "low_ocr_confidence"
    elif coverage < MIN_COVERAGE_FOR_CANDIDATE:
        score = potential_score
        evidence_status = "uncertain"
        confidence_label = "low_evidence"
    elif imprint_status in {"exact", "compatible"} and visual >= VISUAL_MIN_FOR_EVIDENCE:
        score = potential_score
        evidence_status = "candidate"
        confidence_label = "moderate_evidence"
    else:
        score = potential_score
        evidence_status = "uncertain"
        confidence_label = "low_evidence"

    return {
        "score": round(float(score), 6),
        "score_percent": round(float(score) * 100.0, 1),
        "potential_score": round(float(potential_score), 6),
        "potential_score_percent": round(float(potential_score) * 100.0, 1),
        "coverage": round(float(coverage), 4),
        "weights_used": {
            "visual": round(WEIGHT_VISUAL / TOTAL_BASE_WEIGHT, 4),
            "imprint": round(imprint_weight / TOTAL_BASE_WEIGHT, 4),
            "shape_color": round(shape_color_weight / TOTAL_BASE_WEIGHT, 4),
        },
        "components": {
            "visual": round(float(visual_component), 6),
            "imprint": round(float(imprint_component), 6),
            "shape_color": round(float(shape_color_component), 6),
        },
        "evidence_status": evidence_status,
        "confidence_label": confidence_label,
        "missing_information": missing_information,
        "imprint_confidence": (
            round(confidence_value, 4) if confidence_value is not None else None
        ),
        "imprint_reliable": bool(imprint_reliable),
        "rejected": rejected,
    }


class PillMatcher:
    """Load the gallery matrix + SQLite metadata and rank query pills."""

    def __init__(
        self,
        embeddings_path: Path | str = EMBEDDINGS_PATH,
        db_path: Path | str = DB_PATH,
    ) -> None:
        self.embeddings_path = Path(embeddings_path).resolve()
        self.db_path = Path(db_path).resolve()
        self.embeddings = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.records: list[dict[str, Any]] = []
        self._normalized_imprints: list[str] = []
        self.metadata: dict[str, str] = {}
        metric_model = MetricProjection.load(METRIC_MODEL_PATH)
        self.metric_model = (
            metric_model
            if metric_model is not None
            and bool((metric_model.metadata or {}).get("activation", {}).get("validation_improved"))
            else None
        )
        # Load calibration model
        trained_model = CalibrationModel.load(CALIBRATION_MODEL_PATH)
        self.calibration_model_is_trained = bool(
            trained_model is not None and trained_model.trained
        )
        if trained_model is None or not trained_model.trained:
            self.calibration_model = CalibrationModel.default()
            logger.info("Using default (uncalibrated) scoring model")
        else:
            self.calibration_model = trained_model
            logger.info("Loaded calibration model from %s", CALIBRATION_MODEL_PATH)
        self.reload()

    # ------------------------------------------------------------------
    # Loading / validation
    # ------------------------------------------------------------------
    def reload(self) -> None:
        """Reload embeddings and metadata (safe after a gallery rebuild)."""
        if not self.embeddings_path.is_file():
            raise MatcherError(
                f"Gallery embeddings not found: {self.embeddings_path}. "
                "Run `python dataset_indexer.py` first."
            )
        if not self.db_path.is_file():
            raise MatcherError(
                f"Gallery database not found: {self.db_path}. "
                "Run `python dataset_indexer.py` first."
            )

        try:
            embeddings = np.load(self.embeddings_path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise MatcherError(f"Could not load {self.embeddings_path}: {exc}") from exc

        if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
            raise MatcherError(
                f"Expected embeddings shaped (N, {EMBEDDING_DIM}), got {embeddings.shape}"
            )
        if embeddings.shape[0] == 0:
            raise MatcherError("Gallery embeddings matrix is empty.")

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-12):
            raise MatcherError("Gallery contains invalid or zero-length embeddings.")
        if not np.allclose(norms, 1.0, atol=1e-3):
            embeddings = embeddings / norms
        if self.metric_model is not None:
            embeddings = self.metric_model.transform(embeddings)

        records = db.fetch_reference_rows(self.db_path)
        if len(records) != embeddings.shape[0]:
            raise MatcherError(
                "Gallery is inconsistent: "
                f"{embeddings.shape[0]} embeddings vs {len(records)} database rows. "
                "Rebuild with `python dataset_indexer.py`."
            )

        indices = [int(row["embedding_index"]) for row in records]
        if indices != list(range(len(records))):
            raise MatcherError(
                "Gallery embedding_index values are not contiguous. Rebuild the gallery."
            )

        self.embeddings = embeddings
        self.records = records
        self._normalized_imprints = [
            normalize_imprint(str(row.get("imprint", ""))) for row in records
        ]
        self.metadata = db.get_gallery_metadata(self.db_path)

    @staticmethod
    def _group_key(record: dict[str, Any]) -> str:
        return str(
            record.get("group_key")
            or record.get("ndc11")
            or record.get("ndc")
            or record.get("pill_name")
            or ""
        )

    def stats(self) -> dict[str, Any]:
        """Return gallery size and scoring configuration."""
        with self._lock_context():
            records = list(self.records)
            embeddings = self.embeddings
            groups = {self._group_key(row) for row in records if self._group_key(row)}
            imprint_count = sum(
                1 for row in records if normalize_imprint(str(row.get("imprint", "")))
            )
            record_types: dict[str, int] = {}
            for row in records:
                key = str(row.get("record_type") or "reference")
                record_types[key] = record_types.get(key, 0) + 1
            return {
                "gallery_images": len(records),
                "gallery_classes": len(groups),
                "embedding_dim": int(embeddings.shape[1]) if embeddings.size else 0,
                "embeddings_path": str(self.embeddings_path),
                "db_path": str(self.db_path),
                "model": self.metadata.get("model"),
                "metric_projection": "active" if self.metric_model is not None else "inactive",
                "metric_model_path": str(METRIC_MODEL_PATH),
                "built_at": self.metadata.get("built_at"),
                "record_types": record_types,
                "imprint_coverage": (
                    round(imprint_count / len(records), 4) if records else 0.0
                ),
                "base_weights": {
                    "visual": WEIGHT_VISUAL,
                    "ocr": WEIGHT_OCR,
                    "shape_color": WEIGHT_SHAPE_COLOR,
                },
                "scoring_policy": (
                    "A trained calibrated evidence combiner controls ranking; "
                    "the fixed score is diagnostic only. Missing or contradictory "
                    "signals cannot be promoted by visual similarity, and no score "
                    "is a medical probability."
                ),
                "ocr_backend": "rapidfuzz" if _HAS_RAPIDFUZZ else "difflib",
                "calibration": {
                    "model_path": str(CALIBRATION_MODEL_PATH),
                    "model_loaded": self.calibration_model_is_trained,
                    "tier_match_threshold": TIER_MATCH_THRESHOLD,
                    "tier_uncertain_threshold": TIER_UNCERTAIN_THRESHOLD,
                    "margin_min": MARGIN_MIN,
                },
            }

    class _LockContext:
        def __init__(self, owner: "PillMatcher") -> None:
            self.owner = owner

        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc_info: object) -> None:
            return None

    def _lock_context(self) -> "_LockContext":
        # The gallery is immutable between reloads.  A context manager keeps
        # the public stats code simple without holding a lock across renders.
        return self._LockContext(self)

    # ------------------------------------------------------------------
    # Calibrated tier evidence
    # ------------------------------------------------------------------
    @staticmethod
    def _result_group_key(result: dict[str, Any]) -> str:
        """Return the pill-group identity of a ranked row.

        Two reference views of the same pill must not be mistaken for two
        competing pills, so the margin gate always compares *different*
        groups.
        """
        return str(
            result.get("group_key")
            or result.get("ndc11")
            or result.get("ndc")
            or result.get("pill_name")
            or f"index:{result.get('embedding_index')}"
        )

    @staticmethod
    def _segmentation_evidence(
        analysis: "PillAnalysis | None",
    ) -> dict[str, Any]:
        """Return structured segmentation evidence for query safety gates."""
        if analysis is None:
            return {
                "ok": False,
                "area_ratio": None,
                "reason_codes": ["segmentation_missing"],
                "status": "segmentation_failed",
                "candidate_count": 0,
            }
        status = str(getattr(analysis, "segmentation_status", "ok") or "ok")
        reasons = list(getattr(analysis, "segmentation_reason_codes", []) or [])
        success = bool(getattr(analysis, "segmentation_success", False))
        area_ratio = getattr(analysis, "segmentation_area_ratio", None)
        if area_ratio is None:
            area_ratio = 0.0
        if not success:
            if not reasons:
                reasons = [status if status != "ok" else "segmentation_failed"]
            return {
                "ok": False,
                "area_ratio": float(area_ratio),
                "reason_codes": list(dict.fromkeys(reasons)),
                "status": status,
                "candidate_count": int(getattr(analysis, "segmentation_candidate_count", 0)),
            }
        return {
            "ok": True,
            "area_ratio": float(area_ratio),
            "reason_codes": list(dict.fromkeys(reasons)),
            "status": status,
            "candidate_count": int(getattr(analysis, "segmentation_candidate_count", 0)),
        }

    def _attach_tier_evidence(
        self,
        ranked: list[dict[str, Any]],
        *,
        query_imprint: str,
        segmentation: dict[str, Any],
        ocr_evidence: dict[str, Any] | None = None,
    ) -> None:
        """Attach learned tier evidence using calibrated group margins."""
        if not ranked:
            return

        # Best learned score per pill group.  The margin compares the leader
        # with the best *other* pill, so sibling reference views do not look
        # like a competing product.
        group_scores: dict[str, float] = {}
        for row in ranked:
            group = self._result_group_key(row)
            score = float(row.get("calibrated_score", 0.0))
            if score > group_scores.get(group, 0.0):
                group_scores[group] = score
        ordered_groups = sorted(
            group_scores.items(), key=lambda item: item[1], reverse=True
        )
        best_group, best_group_score = (
            ordered_groups[0] if ordered_groups else ("", 0.0)
        )
        runner_up_score = ordered_groups[1][1] if len(ordered_groups) > 1 else 0.0

        token_evidence = dict(ocr_evidence or {})
        for row in ranked[:_TIER_EVIDENCE_LIMIT]:
            group = self._result_group_key(row)
            competitor_score = (
                runner_up_score if group == best_group else best_group_score
            )
            margin = max(
                0.0,
                float(row.get("calibrated_score", 0.0)) - competitor_score,
            )
            comparison = {
                "status": row.get("imprint_status", "missing"),
                "similarity": row.get("imprint_similarity"),
                "raw_similarity": row.get("imprint_raw_similarity"),
                "shared_tokens": row.get("imprint_shared_tokens", []),
                "tokens": token_evidence.get("tokens", []),
                "query_token_count": int(
                    token_evidence.get("token_count")
                    or row.get("query_imprint_token_count")
                    or 0
                ),
                "reliable_token_count": int(
                    token_evidence.get("reliable_token_count")
                    or row.get("query_reliable_token_count")
                    or 0
                ),
                "reference_token_count": int(
                    row.get("reference_imprint_token_count") or 0
                ),
            }
            tier_result = compute_tier_result(
                visual_similarity=float(row.get("visual_score", 0.0)),
                imprint=comparison,
                shape_color_similarity=row.get("shape_color_similarity"),
                ocr_confidence=row.get("query_imprint_confidence"),
                query_imprint=query_imprint,
                reference_imprint=str(row.get("imprint", "")),
                coverage=float(row.get("coverage", 0.0)),
                segmentation_ok=bool(segmentation.get("ok", False)),
                segmentation_area_ratio=segmentation.get("area_ratio"),
                segmentation_reason_codes=segmentation.get("reason_codes", []),
                margin=margin,
                calibration_model=self.calibration_model,
                evidence_status=str(row.get("evidence_status", "uncertain")),
            )
            row["tier"] = tier_result.tier
            row["tier_key"] = tier_result.tier_key
            row["calibrated_score"] = float(tier_result.calibrated_score)
            row["reason_codes"] = list(tier_result.reason_codes)
            row["tier_reason_codes"] = list(tier_result.reason_codes)
            row["evidence"] = tier_result.evidence
            row["gates_passed"] = dict(tier_result.gates_passed)

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------
    def _rank(
        self,
        *,
        embedding: np.ndarray,
        imprint: str,
        color: str,
        shape: str,
        imprint_confidence: float | None = None,
        segmentation: dict[str, Any] | None = None,
        ocr_evidence: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        query = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if query.shape != (EMBEDDING_DIM,):
            raise ValueError(
                f"Query embedding must have {EMBEDDING_DIM} dimensions, got {query.shape}"
            )
        norm = float(np.linalg.norm(query))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Query embedding is zero-length or invalid.")
        query = query / norm
        if self.metric_model is not None:
            query = self.metric_model.transform(query)[0]

        gallery = self.embeddings
        records = list(self.records)
        query_imprint = normalize_imprint(imprint)
        segmentation = dict(segmentation or {})
        ocr_evidence = dict(ocr_evidence or {})
        query_tokens = list(ocr_evidence.get("tokens") or [])
        query_token_count = int(ocr_evidence.get("token_count") or len(query_tokens))
        reliable_token_count = int(
            ocr_evidence.get("reliable_token_count")
            or sum(1 for token in query_tokens if bool(token.get("reliable")))
        )

        visual_raw = np.dot(gallery, query).astype(np.float32)
        visual_scores = np.clip(visual_raw, 0.0, 1.0)

        ranked: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        # Reference views of the same pill share an imprint.  Cache the
        # comparison per distinct imprint so a full-gallery search does not
        # recompute the same fuzzy text comparison thousands of times.
        comparison_cache: dict[str, dict[str, Any]] = {}

        for index, record in enumerate(records):
            reference_imprint = str(record.get("imprint", "") or "")
            comparison = comparison_cache.get(reference_imprint)
            if comparison is None:
                comparison = imprint_comparison(query_imprint, reference_imprint)
                comparison_cache[reference_imprint] = comparison
            shape_color_score = combined_shape_color_similarity(
                color,
                shape,
                str(record.get("color", "")),
                str(record.get("shape", "")),
            )
            scoring = score_candidate(
                visual_similarity=float(visual_scores[index]),
                imprint=comparison,
                shape_color_similarity=shape_color_score,
                imprint_confidence=imprint_confidence,
            )

            result: dict[str, Any] = {
                "score": scoring["score"],
                "score_percent": scoring["score_percent"],
                "potential_score": scoring["potential_score"],
                "potential_score_percent": scoring["potential_score_percent"],
                "visual_similarity": round(float(visual_raw[index]), 6),
                "visual_score": round(float(visual_scores[index]), 6),
                "ocr_similarity": comparison["similarity"],
                "imprint_similarity": comparison["similarity"],
                "imprint_raw_similarity": comparison["raw_similarity"],
                "imprint_status": comparison["status"],
                "imprint_query": comparison["query"],
                "imprint_reference": comparison["reference"],
                "imprint_query_canonical": comparison["query_canonical"],
                "imprint_reference_canonical": comparison["reference_canonical"],
                "imprint_reason": comparison["reason"],
                "imprint_shared_tokens": list(comparison.get("shared_tokens") or []),
                "imprint_reason_codes": list(comparison.get("reason_codes") or []),
                "reference_imprint_token_count": int(
                    comparison.get("reference_token_count") or 0
                ),
                "query_imprint_token_count": query_token_count,
                "query_reliable_token_count": reliable_token_count,
                "query_imprint_confidence": scoring["imprint_confidence"],
                "imprint_reliable": scoring["imprint_reliable"],
                "shape_color_similarity": (
                    round(float(shape_color_score), 6)
                    if shape_color_score is not None
                    else None
                ),
                "coverage": scoring["coverage"],
                "weights_used": scoring["weights_used"],
                "score_components": scoring["components"],
                "evidence_status": scoring["evidence_status"],
                "confidence_label": scoring["confidence_label"],
                "missing_information": scoring["missing_information"],
                "pill_name": record.get("pill_name", ""),
                "ndc": record.get("ndc", ""),
                "ndc11": record.get("ndc11", ""),
                "part": record.get("part", ""),
                "rxcui": record.get("rxcui", ""),
                "imprint": record.get("imprint", ""),
                "imprint_raw": record.get("imprint_raw", ""),
                "imprint_confidence": record.get("imprint_confidence"),
                "color": record.get("color", ""),
                "shape": record.get("shape", ""),
                "image_path": record.get("image_path", ""),
                "image_view": record.get("image_view", ""),
                "image_type": record.get("image_type", ""),
                "source": record.get("source", ""),
                "record_type": record.get("record_type", "reference"),
                "group_key": record.get("group_key", ""),
                "embedding_index": int(record.get("embedding_index", index)),
            }

            if scoring["rejected"]:
                result["rejection_reason"] = comparison["reason"]
                rejected.append(result)
            else:
                ranked.append(result)

        # The learned combiner determines the final order.  The fixed score is
        # retained only as an explainability/diagnostic field.
        for row in ranked:
            features = extract_features(
                visual_similarity=float(row.get("visual_score", 0.0)),
                imprint={
                    "status": row.get("imprint_status", "missing"),
                    "similarity": row.get("imprint_similarity"),
                    "tokens": query_tokens,
                    "query_token_count": query_token_count,
                    "reliable_token_count": reliable_token_count,
                },
                shape_color_similarity=row.get("shape_color_similarity"),
                ocr_confidence=row.get("query_imprint_confidence"),
                query_imprint=query_imprint,
                reference_imprint=str(row.get("imprint", "")),
                coverage=float(row.get("coverage", 0.0)),
            )
            row["calibrated_score"] = float(
                self.calibration_model.predict_proba(features)
            )

        ranked.sort(
            key=lambda item: (
                float(item.get("calibrated_score", 0.0)),
                float(item.get("score", 0.0)),
                float(item.get("visual_score", 0.0)),
            ),
            reverse=True,
        )
        rejected.sort(
            key=lambda item: (item["visual_score"], item["potential_score"]),
            reverse=True,
        )
        self._attach_tier_evidence(
            ranked,
            query_imprint=query_imprint,
            segmentation=segmentation,
            ocr_evidence=ocr_evidence,
        )
        return ranked, rejected

    def _source_inputs(
        self,
        analysis: "PillAnalysis | None",
        embedding: np.ndarray | None,
        imprint: str,
        color: str,
        shape: str,
        imprint_confidence: float | None,
    ) -> tuple[np.ndarray, str, str, str, float | None]:
        if analysis is not None:
            return (
                analysis.embedding,
                analysis.imprint,
                analysis.color,
                analysis.shape,
                analysis.imprint_confidence,
            )
        if embedding is None:
            raise ValueError("Either `analysis` or `embedding` must be provided.")
        return embedding, imprint, color, shape, imprint_confidence

    def match(
        self,
        analysis: "PillAnalysis | None" = None,
        top_k: int = DEFAULT_TOP_K,
        *,
        embedding: np.ndarray | None = None,
        imprint: str = "",
        color: str = "",
        shape: str = "",
        imprint_confidence: float | None = None,
    ) -> list[dict[str, Any]]:
        """Rank eligible gallery views.  Imprint-conflict rows are excluded."""
        (
            query_embedding,
            query_imprint,
            query_color,
            query_shape,
            query_confidence,
        ) = self._source_inputs(
            analysis, embedding, imprint, color, shape, imprint_confidence
        )
        segmentation = self._segmentation_evidence(analysis)
        ranked, _rejected = self._rank(
            embedding=query_embedding,
            imprint=query_imprint,
            color=query_color,
            shape=query_shape,
            imprint_confidence=query_confidence,
            segmentation=segmentation,
            ocr_evidence=dict(getattr(analysis, "ocr_evidence", {}) or {}),
        )
        safe_top_k = max(1, min(int(top_k), MAX_TOP_K))
        top = ranked[:safe_top_k]
        for rank, result in enumerate(top, start=1):
            result["rank"] = rank
        return top

    def diagnose(
        self,
        analysis: "PillAnalysis | None" = None,
        top_k: int = DEFAULT_TOP_K,
        *,
        embedding: np.ndarray | None = None,
        imprint: str = "",
        color: str = "",
        shape: str = "",
        imprint_confidence: float | None = None,
    ) -> dict[str, Any]:
        """Return ranked candidates, rejected contradictions and uncertainty."""
        (
            query_embedding,
            query_imprint,
            query_color,
            query_shape,
            query_confidence,
        ) = self._source_inputs(
            analysis, embedding, imprint, color, shape, imprint_confidence
        )
        segmentation = self._segmentation_evidence(analysis)
        ranked, rejected = self._rank(
            embedding=query_embedding,
            imprint=query_imprint,
            color=query_color,
            shape=query_shape,
            imprint_confidence=query_confidence,
            segmentation=segmentation,
            ocr_evidence=dict(getattr(analysis, "ocr_evidence", {}) or {}),
        )
        safe_top_k = max(1, min(int(top_k), MAX_TOP_K))
        top = ranked[:safe_top_k]
        for rank, result in enumerate(top, start=1):
            result["rank"] = rank

        missing_information: list[str] = []
        if not normalize_imprint(query_imprint):
            missing_information.append("query imprint")
        if not (query_color or "").strip() or (query_color or "").lower() == "unknown":
            missing_information.append("query colour")
        if not (query_shape or "").strip() or (query_shape or "").lower() == "unknown":
            missing_information.append("query shape")
        if query_confidence is not None and query_confidence < OCR_RELIABLE_CONFIDENCE:
            missing_information.append("reliable OCR imprint")
        if top:
            missing_information.extend(top[0].get("missing_information", []))

        if not top:
            if rejected:
                match_status = "imprint_conflict"
                reason = (
                    "Candidate(s) found visually, but their imprints clearly "
                    "contradict the query imprint. No reliable match is reported."
                )
            else:
                match_status = "no_match"
                reason = "No eligible gallery candidate was found."
            uncertainty_level = "insufficient_evidence"
        else:
            best = top[0]
            failed_gates = [
                name
                for name, passed in (best.get("gates_passed") or {}).items()
                if not passed
            ]
            tier = best.get("tier")
            if tier == TIER_MATCH_LABEL:
                match_status = "candidate"
                reason = (
                    "Candidate supported by imprint and visual evidence. This is "
                    "not a confirmed medication; pharmacist verification is required."
                )
                uncertainty_level = "moderate"
            elif tier == TIER_UNCERTAIN_LABEL:
                match_status = "uncertain"
                gate_text = ", ".join(failed_gates) if failed_gates else "calibration"
                reason = (
                    "The best candidate did not pass every safety gate "
                    f"({gate_text}). It is shown for reference only; no reliable "
                    "identification is reported."
                )
                uncertainty_level = "high"
                missing_information.append("calibrated evidence gates")
            else:
                match_status = "no_match"
                reason = (
                    "The available evidence is incomplete, weak, or contradictory. "
                    "Reference rows are shown for comparison only; no reliable "
                    "identification is reported."
                )
                uncertainty_level = "insufficient_evidence"
            if best["imprint_status"] == "missing":
                missing_information.append("reference imprint")

        # Preserve order while removing duplicates.
        missing_information = list(dict.fromkeys(missing_information))

        tier_counts = {
            TIER_MATCH_LABEL: 0,
            TIER_UNCERTAIN_LABEL: 0,
            TIER_NO_MATCH_LABEL: 0,
        }
        for item in top:
            label = str(item.get("tier") or TIER_NO_MATCH_LABEL)
            if label in tier_counts:
                tier_counts[label] += 1
        rejected_rows = rejected[:MAX_REJECTED_CANDIDATES]
        best = top[0] if top else None

        return {
            "matches": top,
            "rejected_candidates": rejected_rows,
            "counts": {
                "candidate": tier_counts[TIER_MATCH_LABEL],
                "uncertain": tier_counts[TIER_UNCERTAIN_LABEL],
                "no_match": tier_counts[TIER_NO_MATCH_LABEL],
                "rejected": len(rejected_rows),
            },
            "tier_counts": tier_counts,
            "match_status": match_status,
            "reason": reason,
            "tier": best.get("tier") if best else TIER_NO_MATCH_LABEL,
            "tier_key": best.get("tier_key") if best else "no_match",
            "calibrated_score": best.get("calibrated_score") if best else None,
            "reason_codes": list(best.get("reason_codes", [])) if best else [],
            "tier_reason_codes": list(best.get("tier_reason_codes", [])) if best else [],
            "evidence": dict(best.get("evidence", {})) if best else {},
            "gates_passed": dict(best.get("gates_passed", {})) if best else {},
            "segmentation": segmentation,
            "calibration": {
                "trained": bool(self.calibration_model_is_trained),
                "status": (
                    "trained" if self.calibration_model_is_trained else "untrained_fallback"
                ),
                "model_path": str(CALIBRATION_MODEL_PATH),
            },
            "uncertainty": {
                "level": uncertainty_level,
                "coverage": best["coverage"] if best else 0.0,
                "missing_information": missing_information,
                "note": (
                    "Scores summarize visual/evidence agreement only; they are not "
                    "medical probabilities and cannot verify composition."
                ),
            },
            "missing_information": missing_information,
            "query_imprint": normalize_imprint(query_imprint),
            "query_imprint_confidence": query_confidence,
            "query_imprint_token_count": int(
                (getattr(analysis, "ocr_evidence", {}) or {}).get("token_count", 0)
            ),
            "query_reliable_token_count": int(
                (getattr(analysis, "ocr_evidence", {}) or {}).get(
                    "reliable_token_count", 0
                )
            ),
            "imprint_reliable": bool(best.get("gates_passed", {}).get("imprint_readable", False))
            if best
            else False,
        }

    def match_unique(
        self,
        analysis: "PillAnalysis | None" = None,
        top_k: int = DEFAULT_TOP_K,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Keep the best view per NDC11+Part/group and attach sibling views."""
        diagnostics = self.diagnose(analysis, top_k=max(top_k * 5, top_k), **kwargs)
        unique: list[dict[str, Any]] = []
        by_group: dict[str, dict[str, Any]] = {}

        for result in diagnostics["matches"]:
            key = result.get("group_key") or self._group_key(result)
            if key in by_group:
                by_group[key]["views"].append(
                    {
                        "embedding_index": result["embedding_index"],
                        "image_path": result["image_path"],
                        "image_view": result["image_view"],
                        "visual_score": result["visual_score"],
                        "imprint": result["imprint"],
                        "reference_imprint": result["imprint_reference"],
                    }
                )
                continue
            result = dict(result)
            result["views"] = [
                {
                    "embedding_index": result["embedding_index"],
                    "image_path": result["image_path"],
                    "image_view": result["image_view"],
                    "visual_score": result["visual_score"],
                    "imprint": result["imprint"],
                    "reference_imprint": result["imprint_reference"],
                }
            ]
            by_group[key] = result
            unique.append(result)
            if len(unique) >= top_k:
                break

        for rank, result in enumerate(unique, start=1):
            result["rank"] = rank
        return unique


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------
def _print_table(results: Sequence[dict[str, Any]]) -> None:
    if not results:
        print("No reliable matches.")
        return
    print(
        f"{'Rank':<5} {'Score':>7} {'Visual':>7} {'Imprint':>8} "
        f"{'S/C':>7} {'Evidence':<10}  Pill"
    )
    print("-" * 96)
    for result in results:
        imprint = result.get("ocr_similarity")
        sc = result.get("shape_color_similarity")
        print(
            f"{result['rank']:<5} "
            f"{result['score_percent']:>6.1f}% "
            f"{result['visual_score']:>7.3f} "
            f"{(f'{imprint:.3f}' if imprint is not None else '   -   '):>8} "
            f"{(f'{sc:.3f}' if sc is not None else '   -   '):>7} "
            f"{result.get('evidence_status', ''):<10}  "
            f"{result['pill_name']}"
        )
        details = []
        if result.get("ndc"):
            details.append(f"NDC {result['ndc']}")
        if result.get("part"):
            details.append(f"part {result['part']}")
        if result.get("color"):
            details.append(result["color"])
        if result.get("shape"):
            details.append(result["shape"])
        if result.get("imprint"):
            details.append(f"imprint '{result['imprint']}'")
        if result.get("imprint_status"):
            details.append(f"imprint status={result['imprint_status']}")
        if details:
            print(f"      {' | '.join(details)}")
    print("-" * 96)


def main() -> int:
    parser = argparse.ArgumentParser(description="Match one pill image against the gallery.")
    parser.add_argument("--image", type=Path, required=True, help="Query image path")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--no-ocr", action="store_true", help="Skip EasyOCR")
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()

    from pill_pipeline import analyze_pill

    matcher = PillMatcher(args.embeddings, args.db)
    analysis = analyze_pill(args.image, run_ocr=not args.no_ocr)
    print(f"Query: {args.image}")
    print(
        f"Detected: color={analysis.color}, shape={analysis.shape}, "
        f"aspect={analysis.aspect_ratio:.2f}, circularity={analysis.circularity:.2f}"
    )
    print(f"OCR: {analysis.imprint or '(no readable imprint)'}")
    if analysis.imprint_confidence is not None:
        print(f"OCR confidence: {analysis.imprint_confidence:.3f}")
    print(f"Latency: {analysis.timings_ms['total_ms']:.0f} ms")
    print()
    diagnostics = matcher.diagnose(analysis, args.top_k)
    _print_table(diagnostics["matches"])
    print(f"\nStatus: {diagnostics['match_status']}")
    print(f"Reason: {diagnostics['reason']}")
    if diagnostics["rejected_candidates"]:
        print("\nRejected due to imprint conflict:")
        _print_table(diagnostics["rejected_candidates"])
    print(f"\nSAFETY: {DISCLAIMER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
