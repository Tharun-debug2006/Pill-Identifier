"""Honest evaluation for the offline pill identifier.

The visual gallery must contain **reference images only**.  Consumer/training
images are evaluation data and are never added to the gallery.  This script
reports metrics only when there are enough eligible queries; otherwise it says
so explicitly instead of inventing numbers.

Run::

    python evaluate.py --limit 50
    python evaluate.py --no-ocr --json evaluation_report.json
    python evaluate.py --no-regression-gate

Reported metrics
----------------
* Closed-set and open-set Top-1 / Top-3 retrieval.
* Claimed-match coverage, abstention, selective accuracy and selective risk.
* Wrong-confident rate overall (all queries) and among claimed matches.
* Tier confusion counts for the fixed three-tier safety labels.
* Per-product-group split metrics using the same deterministic hash split as
  calibration (``NDC11 + Part``).  These labels describe group assignment, not
  a leakage-free consumer benchmark: the gallery necessarily contains the
  query product for closed-set rows.
* OCR character accuracy, reported only from annotated imprints.  When no
  annotations exist the metric is ``insufficient_annotations`` rather than a
  fabricated number.
* Warm end-to-end p50/p95 latency (the first query is discarded as a warm-up).
* A wrong-confident regression gate against the preserved baseline report.

A single-class gallery is reported as insufficient evidence for a real
accuracy claim.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.config import DATA_DIR, DB_PATH, DISCLAIMER, EMBEDDINGS_PATH, EVALUATION_REPORT_PATH
from src.matcher import MatcherError, PillMatcher
from src.metadata_utils import (
    ReferenceCandidate,
    find_training_metadata,
    load_evaluation_candidates,
)
from src.pill_pipeline import analyze_pill
from src.splits import assign_group_split

TIER_KEYS = ("match", "uncertain", "no_match")
GROUP_SPLITS = ("train", "validation", "test", "unknown")

# The preserved baseline report is the comparison point for the safety gate.
BASELINE_REPORT_PATH = Path(__file__).resolve().parent / "baseline_evaluation_report.json"

# A wrong-confident claim is the failure this project most wants to avoid.  The
# baseline produced no claimed matches (every row abstained), so the allowed
# rate starts at zero.  The gate fails when the observed rate rises above the
# baseline plus this tolerance.
DEFAULT_WRONG_CONFIDENT_CEILING = 0.0
WRONG_CONFIDENT_TOLERANCE = 0.0

_CHAR_NORMALIZER = re.compile(r"[^A-Z0-9]+")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without loading the gallery)
# ---------------------------------------------------------------------------
def _parts_match(predicted: Mapping[str, Any], truth: ReferenceCandidate) -> bool:
    """Match NDC11; only compare Part when both sides actually have one."""
    predicted_ndc = str(predicted.get("ndc11") or "").strip()
    truth_ndc = str(truth.ndc11 or "").strip()
    if not predicted_ndc or not truth_ndc:
        return False
    if predicted_ndc != truth_ndc:
        return False
    predicted_part = str(predicted.get("part") or "").strip()
    truth_part = str(truth.part or "").strip()
    if predicted_part and truth_part and predicted_part != truth_part:
        return False
    return True


def _unique_matches(
    matches: Sequence[Mapping[str, Any]], limit: int
) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for match in matches:
        key = str(
            match.get("group_key")
            or match.get("ndc11")
            or match.get("pill_name")
            or ""
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(dict(match))
        if len(unique) >= limit:
            break
    return unique


def _tier_key(row: Mapping[str, Any]) -> str:
    """Return one of match/uncertain/no_match from either new or legacy rows."""
    raw = str(row.get("tier_key") or "").strip().lower()
    if raw in TIER_KEYS:
        return raw
    status = str(row.get("match_status") or "").strip().lower()
    if status == "candidate":
        return "match"
    if status == "uncertain":
        return "uncertain"
    return "no_match"


def _row_is_claimed(row: Mapping[str, Any]) -> bool:
    """A claim is an explicit match-tier result, never a reference-only row."""
    if isinstance(row.get("claimed"), bool):
        return bool(row["claimed"])
    if row.get("tier_key") is not None or row.get("match_status") is not None:
        return _tier_key(row) == "match"
    return not bool(row.get("abstained", False))


def _correct_at(row: Mapping[str, Any], k: int) -> bool:
    key = f"correct_top{int(k)}"
    if key in row:
        return bool(row.get(key))
    if int(k) == 1:
        return bool(row.get("correct_top1"))
    return False


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Linear-interpolation percentile (the common NumPy definition).

    Returns ``None`` for an empty sequence.  ``fraction`` is clamped to [0, 1].
    """
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, float(fraction))) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def latency_summary(values: Sequence[float]) -> dict[str, Any]:
    """Return warm-sample latency statistics in milliseconds."""
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {
            "status": "insufficient_data",
            "samples": 0,
            "p50_ms": None,
            "p95_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    return {
        "status": "ok",
        "samples": len(clean),
        "p50_ms": round(float(percentile(clean, 0.50) or 0.0), 2),
        "p95_ms": round(float(percentile(clean, 0.95) or 0.0), 2),
        "mean_ms": round(sum(clean) / len(clean), 2),
        "min_ms": round(min(clean), 2),
        "max_ms": round(max(clean), 2),
    }


def _normalize_characters(text: str) -> str:
    """Uppercase alphanumerics only; spacing and punctuation are not scored."""
    return _CHAR_NORMALIZER.sub("", str(text or "").upper())


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            insert = current[right_index - 1] + 1
            delete = previous[right_index] + 1
            substitute = previous[right_index - 1] + (left_char != right_char)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def character_accuracy(predicted: str, truth: str) -> float | None:
    """Character accuracy of one OCR string against an annotated imprint.

    ``None`` means there is no annotation and therefore nothing honest to
    score.  An empty prediction against a non-empty annotation scores 0.0.
    """
    truth_clean = _normalize_characters(truth)
    if not truth_clean:
        return None
    predicted_clean = _normalize_characters(predicted)
    distance = _levenshtein(predicted_clean, truth_clean)
    return max(0.0, 1.0 - distance / len(truth_clean))


def compute_metrics(
    rows: Sequence[Mapping[str, Any]],
    top_k: int = 3,
) -> dict[str, Any]:
    """Compute retrieval, calibration, abstention and tier metrics for rows.

    Rows must be dict-like and carry ``correct_top1`` (plus ``correct_top3``
    when available).  ``tier_key``/``match_status`` identifies claimed matches.
    """
    total = len(rows)
    if total == 0:
        return {
            "status": "insufficient_data",
            "queries": 0,
            "top1_accuracy": None,
            "top3_accuracy": None,
            "top_k": int(top_k),
            "topk_accuracy": None,
            "claimed": 0,
            "coverage": None,
            "abstention_rate": None,
            "wrong_confident": 0,
            "wrong_confident_rate": None,
            "wrong_confident_rate_claimed": None,
            "selective_accuracy": None,
            "selective_risk": None,
            "tier_counts": {key: 0 for key in TIER_KEYS},
            "tier_confusion": {
                key: {"total": 0, "correct": 0, "incorrect": 0}
                for key in TIER_KEYS
            },
            "unknown_queries": 0,
            "unknown_rejection_rate": None,
        }

    top1 = sum(1 for row in rows if _correct_at(row, 1))
    top3 = sum(1 for row in rows if _correct_at(row, 3))
    topk = sum(1 for row in rows if _correct_at(row, int(top_k)))
    claimed_rows = [row for row in rows if _row_is_claimed(row)]
    wrong_rows = [row for row in claimed_rows if not _correct_at(row, 1)]

    tier_confusion = {
        key: {"total": 0, "correct": 0, "incorrect": 0} for key in TIER_KEYS
    }
    for row in rows:
        key = _tier_key(row)
        correct = _correct_at(row, 1)
        tier_confusion[key]["total"] += 1
        if correct:
            tier_confusion[key]["correct"] += 1
        else:
            tier_confusion[key]["incorrect"] += 1

    unknown_rows = [
        row for row in rows if str(row.get("split") or "") == "open_set"
    ]
    unknown_rejected = sum(1 for row in unknown_rows if not _row_is_claimed(row))
    claimed = len(claimed_rows)

    return {
        "status": "ok",
        "queries": total,
        "top1_accuracy": round(top1 / total, 4),
        "top3_accuracy": round(top3 / total, 4),
        "top_k": int(top_k),
        "topk_accuracy": round(topk / total, 4),
        "claimed": claimed,
        "coverage": round(claimed / total, 4),
        "abstention_rate": round(1.0 - claimed / total, 4),
        "wrong_confident": len(wrong_rows),
        "wrong_confident_rate": round(len(wrong_rows) / total, 4),
        "wrong_confident_rate_claimed": (
            round(len(wrong_rows) / claimed, 4) if claimed else None
        ),
        "selective_accuracy": (
            round((claimed - len(wrong_rows)) / claimed, 4) if claimed else None
        ),
        "selective_risk": (
            round(len(wrong_rows) / claimed, 4) if claimed else None
        ),
        "tier_counts": {
            key: tier_confusion[key]["total"] for key in TIER_KEYS
        },
        "tier_confusion": tier_confusion,
        "unknown_queries": len(unknown_rows),
        "unknown_rejection_rate": (
            round(unknown_rejected / len(unknown_rows), 4)
            if unknown_rows
            else None
        ),
    }


def compute_wrong_confident_rates(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Wrong-confident counts with both all-query and claimed denominators."""
    total = len(rows)
    claimed_rows = [row for row in rows if _row_is_claimed(row)]
    wrong_rows = [row for row in claimed_rows if not _correct_at(row, 1)]
    return {
        "queries": total,
        "claimed": len(claimed_rows),
        "wrong_confident": len(wrong_rows),
        "rate": round(len(wrong_rows) / total, 4) if total else None,
        "rate_claimed": (
            round(len(wrong_rows) / len(claimed_rows), 4)
            if claimed_rows
            else None
        ),
    }


def _ocr_accuracy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate only rows that carry an annotated ground-truth imprint."""
    annotated = [
        row for row in rows if str(row.get("ground_truth_imprint") or "").strip()
    ]
    scores = [
        float(row["ocr_character_accuracy"])
        for row in annotated
        if row.get("ocr_character_accuracy") is not None
    ]
    if not scores:
        return {
            "status": "insufficient_annotations",
            "annotated_queries": 0,
            "scored_queries": 0,
            "mean_character_accuracy": None,
            "exact_match_rate": None,
            "reason": (
                "No annotated ground-truth imprints are available for the "
                "evaluated consumer images, so OCR character accuracy is not "
                "reported."
            ),
        }
    exact = sum(1 for score in scores if score >= 0.9999)
    return {
        "status": "ok",
        "annotated_queries": len(annotated),
        "scored_queries": len(scores),
        "mean_character_accuracy": round(sum(scores) / len(scores), 4),
        "exact_match_rate": round(exact / len(scores), 4),
        "reason": (
            f"Character accuracy is computed for {len(scores)} of "
            f"{len(rows)} queries that have an annotated imprint."
        ),
    }


def check_wrong_confident_regression(
    observed_rows: Sequence[Mapping[str, Any]],
    *,
    baseline_path: Path | str = BASELINE_REPORT_PATH,
    tolerance: float = WRONG_CONFIDENT_TOLERANCE,
    absolute_ceiling: float | None = DEFAULT_WRONG_CONFIDENT_CEILING,
) -> dict[str, Any]:
    """Compare the observed wrong-confident rate with the preserved baseline.

    ``failed`` is true when the observed all-query wrong-confident rate exceeds
    the baseline rate (or the absolute floor) plus ``tolerance``.  A failure is
    treated as a safety regression by the command-line evaluator.
    """
    observed = compute_wrong_confident_rates(observed_rows)
    baseline_rows: list[Mapping[str, Any]] = []
    baseline_rate: float | None = None
    baseline_info: dict[str, Any] | None = None
    resolved = Path(baseline_path).resolve() if baseline_path else None

    if resolved and resolved.is_file():
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
            baseline_rows = list(payload.get("per_image") or [])
            baseline_info = compute_wrong_confident_rates(baseline_rows)
            baseline_rate = baseline_info["rate"]
        except (OSError, json.JSONDecodeError):
            baseline_rows = []

    floor = (
        float(absolute_ceiling)
        if absolute_ceiling is not None
        else 0.0
    )
    comparison_rate = baseline_rate if baseline_rate is not None else floor
    ceiling = max(floor, comparison_rate) + max(0.0, float(tolerance))
    observed_rate = observed["rate"]
    failed = (
        observed_rate is not None
        and observed_rate > ceiling + 1e-12
    )

    if observed_rate is None:
        status = "insufficient_data"
    elif failed:
        status = "regression"
    elif baseline_info is None:
        status = "no_baseline"
    else:
        status = "ok"

    return {
        "status": status,
        "failed": failed,
        "passed": not failed,
        "baseline_path": str(resolved) if resolved else None,
        "baseline": baseline_info,
        "observed": observed,
        "baseline_rate": baseline_rate,
        "observed_rate": observed_rate,
        "ceiling": round(ceiling, 6),
        "tolerance": round(max(0.0, float(tolerance)), 6),
        "note": (
            "Wrong-confident means a claimed match-tier row whose top-1 group "
            "does not match the annotated product. The gate prefers abstention "
            "over a false identification."
        ),
    }


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def _load_evaluation_images(
    data_dir: Path,
    *,
    max_classes: int = 0,
) -> tuple[list[ReferenceCandidate], dict[str, Any]]:
    metadata = find_training_metadata(data_dir)
    if metadata is None:
        return [], {"status": "no_evaluation_metadata", "data_dir": str(data_dir)}

    try:
        candidates, column_map, columns, rows, skipped = load_evaluation_candidates(
            metadata,
            data_root=data_dir,
            max_classes=max_classes,
        )
    except ValueError as exc:
        # The official metadata can be present while its consumer images were
        # never downloaded.  That is "no evaluation data", not a crash.
        return [], {
            "status": "no_resolvable_evaluation_images",
            "metadata_path": str(metadata),
            "data_dir": str(data_dir),
            "error": str(exc),
        }
    info = {
        "status": "ok",
        "metadata_path": str(metadata),
        "metadata_rows": len(rows),
        "metadata_columns": len(columns),
        "mapped_columns": column_map.as_dict(),
        "candidates": len(candidates),
        "skipped_rows": len(skipped),
    }
    return candidates, info


def _candidate_group(candidate: ReferenceCandidate) -> str:
    return str(
        candidate.group_key
        or candidate.ndc11
        or candidate.ndc
        or candidate.pill_name
        or ""
    ).strip()


def _group_split(candidate: ReferenceCandidate) -> str:
    group = _candidate_group(candidate)
    if not group:
        return "unknown"
    try:
        return assign_group_split(group)
    except ValueError:
        return "unknown"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(
    *,
    data_dir: Path | str = DATA_DIR,
    embeddings_path: Path | str = EMBEDDINGS_PATH,
    db_path: Path | str = DB_PATH,
    limit: int = 0,
    run_ocr: bool = True,
    top_k: int = 3,
    report_path: Path | str = EVALUATION_REPORT_PATH,
    verbose: bool = True,
    warmup: bool = True,
    baseline_path: Path | str = BASELINE_REPORT_PATH,
    wrong_confident_tolerance: float = WRONG_CONFIDENT_TOLERANCE,
) -> dict[str, Any]:
    """Evaluate the matcher against consumer-grade images (never the gallery)."""
    data_dir = Path(data_dir).resolve()
    started = time.perf_counter()
    top_k = max(1, int(top_k))
    retrieval_depth = max(top_k, 3)

    matcher = PillMatcher(embeddings_path, db_path)
    gallery_paths = {
        Path(str(row.get("image_path", ""))).resolve()
        for row in matcher.records
        if row.get("image_path")
    }
    gallery_ndc = {
        str(row.get("ndc11") or "").strip()
        for row in matcher.records
        if str(row.get("ndc11") or "").strip()
    }
    gallery_groups = {
        str(row.get("group_key") or "").strip()
        for row in matcher.records
        if str(row.get("group_key") or "").strip()
    }

    candidates, dataset_info = _load_evaluation_images(data_dir)
    eligible: list[ReferenceCandidate] = []
    excluded: list[dict[str, str]] = []
    seen_paths: set[Path] = set()

    for candidate in candidates:
        path = candidate.image_path.resolve()
        if path in seen_paths:
            excluded.append({"path": str(path), "reason": "duplicate evaluation image"})
            continue
        seen_paths.add(path)
        if path in gallery_paths:
            excluded.append({"path": str(path), "reason": "image is in the gallery"})
            continue
        layout = f"{candidate.image_type} {candidate.image_view}".upper()
        if "REFERENCE" in layout:
            excluded.append(
                {"path": str(path), "reason": "reference-layout image excluded from eval"}
            )
            continue
        if not path.is_file():
            excluded.append({"path": str(path), "reason": "file not found"})
            continue
        eligible.append(candidate)

    if limit and limit > 0:
        eligible = eligible[:limit]

    # Discard one full request so the reported latency is warm.  This keeps the
    # p50/p95 honest without dropping a real measured row.
    warmup_info: dict[str, Any] = {"performed": False, "error": None}
    if warmup and eligible:
        warm_started = time.perf_counter()
        try:
            warm_analysis = analyze_pill(eligible[0].image_path, run_ocr=run_ocr)
            matcher.diagnose(warm_analysis, top_k=top_k)
            warmup_info = {
                "performed": True,
                "elapsed_ms": round((time.perf_counter() - warm_started) * 1000.0, 2),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - warm-up must not abort eval
            warmup_info = {
                "performed": False,
                "elapsed_ms": round((time.perf_counter() - warm_started) * 1000.0, 2),
                "error": str(exc),
            }

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    if verbose:
        print(
            f"Evaluating {len(eligible)} consumer images "
            f"({len(excluded)} excluded) on {matcher.stats().get('model')}..."
        )

    for index, candidate in enumerate(eligible, start=1):
        try:
            row_started = time.perf_counter()
            analysis = analyze_pill(candidate.image_path, run_ocr=run_ocr)
            diagnostics = matcher.diagnose(analysis, top_k=max(10, retrieval_depth * 5))
            latency_ms = (time.perf_counter() - row_started) * 1000.0
            unique = _unique_matches(diagnostics["matches"], retrieval_depth)
            split = "closed_set" if candidate.ndc11 in gallery_ndc else "open_set"
            top = unique[0] if unique else None
            tier_key = str(diagnostics.get("tier_key") or "no_match")
            claimed = bool(
                top
                and top.get("evidence_status") == "candidate"
                and tier_key == "match"
            )
            ground_truth_imprint = str(candidate.imprint or "").strip()
            ocr_score = character_accuracy(
                str(diagnostics.get("query_imprint") or analysis.imprint or ""),
                ground_truth_imprint,
            )

            correct_flags = {
                f"correct_top{k}": any(
                    _parts_match(match, candidate) for match in unique[:k]
                )
                for k in range(1, retrieval_depth + 1)
            }
            rows.append(
                {
                    "path": str(candidate.image_path),
                    "split": split,
                    "group_key": _candidate_group(candidate),
                    "group_split": _group_split(candidate),
                    "ground_truth_name": candidate.pill_name,
                    "ground_truth_ndc11": candidate.ndc11,
                    "ground_truth_part": candidate.part,
                    "ground_truth_imprint": ground_truth_imprint,
                    "ocr_character_accuracy": (
                        round(ocr_score, 4) if ocr_score is not None else None
                    ),
                    "ground_truth_in_gallery": candidate.ndc11 in gallery_ndc,
                    "predicted_name": top.get("pill_name") if top else "",
                    "predicted_ndc11": top.get("ndc11") if top else "",
                    "predicted_part": top.get("part") if top else "",
                    "predicted_group_key": top.get("group_key") if top else "",
                    "score": top.get("score") if top else None,
                    "score_percent": top.get("score_percent") if top else None,
                    "visual_score": top.get("visual_score") if top else None,
                    "imprint_status": top.get("imprint_status") if top else None,
                    "evidence_status": top.get("evidence_status") if top else None,
                    "tier": diagnostics.get("tier"),
                    "tier_key": tier_key,
                    "calibrated_score": diagnostics.get("calibrated_score"),
                    "reason_codes": list(diagnostics.get("reason_codes") or []),
                    "match_status": diagnostics["match_status"],
                    "claimed": claimed,
                    "abstained": not claimed,
                    "query_imprint": diagnostics.get("query_imprint", ""),
                    "query_imprint_confidence": diagnostics.get(
                        "query_imprint_confidence"
                    ),
                    "candidate_imprints": [
                        match.get("imprint", "") for match in unique
                    ],
                    "rejected_candidates": len(diagnostics["rejected_candidates"]),
                    "latency_ms": round(latency_ms, 2),
                    "timings_ms": {
                        key: round(float(value), 2)
                        for key, value in (analysis.timings_ms or {}).items()
                    },
                    **correct_flags,
                }
            )
            if verbose:
                state = "OK" if correct_flags["correct_top1"] else "MISS"
                print(
                    f"  [{index}/{len(eligible)}] {state} split={split} "
                    f"tier={tier_key} truth={candidate.ndc11} "
                    f"pred={top.get('ndc11') if top else '-'} "
                    f"latency={latency_ms:.0f}ms"
                )
        except Exception as exc:  # noqa: BLE001 - evaluation must continue
            errors.append({"path": str(candidate.image_path), "error": str(exc)})
            if verbose:
                print(f"  [{index}/{len(eligible)}] ERROR {exc}")

    closed_rows = [row for row in rows if row["split"] == "closed_set"]
    open_rows = [row for row in rows if row["split"] == "open_set"]

    by_group_split: dict[str, dict[str, Any]] = {}
    for name in GROUP_SPLITS:
        subset = [row for row in rows if row.get("group_split") == name]
        if subset:
            by_group_split[name] = compute_metrics(subset, top_k)

    latency = latency_summary([row["latency_ms"] for row in rows])
    stage_latency: dict[str, dict[str, Any]] = {}
    for stage in ("preprocess_ms", "color_ms", "embedding_ms", "ocr_ms", "total_ms"):
        stage_latency[stage] = latency_summary(
            [
                float(row["timings_ms"][stage])
                for row in rows
                if row.get("timings_ms") and row["timings_ms"].get(stage) is not None
            ]
        )

    warnings: list[str] = []
    if dataset_info.get("status") != "ok":
        warnings.append(
            "Consumer evaluation images could not be resolved from the "
            f"metadata ({dataset_info.get('metadata_path', 'unknown')}); no "
            "accuracy numbers are reported for this dataset."
        )
    if len(gallery_groups) < 2:
        warnings.append(
            "Gallery contains fewer than two distinct pill groups; accuracy "
            "numbers are not representative of real-world performance."
        )
    if len(closed_rows) < 30:
        warnings.append(
            f"Only {len(closed_rows)} closed-set queries; treat metrics as a "
            "smoke test, not a benchmark."
        )
    if not open_rows:
        warnings.append(
            "No open-set queries available, so unknown-pill rejection cannot "
            "be measured on this dataset."
        )
    ocr_accuracy = _ocr_accuracy(rows)
    if ocr_accuracy["status"] != "ok":
        warnings.append(
            "OCR character accuracy is unavailable because the evaluated "
            "metadata has no annotated imprints."
        )

    regression = check_wrong_confident_regression(
        rows,
        baseline_path=baseline_path,
        tolerance=wrong_confident_tolerance,
    )
    if regression["failed"]:
        warnings.append(
            "SAFETY REGRESSION: the wrong-confident rate exceeded the baseline "
            f"ceiling ({regression['observed_rate']} > {regression['ceiling']})."
        )

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok" if rows else "insufficient_data",
        "data_dir": str(data_dir),
        "gallery": {
            "images": len(matcher.records),
            "groups": len(gallery_groups),
            "ndc11": len(gallery_ndc),
            "embeddings_path": str(Path(embeddings_path).resolve()),
            "db_path": str(Path(db_path).resolve()),
        },
        "evaluation_dataset": dataset_info,
        "eligible_queries": len(eligible),
        "excluded": excluded,
        "errors": errors,
        "metrics": {
            "closed_set": compute_metrics(closed_rows, top_k),
            "open_set": compute_metrics(open_rows, top_k),
            "all": compute_metrics(rows, top_k),
            "by_group_split": by_group_split,
        },
        "ocr_character_accuracy": ocr_accuracy,
        "latency": {
            "warmup": warmup_info,
            "end_to_end_ms": latency,
            "by_stage_ms": stage_latency,
            "note": (
                "Latency samples exclude the discarded warm-up request. "
                "Stage timings come from the pipeline's own timers."
            ),
        },
        "safety_regression": regression,
        "warnings": warnings,
        "per_image": rows,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "run_ocr": bool(run_ocr),
        "disclaimer": DISCLAIMER,
        "note": (
            "Scores are evidence/ranking scores, not medical probabilities. "
            "Metrics are only reported for evaluated images. Group-split "
            "labels are deterministic product-group assignments, not a "
            "leakage-free consumer benchmark."
        ),
    }

    report_path = Path(report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------
def _format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _print_metrics_block(name: str, metrics: Mapping[str, Any]) -> None:
    print(f"\n[{name}]")
    print(f"  queries            : {metrics['queries']}")
    if metrics["status"] != "ok":
        print("  metrics            : insufficient data (not fabricated)")
        return
    print(f"  top-1 accuracy     : {_format_percent(metrics['top1_accuracy'])}")
    print(f"  top-3 accuracy     : {_format_percent(metrics['top3_accuracy'])}")
    print(f"  claimed / coverage : {metrics['claimed']} / {_format_percent(metrics['coverage'])}")
    print(f"  abstention rate    : {_format_percent(metrics['abstention_rate'])}")
    print(
        "  wrong-confident    : "
        f"{metrics['wrong_confident']} "
        f"(all {_format_percent(metrics['wrong_confident_rate'])}, "
        f"claimed {_format_percent(metrics['wrong_confident_rate_claimed'])})"
    )
    print(
        "  selective accuracy : "
        f"{_format_percent(metrics['selective_accuracy'])} "
        f"(risk {_format_percent(metrics['selective_risk'])})"
    )
    counts = metrics["tier_counts"]
    print(
        "  tier counts        : "
        f"match {counts['match']}, uncertain {counts['uncertain']}, "
        f"no_match {counts['no_match']}"
    )
    if metrics.get("unknown_rejection_rate") is not None:
        print(
            "  unknown rejection  : "
            f"{_format_percent(metrics['unknown_rejection_rate'])}"
        )


def _print_report(report: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("PILL IDENTIFIER EVALUATION")
    print("=" * 78)
    print(f"Status            : {report['status']}")
    print(f"Eligible queries  : {report['eligible_queries']}")
    print(f"Gallery groups    : {report['gallery']['groups']}")
    for split in ("closed_set", "open_set", "all"):
        _print_metrics_block(split, report["metrics"][split])

    group_metrics = report["metrics"].get("by_group_split") or {}
    if group_metrics:
        print("\nGrouped product splits")
        for name, metrics in group_metrics.items():
            print(
                f"  {name:<12} queries={metrics['queries']:<4} "
                f"top1={_format_percent(metrics['top1_accuracy'])} "
                f"wrong-confident={_format_percent(metrics['wrong_confident_rate'])}"
            )

    ocr = report.get("ocr_character_accuracy") or {}
    print("\nOCR character accuracy")
    if ocr.get("status") == "ok":
        print(f"  mean character acc : {_format_percent(ocr['mean_character_accuracy'])}")
        print(f"  exact match rate   : {_format_percent(ocr['exact_match_rate'])}")
        print(f"  annotated queries  : {ocr['annotated_queries']}")
    else:
        print("  unavailable        : insufficient annotations (not fabricated)")

    latency = report.get("latency") or {}
    end_to_end = latency.get("end_to_end_ms") or {}
    print("\nWarm latency (ms)")
    if end_to_end.get("status") == "ok":
        print(
            f"  end-to-end         : p50 {end_to_end['p50_ms']:.0f}, "
            f"p95 {end_to_end['p95_ms']:.0f} "
            f"({end_to_end['samples']} samples)"
        )
        for stage, values in (latency.get("by_stage_ms") or {}).items():
            if values.get("status") == "ok":
                print(
                    f"  {stage:<18} : p50 {values['p50_ms']:.0f}, "
                    f"p95 {values['p95_ms']:.0f}"
                )
    else:
        print("  unavailable        : no successful measured queries")

    regression = report.get("safety_regression") or {}
    print("\nSafety regression gate")
    print(f"  status             : {regression.get('status')}")
    print(
        "  wrong-confident    : "
        f"observed {_format_percent(regression.get('observed_rate'))} vs "
        f"ceiling {_format_percent(regression.get('ceiling'))}"
    )

    if report["warnings"]:
        print("\nWarnings:")
        for warning in report["warnings"]:
            print(f"  - {warning}")
    print(f"\nReport written to  : {report['report_path']}")
    print(f"SAFETY: {DISCLAIMER}")
    print("=" * 78 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the pill matcher on consumer/training images."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument(
        "--limit", type=int, default=0, help="Maximum queries; 0 = all"
    )
    parser.add_argument("--no-ocr", action="store_true", help="Skip EasyOCR")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", type=Path, default=EVALUATION_REPORT_PATH)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE_REPORT_PATH,
        help="Preserved baseline report for the wrong-confident gate.",
    )
    parser.add_argument(
        "--wrong-confident-tolerance",
        type=float,
        default=WRONG_CONFIDENT_TOLERANCE,
        help="Allowed increase over the baseline wrong-confident rate.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Keep the first query in the latency sample instead of discarding it.",
    )
    parser.add_argument(
        "--no-regression-gate",
        action="store_true",
        help="Do not return a failure exit code when the safety gate trips.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    try:
        report = evaluate(
            data_dir=args.data_dir,
            embeddings_path=args.embeddings,
            db_path=args.db,
            limit=args.limit,
            run_ocr=not args.no_ocr,
            top_k=max(1, args.top_k),
            report_path=args.json,
            verbose=not args.quiet,
            warmup=not args.no_warmup,
            baseline_path=args.baseline,
            wrong_confident_tolerance=max(0.0, args.wrong_confident_tolerance),
        )
    except MatcherError as exc:
        print(f"Evaluation cannot run: {exc}")
        return 1
    _print_report(report)
    if report.get("safety_regression", {}).get("failed") and not args.no_regression_gate:
        print("Safety regression gate failed; exiting with status 1.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
