"""Train the calibrated evidence combiner with product-group-disjoint splits.

The gallery contains two reference views for most physical products.  Those
views form a positive pair; nearby products from the same split form hard
negatives.  Product groups (NDC11 + Part) are assigned deterministically to
train/validation/test so a product can never leak across splits.

This script is intentionally offline and deterministic.  The held-out test
split is reported once and is never used to fit the combiner or calibrator.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import src.db as db
from src.calibration import FEATURE_NAMES, CalibrationModel, extract_features, train_calibration
from src.config import (
    DB_PATH,
    EMBEDDINGS_PATH,
    OCR_RELIABLE_CONFIDENCE,
    METRIC_MODEL_PATH,
)
from src.matcher import combined_shape_color_similarity, imprint_comparison, score_candidate
from src.imprint_utils import normalize_imprint
from src.metric_learning import MetricProjection
from src.splits import DEFAULT_SPLIT_SEED, assign_group_splits, split_counts


def _group_key(record: dict[str, Any]) -> str:
    return str(
        record.get("group_key")
        or record.get("ndc11")
        or record.get("ndc")
        or record.get("pill_name")
        or ""
    )


def _make_sample(
    *,
    anchor: dict[str, Any],
    candidate: dict[str, Any],
    visual_similarity: float,
    label: int,
    query_imprint: str | None = None,
    ocr_confidence: float | None = None,
    query_variant: str = "full",
) -> tuple[np.ndarray, dict[str, Any]]:
    query_text = normalize_imprint(
        str(anchor.get("imprint") or "") if query_imprint is None else query_imprint
    )
    reference_imprint = str(candidate.get("imprint") or "")
    comparison = imprint_comparison(query_text, reference_imprint)
    shape_color = combined_shape_color_similarity(
        str(anchor.get("color") or ""),
        str(anchor.get("shape") or ""),
        str(candidate.get("color") or ""),
        str(candidate.get("shape") or ""),
    )
    confidence = (1.0 if query_text else None) if ocr_confidence is None else ocr_confidence
    scoring = score_candidate(
        visual_similarity=visual_similarity,
        imprint=comparison,
        shape_color_similarity=shape_color,
        imprint_confidence=confidence,
    )
    features = extract_features(
        visual_similarity=visual_similarity,
        imprint=comparison,
        shape_color_similarity=shape_color,
        ocr_confidence=confidence,
        query_imprint=query_text,
        reference_imprint=reference_imprint,
        coverage=float(scoring["coverage"]),
    )
    row = {
        "anchor_group": _group_key(anchor),
        "candidate_group": _group_key(candidate),
        "label": int(label),
        "query_variant": query_variant,
        "query_imprint": query_text,
        "ocr_confidence": confidence,
        "visual_similarity": round(float(visual_similarity), 6),
        "imprint_status": comparison["status"],
        "imprint_similarity": comparison["similarity"],
        "shape_color_similarity": shape_color,
        "coverage": scoring["coverage"],
    }
    return features, row


def _ocr_query_variants(imprint: str) -> list[tuple[str, float, str]]:
    """Create generic OCR-omission variants for training.

    A gallery row can contain more imprint tokens than a consumer photograph
    exposes (one side may be unreadable).  Training only on byte-identical
    reference pairs teaches the model that compatible evidence is suspicious.
    Each variant omits one token from a multi-token imprint while retaining at
    least two readable tokens.  This is a product-agnostic simulation of
    partial OCR, not a medicine-specific rule.
    """
    normalized = normalize_imprint(imprint)
    tokens = normalized.split()
    variants: list[tuple[str, float, str]] = []
    if normalized:
        variants.append((normalized, 1.0, "full"))
    if len(tokens) >= 3:
        seen = {normalized}
        for omitted_index, _token in enumerate(tokens):
            remaining = tokens[:omitted_index] + tokens[omitted_index + 1 :]
            if len(remaining) < 2:
                continue
            partial = normalize_imprint(" ".join(remaining))
            if not partial or partial in seen:
                continue
            seen.add(partial)
            # 0.80 is deliberately close to conservative consumer OCR reads,
            # while remaining above the runtime reliability gate.
            variants.append((partial, 0.80, f"omitted_token_{omitted_index}"))
    return variants


def _build_split_samples(
    records: list[dict[str, Any]],
    embeddings: np.ndarray,
    indices: list[int],
    *,
    negatives_per_anchor: int,
) -> tuple[list[np.ndarray], list[int], list[dict[str, Any]]]:
    """Build positives and visual hard negatives for one product split."""
    if not indices:
        return [], [], []
    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        group_to_indices[_group_key(records[index])].append(index)

    split_matrix = embeddings[indices].astype(np.float32, copy=False)
    similarities = split_matrix @ split_matrix.T
    local_position = {global_index: local_index for local_index, global_index in enumerate(indices)}
    features: list[np.ndarray] = []
    labels: list[int] = []
    rows: list[dict[str, Any]] = []

    for local_index, global_index in enumerate(indices):
        anchor = records[global_index]
        anchor_group = _group_key(anchor)
        positives = [index for index in group_to_indices[anchor_group] if index != global_index]
        if not positives:
            continue
        positive_index = max(
            positives,
            key=lambda index: float(similarities[local_index, local_position[index]]),
        )
        neighbour_count = min(len(indices), max(20, negatives_per_anchor * 8))
        nearest_local = np.argpartition(
            similarities[local_index], -neighbour_count
        )[-neighbour_count:]
        negatives: list[int] = []
        for local_candidate in nearest_local:
            candidate_index = indices[int(local_candidate)]
            if _group_key(records[candidate_index]) == anchor_group:
                continue
            negatives.append(candidate_index)
            if len(negatives) >= negatives_per_anchor:
                break

        for query_imprint, confidence, query_variant in _ocr_query_variants(
            str(anchor.get("imprint") or "")
        ):
            positive_feature, positive_row = _make_sample(
                anchor=anchor,
                candidate=records[positive_index],
                visual_similarity=float(
                    similarities[local_index, local_position[positive_index]]
                ),
                label=1,
                query_imprint=query_imprint,
                ocr_confidence=confidence,
                query_variant=query_variant,
            )
            features.append(positive_feature)
            labels.append(1)
            rows.append(positive_row)

            for candidate_index in negatives:
                local_candidate = local_position[candidate_index]
                negative_feature, negative_row = _make_sample(
                    anchor=anchor,
                    candidate=records[candidate_index],
                    visual_similarity=float(
                        similarities[local_index, local_candidate]
                    ),
                    label=0,
                    query_imprint=query_imprint,
                    ocr_confidence=confidence,
                    query_variant=query_variant,
                )
                features.append(negative_feature)
                labels.append(0)
                rows.append(negative_row)
    return features, labels, rows


def _metrics(features: list[np.ndarray], labels: list[int], model: CalibrationModel) -> dict[str, Any]:
    if not features:
        return {"status": "insufficient_data"}
    x = np.stack(features)
    y = np.asarray(labels, dtype=np.int64)
    scores = np.asarray([model.predict_proba(value) for value in x])
    predictions = scores >= 0.5
    result = {
        "status": "ok",
        "examples": int(len(y)),
        "accuracy": round(float(np.mean(predictions == y)), 6),
        "positive_rate": round(float(np.mean(y)), 6),
        "mean_score": round(float(np.mean(scores)), 6),
    }
    try:
        from sklearn.metrics import brier_score_loss, roc_auc_score

        result["roc_auc"] = round(float(roc_auc_score(y, scores)), 6)
        result["brier_score"] = round(float(brier_score_loss(y, scores)), 6)
    except (ImportError, ValueError):
        pass
    return result


def train(
    *,
    embeddings_path: Path | str = EMBEDDINGS_PATH,
    db_path: Path | str = DB_PATH,
    output_path: Path | str = Path("calibration_model.json"),
    report_path: Path | str = Path("calibration_training_report.json"),
    negatives_per_anchor: int = 3,
    seed: str = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    started = time.perf_counter()
    embeddings = np.load(Path(embeddings_path), allow_pickle=False).astype(np.float32)
    metric_model = MetricProjection.load(METRIC_MODEL_PATH)
    metric_active = bool(
        metric_model is not None
        and (metric_model.metadata or {}).get("activation", {}).get("validation_improved")
    )
    if metric_active and metric_model is not None:
        embeddings = metric_model.transform(embeddings)
    records = db.fetch_reference_rows(Path(db_path))
    if len(records) != len(embeddings):
        raise RuntimeError(
            f"Gallery mismatch: {len(records)} records vs {len(embeddings)} embeddings"
        )

    groups = sorted({_group_key(record) for record in records if _group_key(record)})
    assignment = assign_group_splits(groups, seed=seed)
    split_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        split_indices[assignment.get(_group_key(record), "train")].append(index)

    split_samples: dict[str, tuple[list[np.ndarray], list[int], list[dict[str, Any]]]] = {}
    for split_name in ("train", "validation", "test"):
        split_samples[split_name] = _build_split_samples(
            records,
            embeddings,
            split_indices[split_name],
            negatives_per_anchor=negatives_per_anchor,
        )

    train_x, train_y, train_rows = split_samples["train"]
    validation_x, validation_y, validation_rows = split_samples["validation"]
    test_x, test_y, test_rows = split_samples["test"]
    if not train_x or not validation_x:
        raise RuntimeError("Calibration training needs non-empty train and validation splits")

    model = train_calibration(
        train_x,
        train_y,
        validation_features=validation_x,
        validation_labels=validation_y,
        path=Path(output_path),
        metadata={
            "source": "reference_view_product_pairs_with_ocr_omission_augmentation",
            "group_definition": "NDC11+Part",
            "split_seed": seed,
            "split_group_counts": split_counts(assignment),
            "negative_samples_per_anchor": int(negatives_per_anchor),
            "feature_names": list(FEATURE_NAMES),
            "gallery_model": db.get_gallery_metadata(Path(db_path)).get("model", ""),
            "metric_projection": "active" if metric_active else "inactive",
            "threshold_selection": "fixed_from_config_on_validation_hard_gates",
            "ocr_confidence_policy": (
                "full gallery reads use confidence 1.0; simulated partial OCR "
                "uses 0.80; runtime must clear "
                f"{OCR_RELIABLE_CONFIDENCE}"
            ),
            "ocr_omission_augmentation": (
                "all distinct one-token omissions from imprints with at least "
                "three tokens; each simulated query retains at least two tokens"
            ),
        },
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
        "model_path": str(Path(output_path).resolve()),
        "model_trained": model.trained,
        "split_seed": seed,
        "group_split_counts": split_counts(assignment),
        "sample_counts": {
            "train": len(train_x),
            "validation": len(validation_x),
            "test": len(test_x),
        },
        "query_variant_counts": {
            "train": dict(sorted(Counter(row["query_variant"] for row in train_rows).items())),
            "validation": dict(
                sorted(Counter(row["query_variant"] for row in validation_rows).items())
            ),
            "test": dict(sorted(Counter(row["query_variant"] for row in test_rows).items())),
        },
        "label_counts": {
            "train_positive": sum(train_y),
            "train_negative": len(train_y) - sum(train_y),
            "validation_positive": sum(validation_y),
            "validation_negative": len(validation_y) - sum(validation_y),
            "test_positive": sum(test_y),
            "test_negative": len(test_y) - sum(test_y),
        },
        "metrics": {
            "train": _metrics(train_x, train_y, model),
            "validation": _metrics(validation_x, validation_y, model),
            "test": _metrics(test_x, test_y, model),
        },
        "validation_metadata": model.metadata.get("validation", {}),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "disclaimer": (
            "Metrics are internal gallery-pair validation metrics, not real-world "
            "pill-identification accuracy or medical probabilities."
        ),
        "sample_examples": {
            "train": train_rows[:5],
            "validation": validation_rows[:5],
            "test": test_rows[:5],
        },
    }
    Path(report_path).write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    report["report_path"] = str(Path(report_path).resolve())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--output", type=Path, default=Path("calibration_model.json"))
    parser.add_argument("--report", type=Path, default=Path("calibration_training_report.json"))
    parser.add_argument("--negatives", type=int, default=3)
    args = parser.parse_args()
    report = train(
        embeddings_path=args.embeddings,
        db_path=args.db,
        output_path=args.output,
        report_path=args.report,
        negatives_per_anchor=max(1, args.negatives),
    )
    print(json.dumps({
        "status": report["status"],
        "model_path": report["model_path"],
        "group_split_counts": report["group_split_counts"],
        "sample_counts": report["sample_counts"],
        "metrics": report["metrics"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
