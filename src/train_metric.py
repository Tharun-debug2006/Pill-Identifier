"""Train and validate a supervised-contrastive residual metric projection."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

import src.db as db
from src.config import DB_PATH, EMBEDDINGS_PATH, METRIC_MODEL_PATH
from src.metric_learning import MetricProjection, supervised_contrastive_loss
from src.splits import DEFAULT_SPLIT_SEED, assign_group_splits, split_counts


def _group_key(record: dict[str, Any]) -> str:
    return str(
        record.get("group_key")
        or record.get("ndc11")
        or record.get("ndc")
        or record.get("pill_name")
        or ""
    )


def _retrieval_metrics(embeddings: np.ndarray, records: list[dict[str, Any]]) -> dict[str, float]:
    if len(embeddings) < 2:
        return {"top1_accuracy": 0.0, "mean_reciprocal_rank": 0.0}
    similarities = embeddings @ embeddings.T
    groups = np.asarray([_group_key(record) for record in records])
    correct = 0
    reciprocal_rank = 0.0
    for index, group in enumerate(groups):
        scores = similarities[index].copy()
        scores[index] = -np.inf
        order = np.argsort(-scores)
        ranks = np.flatnonzero(groups[order] == group)
        if ranks.size:
            correct += 1
            reciprocal_rank += 1.0 / float(ranks[0] + 1)
    return {
        "top1_accuracy": round(correct / len(records), 6),
        "mean_reciprocal_rank": round(reciprocal_rank / len(records), 6),
    }


def train(
    *,
    embeddings_path: Path | str = EMBEDDINGS_PATH,
    db_path: Path | str = DB_PATH,
    output_path: Path | str = METRIC_MODEL_PATH,
    report_path: Path | str = Path("metric_training_report.json"),
    epochs: int = 60,
    seed: str = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    started = time.perf_counter()
    embeddings = np.load(Path(embeddings_path), allow_pickle=False).astype(np.float32)
    records = db.fetch_reference_rows(Path(db_path))
    if len(records) != len(embeddings):
        raise RuntimeError("Gallery records and embeddings are inconsistent")

    groups = sorted({_group_key(record) for record in records if _group_key(record)})
    assignment = assign_group_splits(groups, seed=seed)
    indices_by_split: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        indices_by_split[assignment.get(_group_key(record), "train")].append(index)

    group_to_train: dict[str, list[int]] = defaultdict(list)
    for index in indices_by_split["train"]:
        group_to_train[_group_key(records[index])].append(index)
    train_pairs = [
        (group, indices[0], indices[1])
        for group, indices in group_to_train.items()
        if len(indices) >= 2
    ]
    if not train_pairs:
        raise RuntimeError("Metric training needs product groups with multiple views")

    dimension = int(embeddings.shape[1])
    weights = torch.zeros((dimension, dimension), dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=0.01)
    generator = np.random.default_rng(1729)
    batch_pairs = 32
    history: list[dict[str, float]] = []

    for epoch in range(max(1, epochs)):
        order = generator.permutation(len(train_pairs))
        losses: list[float] = []
        for start in range(0, len(order), batch_pairs):
            selected = order[start : start + batch_pairs]
            anchors: list[int] = []
            positives: list[int] = []
            labels: list[int] = []
            for label, group in enumerate(selected):
                _group, first, second = train_pairs[int(group)]
                anchors.append(first)
                positives.append(second)
                labels.append(label)
            batch = torch.from_numpy(
                np.stack([embeddings[index] for index in anchors + positives])
            )
            batch_labels = torch.tensor(labels + labels, dtype=torch.long)
            projected = batch + 0.25 * (batch @ weights.T)
            loss = supervised_contrastive_loss(projected, batch_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(
            {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 6)}
        )

    projection = MetricProjection(
        weights=weights.detach().cpu().numpy().astype(np.float32),
        alpha=0.25,
    )
    validation_indices = indices_by_split["validation"]
    test_indices = indices_by_split["test"]
    validation_records = [records[index] for index in validation_indices]
    test_records = [records[index] for index in test_indices]
    baseline_validation = _retrieval_metrics(
        embeddings[validation_indices], validation_records
    )
    projected_validation = _retrieval_metrics(
        projection.transform(embeddings[validation_indices]), validation_records
    )
    baseline_test = _retrieval_metrics(embeddings[test_indices], test_records)
    projected_test = _retrieval_metrics(
        projection.transform(embeddings[test_indices]), test_records
    )
    improved = bool(
        projected_validation["top1_accuracy"]
        > baseline_validation["top1_accuracy"]
        and projected_validation["mean_reciprocal_rank"]
        >= baseline_validation["mean_reciprocal_rank"]
    )
    projection.metadata = {
        "schema_version": "pill-metric-v1",
        "source": "resnet18_reference_view_pairs",
        "split_seed": seed,
        "group_split_counts": split_counts(assignment),
        "validation": {
            "baseline": baseline_validation,
            "projected": projected_validation,
        },
        "test": {
            "baseline": baseline_test,
            "projected": projected_test,
        },
        "activation": {
            "validation_improved": improved,
            "policy": (
                "Activate only when held-out validation top-1 improves and MRR "
                "does not regress. Gallery-only MRR gains are insufficient."
            ),
        },
        "epochs": int(epochs),
        "final_loss": history[-1]["loss"] if history else None,
    }
    projection.save(output_path)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
        "model_path": str(Path(output_path).resolve()),
        "model_saved": True,
        "activation_recommended": improved,
        "split_seed": seed,
        "group_split_counts": split_counts(assignment),
        "training_pairs": len(train_pairs),
        "validation": {
            "baseline": baseline_validation,
            "projected": projected_validation,
        },
        "test": {
            "baseline": baseline_test,
            "projected": projected_test,
        },
        "history": history,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "disclaimer": (
            "Gallery-view retrieval metrics are not real-world pill-identification "
            "accuracy or medical probabilities."
        ),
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
    parser.add_argument("--output", type=Path, default=METRIC_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=Path("metric_training_report.json"))
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    report = train(
        embeddings_path=args.embeddings,
        db_path=args.db,
        output_path=args.output,
        report_path=args.report,
        epochs=max(1, args.epochs),
    )
    print(json.dumps({
        "status": report["status"],
        "activation_recommended": report["activation_recommended"],
        "validation": report["validation"],
        "test": report["test"],
        "model_path": report["model_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
