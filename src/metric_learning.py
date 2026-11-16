"""Lightweight metric-learning projection for pill visual embeddings.

The gallery backbone remains a frozen ResNet-18 for CPU efficiency.  A small
residual projection is trained with a supervised-contrastive objective so the
two reference views of one product become close while different products are
separated.  The checkpoint is JSON and is activated only when held-out,
product-group-disjoint validation improves retrieval.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional

__all__ = [
    "MetricProjection",
    "supervised_contrastive_loss",
]


@dataclass
class MetricProjection:
    """Residual linear projection applied to L2-normalized backbone vectors."""

    weights: np.ndarray
    alpha: float = 0.25
    metadata: dict[str, Any] | None = None

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        values = np.asarray(embeddings, dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"Metric projection expects {self.weights.shape[0]} dimensions, "
                f"got {values.shape[1]}"
            )
        projected = values + self.alpha * (values @ self.weights.T)
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        projected = projected / np.maximum(norms, 1e-12)
        return projected.astype(np.float32)

    def save(self, path: Path | str) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "pill-metric-v1",
            "weights": self.weights.tolist(),
            "alpha": float(self.alpha),
            "metadata": self.metadata or {},
        }
        destination.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "MetricProjection | None":
        source = Path(path)
        if not source.is_file():
            return None
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
            if payload.get("schema_version") != "pill-metric-v1":
                return None
            weights = np.asarray(payload["weights"], dtype=np.float32)
            if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
                return None
            if not np.all(np.isfinite(weights)):
                return None
            return cls(
                weights=weights,
                alpha=float(payload.get("alpha", 0.25)),
                metadata=dict(payload.get("metadata") or {}),
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.12,
) -> torch.Tensor:
    """Supervised contrastive loss over a batch containing positive pairs."""
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("Expected embeddings [batch, dim] and labels [batch]")
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("Embedding and label batch sizes differ")
    normalized = functional.normalize(embeddings, dim=1)
    logits = normalized @ normalized.T / max(float(temperature), 1e-4)
    logits = logits - logits.max(dim=1, keepdim=True).values
    log_probabilities = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    positive_mask = labels[:, None].eq(labels[None, :])
    positive_mask.fill_diagonal_(False)
    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0
    if not torch.any(valid):
        return embeddings.sum() * 0.0
    mean_log_probability = (
        (positive_mask * log_probabilities).sum(dim=1)[valid]
        / positive_count[valid]
    )
    return -mean_log_probability.mean()
