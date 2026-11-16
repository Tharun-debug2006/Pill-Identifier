"""Deterministic, group-disjoint dataset splits.

A group is a physical product identity (``NDC11 + Part`` in the current
metadata).  The same group must never appear in two calibration/evaluation
splits.  Hash-based assignment is stable across processes and platforms.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "DEFAULT_SPLIT_SEED",
    "assign_group_split",
    "assign_group_splits",
    "split_counts",
]

DEFAULT_SPLIT_SEED = "pill-identifier-split-v1"
_SPLIT_NAMES = ("train", "validation", "test")


def _bucket(group: str, seed: str = DEFAULT_SPLIT_SEED) -> float:
    payload = f"{seed}:{group}".encode("utf-8", errors="replace")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_group_split(
    group: str,
    *,
    seed: str = DEFAULT_SPLIT_SEED,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> str:
    """Assign one non-empty group to train, validation, or test."""
    if not str(group).strip():
        raise ValueError("A split group key cannot be empty")
    if not (0.0 < train_ratio < 1.0 and 0.0 <= validation_ratio < 1.0):
        raise ValueError("Split ratios must be valid and leave room for test")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("Train and validation ratios must leave a test split")
    value = _bucket(str(group), seed)
    if value < train_ratio:
        return "train"
    if value < train_ratio + validation_ratio:
        return "validation"
    return "test"


def assign_group_splits(
    groups: Iterable[str],
    *,
    seed: str = DEFAULT_SPLIT_SEED,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> dict[str, str]:
    """Return a deterministic group -> split mapping with unique assignments."""
    mapping: dict[str, str] = {}
    for group in groups:
        key = str(group).strip()
        if not key or key in mapping:
            continue
        mapping[key] = assign_group_split(
            key,
            seed=seed,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
        )
    return mapping


def split_counts(mapping: Mapping[str, Any]) -> dict[str, int]:
    """Count groups in each split."""
    counts = {name: 0 for name in _SPLIT_NAMES}
    for value in mapping.values():
        name = str(value)
        if name in counts:
            counts[name] += 1
    return counts
