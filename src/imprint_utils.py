"""Imprint text normalization and OCR-confusion handling.

Two forms are kept deliberately separate:

``normalize_imprint``
    Display/matching form: uppercase, punctuation collapsed to single spaces.
    The original OCR text is never overwritten elsewhere.

``canonical_imprint``
    Comparison form: applies the common OCR confusions O/0, I/1 and S/5 so
    "GG S75" and "GG 575" compare equal, while "L484" and "GG 575" remain a
    clear contradiction.  It is only used for comparison, never for display.
"""

from __future__ import annotations

import re
from functools import lru_cache

# Characters that are commonly confused by OCR on embossed pill imprints.
_OCR_CONFUSIONS = str.maketrans(
    {
        "O": "0",
        "Q": "0",
        "I": "1",
        "L": "1",  # only applied to the canonical comparison form
        "S": "5",
        "B": "8",
        "Z": "2",
    }
)


@lru_cache(maxsize=16384)
def normalize_imprint(text: str) -> str:
    """Normalize OCR/metadata imprint text for display and fuzzy matching."""
    if not text:
        return ""
    upper = str(text).upper().replace("&", " AND ")
    upper = re.sub(r"[^A-Z0-9]+", " ", upper)
    return re.sub(r"\s+", " ", upper).strip()


@lru_cache(maxsize=16384)
def canonical_imprint(text: str) -> str:
    """Return the OCR-confusion-normalized comparison form."""
    normalized = normalize_imprint(text)
    if not normalized:
        return ""
    return re.sub(r"\s+", " ", normalized.translate(_OCR_CONFUSIONS)).strip()


@lru_cache(maxsize=16384)
def imprint_key(text: str) -> str:
    """Compact key for exact canonical comparison (spaces removed)."""
    return canonical_imprint(text).replace(" ", "")


def imprint_tokens(text: str) -> set[str]:
    """Canonical alphanumeric tokens used for contradiction checks."""
    return {token for token in canonical_imprint(text).split() if token}


def shared_imprint_tokens(first: str, second: str) -> set[str]:
    """Return canonical tokens shared by two imprints (length >= 2)."""
    return {
        token
        for token in imprint_tokens(first) & imprint_tokens(second)
        if len(token) >= 2
    }


def normalize_ndc11(value: str) -> str:
    """Return an 11-digit NDC when the input is unambiguously 11 digits.

    NDC values in C3PI are already normalized to 11 digits.  Other formats
    (4-4-2, 5-3-2, 5-4-1) are preserved separately by the caller; this helper
    never invents leading zeros for an ambiguous short value.
    """
    digits = re.sub(r"\D", "", str(value or ""))
    return digits if len(digits) == 11 else ""
