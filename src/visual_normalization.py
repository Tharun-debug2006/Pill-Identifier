"""Deterministic visual normalization for pill images.

The reference gallery and uploaded photos must use the same pipeline.  This
module keeps that pipeline small and auditable:

* CIELAB luminance normalization with bounded chroma changes,
* conservative local specular-glare detection/attenuation,
* aspect-ratio-preserving letterboxing (never a stretched pill), and
* machine-readable normalization metadata for the API/evaluation reports.

OCR intentionally does **not** use this module: LAB/letterbox normalization is
helpful to the visual backbone but can erase shallow embossed characters.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.config import IMAGE_SIZE

__all__ = [
    "detect_glare",
    "letterbox",
    "normalize_cielab",
    "prepare_visual_image",
]


def _finite_percentile(values: np.ndarray, percentile: float) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return float(np.percentile(finite, percentile))


def normalize_cielab(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize illumination in CIELAB while retaining pill chroma.

    The L channel is stretched between robust image percentiles.  The a/b
    channels are only centred/scaled mildly so colour identity is not erased.
    """
    bgr = np.asarray(image, dtype=np.uint8)
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("CIELAB normalization expects a non-empty BGR image")

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lightness = lab[..., 0].astype(np.float32)
    low = _finite_percentile(lightness, 2.0)
    high = _finite_percentile(lightness, 98.0)
    if high - low < 8.0:
        low = max(0.0, low - 4.0)
        high = min(255.0, high + 4.0)
    if high - low < 1.0:
        high = low + 1.0

    normalized_l = np.clip((lightness - low) / (high - low) * 255.0, 0.0, 255.0)
    # Preserve hue while reducing small camera casts.  Ch is deliberately
    # capped so a coloured tablet does not turn into an arbitrary hue.
    chroma_scale = 0.92
    for channel in (1, 2):
        centered = lab[..., channel].astype(np.float32) - 128.0
        lab[..., channel] = np.clip(
            128.0 + centered * chroma_scale, 0.0, 255.0
        ).astype(np.uint8)
    lab[..., 0] = normalized_l.astype(np.uint8)
    normalized = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return normalized, {
        "method": "cielab_robust_luminance_v1",
        "lightness_percentile_low": round(low, 2),
        "lightness_percentile_high": round(high, 2),
        "chroma_scale": chroma_scale,
    }


def detect_glare(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Return a local specular-glare mask and its ratio.

    A globally bright white tablet is not glare.  Pixels qualify only when
    they are brighter than their local neighbourhood, have very low
    saturation, and sit in the top few percent of luminance.
    """
    bgr = np.asarray(image, dtype=np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lightness = lab[..., 0].astype(np.float32)
    local = cv2.GaussianBlur(lightness, (0, 0), 7.0)
    luminance_cut = max(205.0, _finite_percentile(lightness, 96.0))
    mask = (
        (lightness >= luminance_cut)
        & (lightness - local >= 7.0)
        & (hsv[..., 1] <= 55)
    ).astype(np.uint8) * 255
    # Keep only compact highlights, not entire bright tablet faces.
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    cleaned = np.zeros_like(mask)
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area >= 4:
            cleaned[labels == index] = 255
    ratio = float(np.count_nonzero(cleaned) / max(1, cleaned.size))
    return cleaned, ratio


def letterbox(
    image: np.ndarray,
    size: int = IMAGE_SIZE,
    background: tuple[int, int, int] = (245, 245, 245),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resize into a square canvas without changing the pill aspect ratio."""
    bgr = np.asarray(image, dtype=np.uint8)
    height, width = bgr.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Cannot letterbox an empty image")
    scale = min(float(size) / width, float(size) / height)
    new_width = max(1, min(size, int(round(width * scale))))
    new_height = max(1, min(size, int(round(height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(bgr, (new_width, new_height), interpolation=interpolation)
    canvas = np.full((size, size, 3), background, dtype=np.uint8)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    padding_pixels = int(size * size - new_width * new_height)
    return canvas, {
        "original_size": [int(width), int(height)],
        "resized_size": [int(new_width), int(new_height)],
        "canvas_size": [int(size), int(size)],
        "padding_pixels": padding_pixels,
        "padding_ratio": round(padding_pixels / float(size * size), 6),
        "offset": [int(left), int(top)],
        "aspect_preserved": True,
    }


def prepare_visual_image(
    image: np.ndarray,
    size: int = IMAGE_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the complete deterministic visual preprocessing pipeline."""
    normalized, lab_details = normalize_cielab(image)
    glare_mask, glare_ratio = detect_glare(normalized)
    if glare_ratio > 0.0:
        # Inpainting is used only for small detected highlights.  The original
        # contrast of the tablet body is otherwise left untouched.
        normalized = cv2.inpaint(normalized, glare_mask, 3, cv2.INPAINT_TELEA)
    letterboxed, padding_details = letterbox(normalized, size=size)
    details: dict[str, Any] = {
        **lab_details,
        "glare_ratio": round(glare_ratio, 6),
        "glare_attenuated": glare_ratio > 0.0,
        **padding_details,
        "pipeline_version": "lab-glare-letterbox-v2",
    }
    return letterboxed, details
