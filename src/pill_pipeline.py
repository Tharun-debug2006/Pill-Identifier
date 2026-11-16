"""Image preprocessing, colour/shape analysis, ResNet-18 embeddings and OCR.

The module is deliberately import-safe: heavy models are loaded lazily and all
inference paths degrade gracefully (empty OCR text, fallback crop) instead of
crashing the API on a difficult photo.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from src.config import (
    ALPHA_MIN_TRANSPARENT_RATIO,
    BATCH_SIZE,
    CROP_MARGIN_PX,
    DEVICE,
    EMBEDDING_DIM,
    IMAGE_SIZE,
    MAX_INPUT_DIMENSION,
    MAX_SEGMENT_AREA_RATIO,
    MIN_SEGMENT_AREA_RATIO,
    OCR_CANVAS_SIZE,
    OCR_ENABLED,
    OCR_LANGUAGES,
    OCR_MAG_RATIO,
    OCR_MAX_DIMENSION,
    OCR_MAX_VARIANTS,
    OCR_MIN_CONFIDENCE,
    OCR_ROTATION_INFO,
    OCR_RELIABLE_CONFIDENCE,
    IMPRINT_MIN_RELIABLE_TOKEN_CHARS,
    PANEL_REFINE_MAX_ASPECT,
    PANEL_REFINE_MIN_AREA_RATIO,
    PANEL_REFINE_MIN_BLOB_AREA_RATIO,
    PANEL_REFINE_MIN_CONTRAST,
    PANEL_REFINE_MIN_EXTENT,
    SEGMENT_ASPECT_SOFT_LIMIT,
    SEGMENT_BORDER_PENALTY,
    TORCH_NUM_THREADS,
)
from src.imprint_utils import canonical_imprint, normalize_imprint
from src.visual_normalization import prepare_visual_image

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_MODEL_INIT_LOCK = threading.Lock()
_EXTRACTOR: "FeatureExtractor | None" = None

_OCR_INIT_LOCK = threading.Lock()
_OCR_LOCK = threading.Lock()
_OCR_READER: Any = None
_OCR_FAILED = False


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------
def _pil_to_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL mode to RGB, compositing transparency onto white."""
    if image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def load_image_bgr(image_input: str | Path | bytes | bytearray | Image.Image | np.ndarray) -> np.ndarray:
    """Load any supported image source as a BGR ``uint8`` numpy array.

    Accepts a path, raw bytes (e.g. FastAPI upload), a PIL image or an existing
    numpy array.  EXIF orientation is respected, transparency is composited on
    white, and huge consumer photos are downscaled to keep CPU latency low.
    """
    try:
        if isinstance(image_input, np.ndarray):
            array = image_input
            if array.ndim == 2:
                array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
            elif array.ndim == 3 and array.shape[2] == 4:
                array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
            elif array.ndim != 3 or array.shape[2] != 3:
                raise ValueError(f"Unsupported numpy image shape: {array.shape}")
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            return array.copy()

        if isinstance(image_input, Image.Image):
            image = image_input
        elif isinstance(image_input, (bytes, bytearray)):
            image = Image.open(io.BytesIO(bytes(image_input)))
        else:
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(f"Image not found: {path}")
            image = Image.open(path)

        image = ImageOps.exif_transpose(image)
        image = _pil_to_rgb(image)
        if max(image.size) > MAX_INPUT_DIMENSION:
            image.thumbnail(
                (MAX_INPUT_DIMENSION, MAX_INPUT_DIMENSION), Image.Resampling.LANCZOS
            )
        array = np.asarray(image, dtype=np.uint8)
        if array.size == 0 or min(array.shape[:2]) < 2:
            raise ValueError("Image is empty or too small")
        return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Could not read image: {exc}") from exc


# ---------------------------------------------------------------------------
# Preprocessing / segmentation
# ---------------------------------------------------------------------------
@dataclass
class PreprocessResult:
    """Output of :func:`preprocess_and_crop`."""

    cropped: np.ndarray
    mask: np.ndarray
    shape: str
    aspect_ratio: float
    circularity: float
    extent: float
    bbox: tuple[int, int, int, int]
    segmentation: str
    success: bool
    original_width: int
    original_height: int
    segmentation_status: str = "ok"
    segmentation_reason_codes: list[str] = field(default_factory=list)
    candidate_count: int = 0
    selected_area_ratio: float = 0.0
    shape_features: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "circularity": round(float(self.circularity), 4),
            "extent": round(float(self.extent), 4),
            "bbox": list(self.bbox),
            "segmentation": self.segmentation,
            "segmentation_success": self.success,
            "segmentation_status": self.segmentation_status,
            "segmentation_reason_codes": list(self.segmentation_reason_codes),
            "candidate_count": int(self.candidate_count),
            "selected_area_ratio": round(float(self.selected_area_ratio), 6),
            "shape_features": dict(self.shape_features),
            "original_size": [self.original_width, self.original_height],
            "cropped_size": [int(self.cropped.shape[1]), int(self.cropped.shape[0])],
        }


def _border_foreground_fraction(mask: np.ndarray, border_ratio: float = 0.05) -> float:
    height, width = mask.shape
    thickness = max(1, int(min(height, width) * border_ratio))
    border = np.concatenate(
        [
            mask[:thickness, :].ravel(),
            mask[-thickness:, :].ravel(),
            mask[:, :thickness].ravel(),
            mask[:, -thickness:].ravel(),
        ]
    )
    return float(np.count_nonzero(border) / max(1, border.size))


def classify_shape(aspect_ratio: float, circularity: float, extent: float) -> str:
    """Classify a pill silhouette from simple geometric descriptors."""
    if not np.isfinite(aspect_ratio) or aspect_ratio <= 0:
        return "Unknown"

    # A rectangular tablet has a nearly full bounding-box extent (~1.0). A
    # capsule has semicircular ends, so its extent stays below ~0.95 even when
    # it is very elongated. An ellipse has extent ~0.785.
    if extent >= 0.96 and aspect_ratio < 1.18:
        return "Square"
    if extent >= 0.96 and aspect_ratio >= 1.18:
        return "Rectangle"
    if aspect_ratio >= 1.45 and circularity >= 0.60 and extent >= 0.82:
        return "Capsule"
    if aspect_ratio >= 1.18:
        return "Oval"
    if circularity >= 0.70:
        return "Round"
    return "Unknown"


def _fallback_crop(
    bgr: np.ndarray,
    *,
    status: str = "no_pill_detected",
    reasons: Sequence[str] | None = None,
    candidate_count: int = 0,
) -> PreprocessResult:
    height, width = bgr.shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    reason_codes = list(reasons or [status])
    return PreprocessResult(
        cropped=bgr.copy(),
        mask=mask,
        shape="Unknown",
        aspect_ratio=max(width, height) / max(1, min(width, height)),
        circularity=0.0,
        extent=1.0,
        bbox=(0, 0, width, height),
        segmentation=f"fallback-full-image ({status})",
        success=False,
        original_width=width,
        original_height=height,
        segmentation_status=status,
        segmentation_reason_codes=reason_codes,
        candidate_count=int(candidate_count),
        selected_area_ratio=0.0,
        shape_features={
            "aspect_ratio": round(max(width, height) / max(1, min(width, height)), 6),
            "circularity": 0.0,
            "extent": 1.0,
            "solidity": 0.0,
        },
    )


@dataclass
class _RegionCandidate:
    """One segmentation hypothesis for the pill silhouette."""

    contour: np.ndarray
    bbox: tuple[int, int, int, int]
    area: float
    area_ratio: float
    aspect_ratio: float
    circularity: float
    extent: float
    score: float
    source: str

    def to_mask(self, width: int, height: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [self.contour], -1, 255, thickness=cv2.FILLED)
        return mask


def _clean_binary(binary: np.ndarray) -> np.ndarray:
    """Remove speckle and close small holes in a foreground mask."""
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)


def _load_alpha_mask(
    image_input: str | Path | bytes | bytearray | Image.Image | np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray | None:
    """Return ``alpha > 128`` at the working resolution, when meaningful.

    C3PI "SEG" PNGs store the pill plus a colour-calibration strip in the alpha
    channel; the strip is wide and touches the frame border, so candidate
    scoring can reject it.  Fully opaque images return ``None``.
    """
    if isinstance(image_input, np.ndarray):
        return None
    try:
        if isinstance(image_input, Image.Image):
            image = image_input
        elif isinstance(image_input, (bytes, bytearray)):
            image = Image.open(io.BytesIO(bytes(image_input)))
        else:
            path = Path(image_input)
            if not path.is_file():
                return None
            image = Image.open(path)
        image = ImageOps.exif_transpose(image)
        if image.mode not in {"RGBA", "LA"} and not (
            image.mode == "P" and "transparency" in image.info
        ):
            return None
        alpha = np.asarray(image.convert("RGBA").getchannel("A"))
    except (OSError, ValueError, SyntaxError):
        return None

    if alpha.size == 0:
        return None
    if float(np.mean(alpha < 32)) < ALPHA_MIN_TRANSPARENT_RATIO:
        return None
    if alpha.shape != (target_height, target_width):
        alpha = cv2.resize(
            alpha, (target_width, target_height), interpolation=cv2.INTER_AREA
        )
    return (alpha > 128).astype(np.uint8) * 255


def _region_candidates(
    binary: np.ndarray,
    frame_width: int,
    frame_height: int,
    source: str,
    min_area_ratio: float = MIN_SEGMENT_AREA_RATIO,
    max_area_ratio: float = MAX_SEGMENT_AREA_RATIO,
) -> list[_RegionCandidate]:
    """Score external contours as pill candidates.

    Besides size and roundness, the score penalises boxes that touch the frame
    border (banners/background), very elongated shapes (calibration strips) and
    regions covering most of the frame (a whole layout panel rather than a pill).
    """
    contours, _hierarchy = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    frame_area = float(frame_width * frame_height)
    candidates: list[_RegionCandidate] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        area_ratio = area / frame_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 8 or h < 8:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue

        circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
        extent = float(area / max(1.0, float(w * h)))
        aspect_ratio = max(w, h) / max(1.0, float(min(w, h)))

        border_length = 0.0
        if x <= 1:
            border_length += h
        if y <= 1:
            border_length += w
        if x + w >= frame_width - 1:
            border_length += h
        if y + h >= frame_height - 1:
            border_length += w
        border_fraction = min(
            1.0, border_length / max(1.0, 2.0 * float(w + h))
        )

        centre_distance = (
            abs((x + w / 2.0) - frame_width / 2.0) / max(1.0, frame_width / 2.0)
            + abs((y + h / 2.0) - frame_height / 2.0)
            / max(1.0, frame_height / 2.0)
        )

        score = area_ratio
        score /= 1.0 + max(0.0, aspect_ratio - SEGMENT_ASPECT_SOFT_LIMIT) ** 1.6
        score /= 1.0 + SEGMENT_BORDER_PENALTY * border_fraction
        score /= 1.0 + max(0.0, area_ratio - 0.55) * 3.0
        if not (0.45 <= extent <= 0.985):
            score *= 0.55
        score /= 1.0 + 0.08 * centre_distance

        candidates.append(
            _RegionCandidate(
                contour=contour,
                bbox=(x, y, w, h),
                area=area,
                area_ratio=area_ratio,
                aspect_ratio=aspect_ratio,
                circularity=circularity,
                extent=extent,
                score=score,
                source=source,
            )
        )

    return candidates


def _bbox_gap(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    """Shortest distance between two axis-aligned bounding boxes."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    dx = max(0, max(bx - (ax + aw), ax - (bx + bw)))
    dy = max(0, max(by - (ay + ah), ay - (by + bh)))
    return float(np.hypot(dx, dy))


def _refine_panel(
    work: np.ndarray,
    panel: _RegionCandidate,
    frame_width: int,
    frame_height: int,
) -> _RegionCandidate | None:
    """Replace a whole layout panel with one compact pill inside it.

    Reference layouts sometimes place several pill views on a lighter background
    panel.  Global Otsu merges the panel and the pills into one blob, so re-run
    thresholding inside the winning box.  A replacement is accepted only when at
    least two separated, pill-like blobs are found; this keeps bicolor capsules
    (whose two halves touch) and ordinary single-pill crops untouched.
    """
    x, y, width, height = panel.bbox
    if width < 24 or height < 24:
        return None
    crop = work[y : y + height, x : x + width]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    try:
        _threshold, inner = cv2.threshold(
            cv2.GaussianBlur(gray, (5, 5), 0),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
    except cv2.error:
        return None
    if _border_foreground_fraction(inner) > 0.35:
        inner = cv2.bitwise_not(inner)
    inner = _clean_binary(inner)

    options = _region_candidates(
        inner,
        width,
        height,
        source=f"{panel.source}-refined",
        min_area_ratio=PANEL_REFINE_MIN_BLOB_AREA_RATIO,
        max_area_ratio=0.75,
    )
    viable: list[_RegionCandidate] = []
    for candidate in options:
        blob = candidate.to_mask(width, height)
        inside_mean = float(cv2.mean(gray, mask=blob)[0])
        ring = cv2.subtract(cv2.dilate(blob, np.ones((17, 17), np.uint8)), blob)
        outside_mean = (
            float(cv2.mean(gray, mask=ring)[0])
            if np.count_nonzero(ring) > 10
            else inside_mean
        )
        if abs(inside_mean - outside_mean) < PANEL_REFINE_MIN_CONTRAST:
            continue
        if (
            candidate.aspect_ratio > 4.0
            or candidate.circularity < 0.30
            or not (0.50 <= candidate.extent <= 0.98)
        ):
            continue
        viable.append(candidate)

    if len(viable) < 2:
        return None

    viable.sort(key=lambda item: item.score, reverse=True)
    best = viable[0]
    min_gap = max(4.0, 0.02 * min(width, height))
    has_sibling = False
    for other in viable[1:]:
        if other.area < 0.45 * best.area:
            continue
        if _bbox_gap(best.bbox, other.bbox) < min_gap:
            continue
        if best.area + other.area > 0.80 * width * height:
            continue
        has_sibling = True
        break
    if not has_sibling:
        return None

    shifted = best.contour + np.array([x, y], dtype=best.contour.dtype)
    bx, by, bw, bh = cv2.boundingRect(shifted)
    return _RegionCandidate(
        contour=shifted,
        bbox=(bx, by, bw, bh),
        area=best.area,
        area_ratio=best.area / float(frame_width * frame_height),
        aspect_ratio=best.aspect_ratio,
        circularity=best.circularity,
        extent=best.extent,
        score=best.score,
        source=best.source,
    )


def _dedupe_regions(candidates: Sequence[_RegionCandidate]) -> list[_RegionCandidate]:
    """Remove duplicate Otsu/alpha hypotheses for the same visible object."""
    ordered = sorted(candidates, key=lambda item: item.score, reverse=True)
    kept: list[_RegionCandidate] = []
    for candidate in ordered:
        duplicate = False
        cx, cy, cw, ch = candidate.bbox
        for previous in kept:
            px, py, pw, ph = previous.bbox
            x_overlap = max(0, min(cx + cw, px + pw) - max(cx, px))
            y_overlap = max(0, min(cy + ch, py + ph) - max(cy, py))
            intersection = float(x_overlap * y_overlap)
            union = float(cw * ch + pw * ph - intersection)
            if union > 0 and intersection / union >= 0.62:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def _regions_are_distinct_pills(candidates: Sequence[_RegionCandidate]) -> bool:
    """Distinguish genuinely different pills from stock multi-view photos.

    Product photographs often show two sides of one tablet as two separated
    contours.  Those are accepted.  Clearly different silhouettes, however,
    are ambiguous evidence and are rejected in strict query mode.
    """
    if len(candidates) < 2:
        return False
    strongest = candidates[: min(4, len(candidates))]
    for index, first in enumerate(strongest):
        first_shape = classify_shape(
            first.aspect_ratio, first.circularity, first.extent
        )
        for second in strongest[index + 1 :]:
            second_shape = classify_shape(
                second.aspect_ratio, second.circularity, second.extent
            )
            aspect_ratio_change = (
                max(first.aspect_ratio, second.aspect_ratio)
                / max(1.0, min(first.aspect_ratio, second.aspect_ratio))
            )
            if (
                first_shape not in {"Unknown", ""}
                and second_shape not in {"Unknown", ""}
                and first_shape != second_shape
                and aspect_ratio_change >= 1.45
            ):
                return True
            if aspect_ratio_change >= 3.0:
                return True
    return False


def preprocess_and_crop(
    image_input: str | Path | bytes | bytearray | Image.Image | np.ndarray,
    margin: int = CROP_MARGIN_PX,
    max_dimension: int = 1280,
    *,
    reference_mode: bool = False,
) -> PreprocessResult:
    """Detect one pill view and return a tightly cropped, cleaned image.

    ``reference_mode=True`` is used only while indexing the curated gallery,
    where layouts may contain several product views.  Uploaded queries use the
    default strict mode and expose explicit rejection states for no pill,
    multiple distinct pills, too-small pills, and too-large/ambiguous regions.
    """
    bgr = load_image_bgr(image_input)
    original_height, original_width = bgr.shape[:2]

    scale = min(1.0, max_dimension / max(original_height, original_width))
    if scale < 1.0:
        work = cv2.resize(
            bgr,
            (max(1, int(original_width * scale)), max(1, int(original_height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = bgr.copy()

    height, width = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    try:
        _threshold, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    except cv2.error:
        return _fallback_crop(
            bgr, status="segmentation_failed", reasons=["segmentation_failed"]
        )

    # Otsu marks the dominant class as white. If the border is mostly that
    # class, invert so the pill (not the background) becomes foreground.
    if _border_foreground_fraction(binary) > 0.35:
        binary = cv2.bitwise_not(binary)
    all_candidates = _region_candidates(
        _clean_binary(binary), width, height, "otsu", min_area_ratio=0.0, max_area_ratio=1.0
    )

    # Transparent PNGs give a clean second hypothesis. The calibration strip in
    # C3PI SEG layouts is rejected by the aspect/border penalties.
    alpha_mask = _load_alpha_mask(image_input, width, height)
    if alpha_mask is not None:
        all_candidates.extend(
            _region_candidates(
                _clean_binary(alpha_mask),
                width,
                height,
                "alpha",
                min_area_ratio=0.0,
                max_area_ratio=1.0,
            )
        )

    all_candidates = _dedupe_regions(all_candidates)
    if not all_candidates:
        return _fallback_crop(bgr, status="no_pill_detected")

    plausible = [
        candidate
        for candidate in all_candidates
        if MIN_SEGMENT_AREA_RATIO <= candidate.area_ratio <= MAX_SEGMENT_AREA_RATIO
        and candidate.aspect_ratio <= 4.0
        and candidate.extent >= 0.30
        and candidate.circularity >= 0.18
    ]
    if not plausible:
        largest = max(candidate.area_ratio for candidate in all_candidates)
        if largest < MIN_SEGMENT_AREA_RATIO:
            return _fallback_crop(
                bgr,
                status="pill_too_small",
                reasons=["pill_too_small"],
                candidate_count=len(all_candidates),
            )
        if largest > MAX_SEGMENT_AREA_RATIO:
            return _fallback_crop(
                bgr,
                status="pill_too_large",
                reasons=["pill_too_large"],
                candidate_count=len(all_candidates),
            )
        return _fallback_crop(bgr, status="no_pill_detected")

    plausible.sort(key=lambda item: item.score, reverse=True)
    selected = plausible[0]
    reason_codes: list[str] = []

    if not reference_mode and len(plausible) > 1:
        if _regions_are_distinct_pills(plausible):
            return _fallback_crop(
                bgr,
                status="multiple_pills_detected",
                reasons=["multiple_pills_detected"],
                candidate_count=len(plausible),
            )
        # Similar contours are treated as multiple product views.  Keep one
        # view for analysis but retain the fact in the structured evidence.
        reason_codes.append("multiple_views_detected")

    if (
        selected.area_ratio >= PANEL_REFINE_MIN_AREA_RATIO
        and selected.extent >= PANEL_REFINE_MIN_EXTENT
        and selected.aspect_ratio < PANEL_REFINE_MAX_ASPECT
    ):
        refined = _refine_panel(work, selected, width, height)
        if refined is not None and refined.area_ratio < selected.area_ratio * 0.75:
            selected = refined
            reason_codes = [
                code for code in reason_codes if code != "multiple_views_detected"
            ]

    if selected.area_ratio < MIN_SEGMENT_AREA_RATIO:
        return _fallback_crop(
            bgr,
            status="pill_too_small",
            reasons=["pill_too_small"],
            candidate_count=len(plausible),
        )
    if selected.area_ratio > MAX_SEGMENT_AREA_RATIO:
        return _fallback_crop(
            bgr,
            status="pill_too_large",
            reasons=["pill_too_large"],
            candidate_count=len(plausible),
        )

    x, y, w, h = selected.bbox

    # Fill interior holes (imprints, highlights) so the mask is a solid pill.
    mask = selected.to_mask(width, height)

    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(width, x + w + margin)
    y1 = min(height, y + h + margin)
    raw_crop = work[y0:y1, x0:x1]
    mask_crop = mask[y0:y1, x0:x1]

    # Feather the silhouette edge and composite onto a neutral white
    # background. This normalises reference images and arbitrary tabletop
    # photos before they enter ImageNet-pretrained features.
    soft_mask = cv2.GaussianBlur(mask_crop, (5, 5), 0).astype(np.float32) / 255.0
    alpha = soft_mask[..., None]
    cropped = (raw_crop.astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(
        np.uint8
    )

    shape = classify_shape(
        selected.aspect_ratio, selected.circularity, selected.extent
    )
    hull = cv2.convexHull(selected.contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(selected.area / hull_area) if hull_area > 0 else 0.0
    shape_features = {
        "aspect_ratio": round(float(selected.aspect_ratio), 6),
        "circularity": round(float(selected.circularity), 6),
        "extent": round(float(selected.extent), 6),
        "solidity": round(solidity, 6),
        "bbox_width": int(w),
        "bbox_height": int(h),
        "label": shape,
    }
    return PreprocessResult(
        cropped=cropped,
        mask=mask_crop,
        shape=shape,
        aspect_ratio=selected.aspect_ratio,
        circularity=selected.circularity,
        extent=selected.extent,
        bbox=(x0, y0, x1 - x0, y1 - y0),
        segmentation=(
            f"{selected.source}-contour ({selected.area_ratio:.1%} of frame)"
        ),
        success=True,
        original_width=original_width,
        original_height=original_height,
        segmentation_status="ok",
        segmentation_reason_codes=reason_codes,
        candidate_count=len(plausible),
        selected_area_ratio=float(selected.area_ratio),
        shape_features=shape_features,
    )


# ---------------------------------------------------------------------------
# Colour classification
# ---------------------------------------------------------------------------
_COLOR_FAMILIES = {
    "White": {"White", "Off-white", "Cream", "Gray"},
    "Gray": {"Gray", "White", "Black"},
    "Black": {"Black", "Gray"},
    "Red": {"Red", "Pink", "Brown"},
    "Pink": {"Pink", "Red", "Purple"},
    "Orange": {"Orange", "Brown", "Yellow"},
    "Yellow": {"Yellow", "Cream", "Orange"},
    "Green": {"Green", "Yellow"},
    "Blue": {"Blue", "Purple"},
    "Purple": {"Purple", "Blue", "Pink"},
    "Brown": {"Brown", "Orange", "Red"},
}


def _bucket_from_hsv(hue: float, saturation: float, value: float) -> str:
    if value < 55:
        return "Black"
    if saturation < 32:
        return "White" if value >= 165 else "Gray"
    if saturation < 62 and value >= 198:
        return "White"
    if value < 135 and hue < 32:
        return "Brown"
    if hue < 10 or hue >= 170:
        if saturation < 115 and value >= 190:
            return "Pink"
        return "Red"
    if hue < 22:
        return "Orange"
    if hue < 35:
        return "Yellow"
    if hue < 85:
        return "Green"
    if hue < 130:
        return "Blue"
    if hue < 160:
        return "Purple"
    return "Pink"


def extract_color_hsv(
    cropped_pill: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Classify the dominant pill colour in HSV space.

    Returns a dictionary with the broad bucket (White, Yellow, Red, Blue, ...),
    median HSV values and the median RGB value.  The optional silhouette mask
    prevents background pixels from dominating the estimate.
    """
    bgr = load_image_bgr(cropped_pill)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    height, width = hsv.shape[:2]

    selection: np.ndarray | None = None
    if mask is not None and mask.shape[:2] == (height, width):
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        if np.count_nonzero(eroded) >= 50:
            selection = eroded > 0

    if selection is None:
        # No silhouette: keep non-background pixels, then fall back to the
        # central 60% ellipse for white-on-white pills.
        non_background = ((hsv[..., 1] > 30) | (hsv[..., 2] < 200)).astype(np.uint8)
        non_background = cv2.morphologyEx(
            non_background, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        count = int(np.count_nonzero(non_background))
        if count >= max(50, int(0.05 * height * width)):
            selection = non_background > 0
        else:
            ellipse = np.zeros((height, width), dtype=np.uint8)
            cv2.ellipse(
                ellipse,
                (width // 2, height // 2),
                (max(1, int(width * 0.30)), max(1, int(height * 0.30))),
                0,
                0,
                360,
                255,
                -1,
            )
            selection = ellipse > 0

    hue = hsv[..., 0][selection].astype(np.float32)
    saturation = hsv[..., 1][selection].astype(np.float32)
    value = hsv[..., 2][selection].astype(np.float32)
    bgr_pixels = bgr[selection].astype(np.float32)
    lab_pixels = lab[selection].astype(np.float32)

    if hue.size == 0:
        return {
            "bucket": "Unknown",
            "hue": 0.0,
            "saturation": 0.0,
            "value": 0.0,
            "rgb": [0, 0, 0],
            "lab": [0.0, 0.0, 0.0],
            "pixel_count": 0,
        }

    # Dominant hue: circular-ish histogram weighted by saturation so pale
    # highlights do not wash out a coloured pill.
    histogram, edges = np.histogram(
        hue, bins=36, range=(0.0, 180.0), weights=np.maximum(saturation, 1.0)
    )
    smoothed = np.convolve(histogram, np.ones(3) / 3.0, mode="same")
    peak_bin = int(np.argmax(smoothed))
    peak_hue = float((edges[peak_bin] + edges[peak_bin + 1]) / 2.0)

    median_saturation = float(np.median(saturation))
    median_value = float(np.median(value))
    median_hue = float(np.median(hue))

    # Use the saturation-weighted peak for colour, but let low-saturation
    # pixels win the white/grey decision.
    if median_saturation < 45 and median_value >= 165:
        bucket = "White"
    else:
        bucket = _bucket_from_hsv(peak_hue, median_saturation, median_value)

    median_bgr = np.median(bgr_pixels, axis=0)
    median_lab = np.median(lab_pixels, axis=0)
    rgb = [int(round(float(channel))) for channel in median_bgr[::-1]]

    return {
        "bucket": bucket,
        "hue": round(peak_hue * 2.0, 1),  # OpenCV hue is 0-180; report degrees
        "median_hue": round(median_hue * 2.0, 1),
        "saturation": round(median_saturation, 1),
        "value": round(median_value, 1),
        "rgb": rgb,
        "lab": [round(float(value), 2) for value in median_lab],
        "pixel_count": int(hue.size),
    }


def color_similarity(query_color: str, reference_color: str) -> float | None:
    """Compare two colour buckets, allowing near-neighbour families."""
    query = (query_color or "").strip().title()
    reference = (reference_color or "").strip().title()
    if not query or not reference or "Unknown" in {query, reference}:
        return None
    if query == reference:
        return 1.0
    if reference in _COLOR_FAMILIES.get(query, set()):
        return 0.75
    return 0.0


def shape_similarity(query_shape: str, reference_shape: str) -> float | None:
    """Compare two shape labels with a small tolerance for round/oval families."""
    query = (query_shape or "").strip().title()
    reference = (reference_shape or "").strip().title()
    if not query or not reference or "Unknown" in {query, reference}:
        return None
    if query == reference:
        return 1.0
    families = {
        "Round": {"Oval"},
        "Oval": {"Round", "Capsule"},
        "Capsule": {"Oval"},
        "Rectangle": {"Square"},
        "Square": {"Rectangle"},
    }
    if reference in families.get(query, set()):
        return 0.6
    return 0.0


# ---------------------------------------------------------------------------
# ResNet-18 feature extractor
# ---------------------------------------------------------------------------
class FeatureExtractor:
    """Lazy feature extractor with a 512-d ImageNet ResNet-18 backbone.

    CUDA is used automatically when ``DEVICE`` is ``cuda``.  If the GPU is
    unavailable or a CUDA operation fails, the extractor falls back to CPU for
    the rest of the process instead of crashing the API.
    """

    def __init__(self, device: str = DEVICE) -> None:
        cpu_count = os.cpu_count() or 1
        torch.set_num_threads(max(1, min(TORCH_NUM_THREADS, cpu_count)))
        requested = torch.device(device)
        self.device = requested
        weights = ResNet18_Weights.IMAGENET1K_V1
        try:
            model = resnet18(weights=weights)
        except Exception as exc:  # network / cache failure
            raise RuntimeError(
                "Unable to load ResNet-18 ImageNet weights. The first run needs "
                "the ~45 MB torchvision checkpoint; check internet access or "
                "pre-populate the torch hub cache."
            ) from exc

        model.fc = nn.Identity()
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        try:
            self.model = model.to(self.device)
        except Exception as exc:  # pragma: no cover - hardware dependent
            logger.warning(
                "Could not move ResNet-18 to %s (%s); falling back to CPU.",
                self.device,
                exc,
            )
            self.device = torch.device("cpu")
            self.model = model.to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )
        self.lock = threading.Lock()

    def _prepared_to_tensor(self, prepared_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(np.asarray(prepared_bgr, dtype=np.uint8), cv2.COLOR_BGR2RGB)
        return self.transform(Image.fromarray(rgb))

    def _to_tensor(self, bgr: np.ndarray) -> torch.Tensor:
        prepared, _details = prepare_visual_image(load_image_bgr(bgr))
        return self._prepared_to_tensor(prepared)

    def embed(
        self, images: Sequence[np.ndarray], batch_size: int = BATCH_SIZE
    ) -> np.ndarray:
        """Return L2-normalized 512-d embeddings for a sequence of BGR images."""
        if not images:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        batch_size = max(1, int(batch_size or BATCH_SIZE))
        outputs: list[np.ndarray] = []
        with self.lock:
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                tensors = torch.stack([self._to_tensor(image) for image in batch])
                try:
                    tensors = tensors.to(self.device)
                    with torch.inference_mode():
                        features = self.model(tensors)
                except Exception as exc:  # pragma: no cover - hardware dependent
                    if self.device.type == "cuda":
                        logger.warning(
                            "CUDA embedding failed (%s); falling back to CPU.", exc
                        )
                        self.device = torch.device("cpu")
                        self.model = self.model.to(self.device)
                        tensors = tensors.to(self.device)
                        with torch.inference_mode():
                            features = self.model(tensors)
                    else:
                        raise
                outputs.append(features.detach().cpu().numpy().astype(np.float32))

        matrix = np.vstack(outputs)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        return matrix.astype(np.float32)

    def embed_one(self, image: np.ndarray) -> np.ndarray:
        """Return one L2-normalized 512-d embedding."""
        vector = self.embed([image], batch_size=1)[0]
        if vector.shape != (EMBEDDING_DIM,):
            raise RuntimeError(
                f"Unexpected embedding shape {vector.shape}; expected ({EMBEDDING_DIM},)"
            )
        return vector

    def embed_prepared(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Embed images already passed through ``prepare_visual_image``."""
        if not images:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        outputs: list[np.ndarray] = []
        with self.lock:
            for start in range(0, len(images), BATCH_SIZE):
                batch = images[start : start + BATCH_SIZE]
                tensors = torch.stack([self._prepared_to_tensor(image) for image in batch])
                tensors = tensors.to(self.device)
                with torch.inference_mode():
                    features = self.model(tensors)
                outputs.append(features.detach().cpu().numpy().astype(np.float32))
        matrix = np.vstack(outputs)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        return matrix.astype(np.float32)


def get_feature_extractor() -> FeatureExtractor:
    """Return the process-wide feature extractor, initializing it once."""
    global _EXTRACTOR
    if _EXTRACTOR is None:
        with _MODEL_INIT_LOCK:
            if _EXTRACTOR is None:
                _EXTRACTOR = FeatureExtractor()
    return _EXTRACTOR


def extract_visual_features(cropped_pill: np.ndarray) -> np.ndarray:
    """Return an L2-normalized 512-d ResNet-18 embedding for one pill crop."""
    return get_feature_extractor().embed_one(cropped_pill)


def extract_visual_features_batch(images: Sequence[np.ndarray]) -> np.ndarray:
    """Return an ``(N, 512)`` matrix of L2-normalized embeddings."""
    return get_feature_extractor().embed(images)


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------
def _get_ocr_reader() -> Any:
    global _OCR_READER, _OCR_FAILED
    if _OCR_FAILED:
        return None
    if _OCR_READER is not None:
        return _OCR_READER
    with _OCR_INIT_LOCK:
        if _OCR_READER is not None:
            return _OCR_READER
        if _OCR_FAILED:
            return None
        try:
            import easyocr  # imported lazily: pulls in a large dependency tree

            cpu_count = os.cpu_count() or 1
            torch.set_num_threads(max(1, min(TORCH_NUM_THREADS, cpu_count)))
            use_gpu = str(DEVICE).lower().startswith("cuda")
            logger.info(
                "Initializing EasyOCR (device=%s, languages=%s)",
                "GPU" if use_gpu else "CPU",
                OCR_LANGUAGES,
            )
            try:
                _OCR_READER = easyocr.Reader(
                    OCR_LANGUAGES, gpu=use_gpu, verbose=False
                )
            except Exception as gpu_exc:
                if not use_gpu:
                    raise
                logger.warning(
                    "EasyOCR GPU initialization failed (%s); retrying on CPU.",
                    gpu_exc,
                )
                _OCR_READER = easyocr.Reader(
                    OCR_LANGUAGES, gpu=False, verbose=False
                )
        except Exception as exc:
            logger.warning("EasyOCR unavailable; OCR will return empty text: %s", exc)
            _OCR_FAILED = True
            _OCR_READER = None
        return _OCR_READER


@dataclass
class OCRResult:
    """Structured OCR output.  The raw text is preserved for auditing."""

    raw_text: str = ""
    normalized: str = ""
    confidence: float | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    tokens: list[dict[str, Any]] = field(default_factory=list)
    quality: float | None = None
    reason_codes: list[str] = field(default_factory=list)
    engine: str = "easyocr"
    variants_tried: int = 0
    context_attempted: bool = False

    def to_dict(self) -> dict[str, Any]:
        reliable_tokens = sum(
            1 for token in self.tokens if bool(token.get("reliable"))
        )
        return {
            "raw_text": self.raw_text,
            "normalized": self.normalized,
            "confidence": (
                round(float(self.confidence), 4)
                if self.confidence is not None
                else None
            ),
            "quality": (
                round(float(self.quality), 4)
                if self.quality is not None
                else None
            ),
            "tokens": self.tokens,
            "token_count": len(self.tokens),
            "reliable_token_count": reliable_tokens,
            "reliable": bool(
                reliable_tokens >= 2
                and all(token.get("reliable") for token in self.tokens)
            ),
            "reason_codes": list(self.reason_codes),
            "candidates": self.candidates,
            "engine": self.engine,
            "variants_tried": self.variants_tried,
            "context_attempted": self.context_attempted,
        }


def _prepare_ocr_image(cropped_pill: np.ndarray) -> np.ndarray:
    """Resize and CLAHE-enhance the pill face for embossed text reading.

    The crop is capped at ``OCR_MAX_DIMENSION`` (384 px by default) because
    EasyOCR's detector cost grows quickly with input width on CPU.  Tiny crops
    are upscaled up to 2x, never above the cap.
    """
    bgr = load_image_bgr(cropped_pill)
    height, width = bgr.shape[:2]
    short_side = min(height, width)
    scale = 2.0 if short_side < 220 else 1.0
    if max(height, width) * scale > OCR_MAX_DIMENSION:
        scale = OCR_MAX_DIMENSION / max(height, width)
    if abs(scale - 1.0) > 0.01:
        bgr = cv2.resize(
            bgr,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.bilateralFilter(enhanced, 5, 40, 40)
    enhanced = cv2.copyMakeBorder(
        enhanced, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255
    )
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _prepare_ocr_variants(cropped_pill: np.ndarray) -> list[np.ndarray]:
    """Return a small set of contrast/sharpness variants for OCR.

    Imprints on white pills are often low-contrast embossing rather than ink.
    CLAHE plus an unsharp mask and an adaptive threshold cover both embossed
    and printed markings without changing the original stored image.
    """
    base = _prepare_ocr_image(cropped_pill)
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    variants: list[np.ndarray] = [base]

    sharpened = cv2.addWeighted(
        gray, 1.6, cv2.GaussianBlur(gray, (0, 0), 3.0), -0.6, 0
    )
    variants.append(cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR))

    try:
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7,
        )
        variants.append(cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR))
    except cv2.error:
        pass

    variants.append(cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2BGR))
    return variants[: max(1, OCR_MAX_VARIANTS)]


def _run_ocr_pass(
    ocr: Any,
    image: np.ndarray,
    min_confidence: float,
    rotation_info: list[int] | None = None,
) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {
        "detail": 1,
        "paragraph": False,
        "decoder": "greedy",
        "batch_size": 1,
        "mag_ratio": OCR_MAG_RATIO,
        "canvas_size": OCR_CANVAS_SIZE,
        "text_threshold": 0.55,
        "low_text": 0.30,
    }
    if rotation_info:
        kwargs["rotation_info"] = rotation_info
    with _OCR_LOCK:
        results = ocr.readtext(image, **kwargs)

    accepted: list[dict[str, Any]] = []
    for item in results:
        if len(item) < 3:
            continue
        bbox, text, confidence = item[0], item[1], item[2]
        if float(confidence) < min_confidence:
            continue
        normalized = normalize_imprint(str(text))
        if not normalized:
            continue
        box = None
        try:
            box = [[float(x), float(y)] for x, y in bbox]
        except (TypeError, ValueError):
            box = None
        quality = 0.0
        try:
            if box:
                points = np.asarray(box, dtype=np.float32)
                x, y, box_width, box_height = cv2.boundingRect(points)
                frame_height, frame_width = image.shape[:2]
                area_fraction = max(
                    0.0,
                    float(box_width * box_height) / float(max(1, frame_width * frame_height)),
                )
                size_quality = min(1.0, 3.0 * float(np.sqrt(area_fraction)))
                gray_crop = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[
                    y : y + box_height, x : x + box_width
                ]
                if gray_crop.size:
                    contrast_quality = min(
                        1.0, float(np.std(gray_crop)) / 45.0
                    )
                    quality = round(0.65 * size_quality + 0.35 * contrast_quality, 4)
        except (TypeError, ValueError, cv2.error):
            quality = 0.0
        accepted.append(
            {
                "raw_text": str(text).strip(),
                "normalized": normalized,
                "canonical": canonical_imprint(normalized),
                "confidence": round(float(confidence), 4),
                "quality": quality,
                "bbox": box,
            }
        )
    return accepted


def _build_token_evidence(
    fragments: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float | None, list[str]]:
    """Build conservative, per-token OCR evidence.

    Fragment confidence is never promoted to whole-imprint confidence with a
    ``max``.  Each token keeps its own confidence and image-quality score; a
    length-one token is explicitly unreliable and cannot confirm an imprint.
    """
    tokens: list[dict[str, Any]] = []
    for fragment in fragments:
        normalized = str(fragment.get("normalized") or "")
        confidence = float(fragment.get("confidence") or 0.0)
        quality = float(fragment.get("quality") or 0.0)
        words = [word for word in normalized.split() if word]
        groups: list[tuple[str, bool]] = []
        if (
            len(words) > 1
            and all(word.isdigit() for word in words)
            and len("".join(words)) >= IMPRINT_MIN_RELIABLE_TOKEN_CHARS
        ):
            # EasyOCR sometimes inserts a space inside a numeric imprint
            # ("25 0").  Joining only an all-numeric fragment repairs OCR word
            # spacing while preserving the raw observation; it never invents a
            # non-numeric character.
            groups.append(("".join(words), True))
        else:
            groups.extend((word, False) for word in words)
        for token_normalized, repaired in groups:
            if not token_normalized:
                continue
            informative_chars = sum(character.isalnum() for character in token_normalized)
            reasons: list[str] = []
            if informative_chars < IMPRINT_MIN_RELIABLE_TOKEN_CHARS:
                reasons.append("token_too_short")
            if confidence < OCR_RELIABLE_CONFIDENCE:
                reasons.append("low_token_confidence")
            if quality < 0.20:
                reasons.append("low_image_quality")
            token_reasons = list(reasons)
            if repaired:
                token_reasons.append("ocr_spacing_repaired")
            tokens.append(
                {
                    "raw": str(fragment.get("raw_text") or token_normalized),
                    "normalized": token_normalized,
                    "canonical": canonical_imprint(token_normalized),
                    "confidence": round(confidence, 4),
                    "quality": round(quality, 4),
                    "informative_characters": int(informative_chars),
                    "reliable": not reasons,
                    "reason_codes": token_reasons,
                    "source": "easyocr",
                }
            )

    # Preserve reading order but remove exact duplicates, keeping the strongest
    # observation of a repeated token.
    unique: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    for token in tokens:
        key = str(token["canonical"])
        if key not in positions:
            positions[key] = len(unique)
            unique.append(token)
            continue
        index = positions[key]
        if float(token["confidence"]) > float(unique[index]["confidence"]):
            unique[index] = token

    reasons: list[str] = []
    if not unique:
        reasons.append("no_imprint_read")
    else:
        reliable_count = sum(1 for token in unique if token["reliable"])
        if len(unique) == 1:
            reasons.append("single_token_only")
        if any("token_too_short" in token["reason_codes"] for token in unique):
            reasons.append("weak_token_present")
        if reliable_count < 2:
            reasons.append("insufficient_reliable_tokens")

    confidences = [float(token["confidence"]) for token in unique]
    qualities = [float(token["quality"]) for token in unique]
    # Geometric mean is conservative: one weak token lowers the aggregate.
    confidence = (
        float(np.exp(np.mean(np.log(np.clip(confidences, 1e-6, 1.0)))))
        if confidences
        else None
    )
    quality = min(qualities) if qualities else None
    return unique, confidence, reasons


def extract_imprint_result(
    cropped_pill: np.ndarray,
    reader: Any | None = None,
    min_confidence: float = OCR_MIN_CONFIDENCE,
    try_orientations: bool = True,
) -> OCRResult:
    """Read embossed/printed markings and return structured OCR evidence.

    Strategy:
    1. CLAHE-enhanced upright pass (fast path used by the API).
    2. If nothing is found, try EasyOCR's 90/180/270 rotation detection and an
       inverted variant.
    3. If still nothing, try sharpened/adaptive-threshold variants.

    The original OCR text, per-fragment confidence and normalized form are all
    preserved.  Failures return an empty result instead of crashing.
    """
    try:
        ocr = reader if reader is not None else _get_ocr_reader()
        if ocr is None:
            return OCRResult(engine="unavailable")
        variants = _prepare_ocr_variants(cropped_pill)
        accepted: list[dict[str, Any]] = []
        tried = 0

        # Fast path: upright, contrast-enhanced crop.
        tried += 1
        accepted = _run_ocr_pass(ocr, variants[0], min_confidence)
        if not accepted and try_orientations:
            # Rotation-aware pass on the upright and inverted images.
            tried += 1
            accepted = _run_ocr_pass(
                ocr,
                variants[0],
                min_confidence,
                rotation_info=list(OCR_ROTATION_INFO),
            )
            if not accepted and len(variants) > 1:
                tried += 1
                accepted = _run_ocr_pass(
                    ocr,
                    variants[-1],
                    min_confidence,
                    rotation_info=list(OCR_ROTATION_INFO),
                )

        # Last resort: sharpened / adaptive-threshold variants.
        if not accepted:
            for variant in variants[1:]:
                tried += 1
                accepted = _run_ocr_pass(ocr, variant, min_confidence)
                if accepted:
                    break

        if not accepted:
            return OCRResult(engine="easyocr", variants_tried=tried)

        # Preserve reading order, then deduplicate normalized duplicates.
        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in accepted:
            key = item["normalized"]
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)

        raw_text = " ".join(item["raw_text"] for item in unique)
        tokens, confidence, reason_codes = _build_token_evidence(unique)
        normalized = normalize_imprint(
            " ".join(str(token["normalized"]) for token in tokens)
        )
        return OCRResult(
            raw_text=raw_text,
            normalized=normalized,
            confidence=confidence,
            candidates=unique,
            tokens=tokens,
            quality=min(
                (float(token["quality"]) for token in tokens), default=None
            ),
            reason_codes=reason_codes,
            engine="easyocr",
            variants_tried=tried,
        )
    except Exception as exc:
        logger.info("OCR failed gracefully: %s", exc)
        return OCRResult(engine="easyocr-error")


def _select_context_ocr_result(primary: OCRResult, context: OCRResult) -> OCRResult:
    """Choose the more complete OCR observation without inflating confidence."""
    def quality_key(result: OCRResult) -> tuple[int, int, float, float]:
        reliable = sum(1 for token in result.tokens if token.get("reliable"))
        return (
            reliable,
            len(result.tokens),
            float(result.confidence or 0.0),
            float(result.quality or 0.0),
        )

    selected = context if quality_key(context) > quality_key(primary) else primary
    selected.context_attempted = True
    return selected


def extract_imprint_text(
    cropped_pill: np.ndarray,
    reader: Any | None = None,
    min_confidence: float = OCR_MIN_CONFIDENCE,
) -> str:
    """Backward-compatible wrapper returning only normalized imprint text."""
    return extract_imprint_result(
        cropped_pill, reader=reader, min_confidence=min_confidence
    ).normalized


def warm_up_ocr() -> bool:
    """Load EasyOCR models and run one tiny inference. Returns success."""
    reader = _get_ocr_reader()
    if reader is None:
        return False
    try:
        blank = np.full((96, 320, 3), 255, dtype=np.uint8)
        extract_imprint_text(blank, reader=reader)
        return True
    except Exception as exc:
        logger.warning("OCR warm-up failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# End-to-end analysis
# ---------------------------------------------------------------------------
@dataclass
class PillAnalysis:
    """All query features extracted from one image."""

    cropped: np.ndarray
    mask: np.ndarray
    shape: str
    color: str
    aspect_ratio: float
    circularity: float
    extent: float
    embedding: np.ndarray
    imprint: str
    segmentation: str
    segmentation_success: bool
    original_size: tuple[int, int]
    timings_ms: dict[str, float] = field(default_factory=dict)
    color_details: dict[str, Any] = field(default_factory=dict)
    imprint_raw: str = ""
    imprint_confidence: float | None = None
    imprint_candidates: list[dict[str, Any]] = field(default_factory=list)
    ocr_engine: str = "easyocr"
    segmentation_status: str = "ok"
    segmentation_reason_codes: list[str] = field(default_factory=list)
    segmentation_candidate_count: int = 0
    segmentation_area_ratio: float = 0.0
    shape_features: dict[str, Any] = field(default_factory=dict)
    visual_normalization: dict[str, Any] = field(default_factory=dict)
    ocr_evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "color": self.color,
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "circularity": round(float(self.circularity), 4),
            "extent": round(float(self.extent), 4),
            "imprint": self.imprint,
            "imprint_raw": self.imprint_raw,
            "imprint_confidence": (
                round(float(self.imprint_confidence), 4)
                if self.imprint_confidence is not None
                else None
            ),
            "imprint_candidates": self.imprint_candidates,
            "ocr_engine": self.ocr_engine,
            "segmentation": self.segmentation,
            "segmentation_success": self.segmentation_success,
            "segmentation_status": self.segmentation_status,
            "segmentation_reason_codes": list(self.segmentation_reason_codes),
            "segmentation_candidate_count": int(self.segmentation_candidate_count),
            "segmentation_area_ratio": round(float(self.segmentation_area_ratio), 6),
            "shape_features": dict(self.shape_features),
            "visual_normalization": dict(self.visual_normalization),
            "ocr_evidence": dict(self.ocr_evidence),
            "original_size": list(self.original_size),
            "embedding_dim": int(self.embedding.shape[0]),
            "embedding_norm": round(float(np.linalg.norm(self.embedding)), 6),
            "color_details": self.color_details,
            "timings_ms": {key: round(value, 2) for key, value in self.timings_ms.items()},
        }


def analyze_pill(
    image_input: str | Path | bytes | bytearray | Image.Image | np.ndarray,
    run_ocr: bool = OCR_ENABLED,
) -> PillAnalysis:
    """Run preprocessing, colour, shape, ResNet-18 and OCR on one image.

    Timing values are recorded per stage for latency reporting.
    """
    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    started = time.perf_counter()
    pre = preprocess_and_crop(image_input)
    timings["preprocess_ms"] = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    color_details = extract_color_hsv(pre.cropped, pre.mask)
    timings["color_ms"] = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    prepared_visual, visual_details = prepare_visual_image(pre.cropped)
    embedding = get_feature_extractor().embed_prepared([prepared_visual])[0]
    timings["embedding_ms"] = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    ocr_result = (
        extract_imprint_result(pre.cropped) if run_ocr else OCRResult(engine="disabled")
    )
    multi_view_context = "multiple_views_detected" in pre.segmentation_reason_codes
    reliable_primary_token = any(
        bool(token.get("reliable")) and len(str(token.get("normalized") or "")) >= 3
        for token in ocr_result.tokens
    )
    if run_ocr and (
        len(ocr_result.candidates) >= 2
        or len(ocr_result.tokens) >= 2
        or (multi_view_context and reliable_primary_token)
    ):
        # A cropped face can split one imprint into several fragments.  A
        # context pass is allowed only when the crop already contains multiple
        # fragments/tokens, or a reliable multi-character token is paired with
        # a detected multi-view product photo.  A lone short/low-confidence read
        # is never "fixed" by guessing from the whole image.
        try:
            context_result = extract_imprint_result(load_image_bgr(image_input))
            ocr_result = _select_context_ocr_result(ocr_result, context_result)
        except Exception as exc:  # context OCR is optional
            logger.info("Context OCR failed gracefully: %s", exc)
            ocr_result.context_attempted = True
    imprint = ocr_result.normalized
    timings["ocr_ms"] = (time.perf_counter() - started) * 1000.0

    timings["total_ms"] = (time.perf_counter() - total_start) * 1000.0
    return PillAnalysis(
        cropped=pre.cropped,
        mask=pre.mask,
        shape=pre.shape,
        color=color_details["bucket"],
        aspect_ratio=pre.aspect_ratio,
        circularity=pre.circularity,
        extent=pre.extent,
        embedding=embedding,
        imprint=imprint,
        segmentation=pre.segmentation,
        segmentation_success=pre.success,
        original_size=(pre.original_width, pre.original_height),
        timings_ms=timings,
        color_details=color_details,
        imprint_raw=ocr_result.raw_text,
        imprint_confidence=ocr_result.confidence,
        imprint_candidates=ocr_result.candidates,
        ocr_engine=ocr_result.engine,
        segmentation_status=pre.segmentation_status,
        segmentation_reason_codes=pre.segmentation_reason_codes,
        segmentation_candidate_count=pre.candidate_count,
        segmentation_area_ratio=pre.selected_area_ratio,
        shape_features=pre.shape_features,
        visual_normalization=visual_details,
        ocr_evidence=ocr_result.to_dict(),
    )


def warm_up(run_ocr: bool = True) -> dict[str, bool]:
    """Load both models before latency measurements."""
    result = {"resnet": False, "ocr": False}
    try:
        dummy = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
        extract_visual_features(dummy)
        result["resnet"] = True
    except Exception as exc:
        logger.warning("ResNet warm-up failed: %s", exc)
    if run_ocr:
        result["ocr"] = warm_up_ocr()
    return result
