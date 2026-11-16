"""Central configuration for the Pill Identifier project.

All paths can be overridden with environment variables so the same code can run
against the bundled C3PI sample, a full C3PI extraction, or the recommended
``datasets/C3PI`` layout created by ``dataset_downloader.py``.

Nothing in this module downloads data.  Large dataset downloads are opt-in and
must be started explicitly with ``python dataset_downloader.py``.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
# When running from src/, the project root is the parent directory.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Recommended official-dataset layout:
#   datasets/C3PI/{sample,reference,training,metadata}/
DATASETS_DIR = Path(
    os.getenv("PILL_DATASETS_DIR", ROOT_DIR / "datasets" / "C3PI")
).resolve()
SAMPLE_DIR = Path(os.getenv("PILL_SAMPLE_DIR", ROOT_DIR / "sampleData")).resolve()
REFERENCE_DIR = Path(os.getenv("PILL_REFERENCE_DIR", DATASETS_DIR / "reference")).resolve()
TRAINING_DIR = Path(os.getenv("PILL_TRAINING_DIR", DATASETS_DIR / "training")).resolve()
METADATA_DIR = Path(os.getenv("PILL_METADATA_DIR", DATASETS_DIR / "metadata")).resolve()
DOWNLOAD_MANIFEST_PATH = Path(
    os.getenv("PILL_DOWNLOAD_MANIFEST", DATASETS_DIR / "download_manifest.json")
).resolve()


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".cr2", ".gif"}


def _has_reference_images(path: Path) -> bool:
    """Return True only when an extracted reference tree contains viewable images."""
    try:
        for item in path.rglob("*"):
            if item.is_file() and item.suffix.lower() in _IMAGE_EXTENSIONS:
                return True
    except OSError:
        return False
    return False
def _default_data_dir() -> Path:
    """Prefer an extracted official reference set, otherwise the sample."""
    explicit = os.getenv("PILL_DATA_DIR")
    if explicit:
        return Path(explicit).resolve()
    # Only switch to the official layout when it actually contains an extracted
    # reference tree.  A leftover ``.part``/archive must not make an unusable or
    # image-less reference directory look ready.
    if REFERENCE_DIR.is_dir() and _has_reference_images(REFERENCE_DIR):
        return DATASETS_DIR
    return SAMPLE_DIR


DATA_DIR = _default_data_dir()
DB_PATH = Path(os.getenv("PILL_DB_PATH", ROOT_DIR / "pills.db")).resolve()
EMBEDDINGS_PATH = Path(
    os.getenv("PILL_EMBEDDINGS_PATH", ROOT_DIR / "gallery_embeddings.npy")
).resolve()
STATIC_DIR = Path(os.getenv("PILL_STATIC_DIR", ROOT_DIR / "static")).resolve()

BACKUP_DIR = Path(os.getenv("PILL_BACKUP_DIR", ROOT_DIR / "backups")).resolve()
EMBEDDINGS_CACHE_DIR = Path(
    os.getenv("PILL_EMBEDDINGS_CACHE_DIR", ROOT_DIR / "embeddings")
).resolve()
EMBEDDING_CACHE_PATH = Path(
    os.getenv("PILL_EMBEDDING_CACHE", EMBEDDINGS_CACHE_DIR / "embedding_cache.npz")
).resolve()
OCR_CACHE_PATH = Path(
    os.getenv("PILL_OCR_CACHE", EMBEDDINGS_CACHE_DIR / "ocr_cache.json")
).resolve()
INDEXING_REPORT_PATH = Path(
    os.getenv("PILL_INDEXING_REPORT", ROOT_DIR / "indexing_report.json")
).resolve()
EVALUATION_REPORT_PATH = Path(
    os.getenv("PILL_EVALUATION_REPORT", ROOT_DIR / "evaluation_report.json")
).resolve()

# ---------------------------------------------------------------------------
# Model / indexing parameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
EMBEDDING_DIM = 512
EMBEDDING_MODEL_NAME = "resnet18-imagenet1k-v1-lab-letterbox-v2"
# Bumping this namespace invalidates embeddings made with an older visual
# preprocessing/model.  The cache key is ``<version>:<content_sha256>``.
VISUAL_EMBEDDING_VERSION = "resnet18-imagenet1k-v1-lab-letterbox-v2"

# No arbitrary class cap.  ``0`` (or a negative value) means "index every
# eligible record".  A positive value is honoured only when the operator asks
# for it, which is useful for smoke tests.
MAX_CLASSES = _env_int("PILL_MAX_CLASSES", 0)

# ``0`` means keep every distinct reference view (for example NLM and RXNAV),
# not every resolution of the same view.  The indexer always keeps the highest
# available resolution for a view.
VIEWS_PER_CLASS = _env_int("PILL_VIEWS_PER_CLASS", 0)

# Images processed per embedding batch.  This keeps image memory bounded on
# the 133k-image training set while using the GPU efficiently.
BATCH_SIZE = max(1, _env_int("PILL_BATCH_SIZE", 16))

# Embeddings and OCR results are cached by file content hash so unchanged files
# are never re-processed during an incremental build.
EMBEDDING_CACHE_ENABLED = os.getenv("PILL_EMBEDDING_CACHE_ENABLED", "1").lower() not in {
    "0",
    "false",
    "no",
}
OCR_CACHE_ENABLED = os.getenv("PILL_OCR_CACHE_ENABLED", "1").lower() not in {
    "0",
    "false",
    "no",
}

# Reference images are OCR'd by default because the official reference metadata
# has no imprint/colour/shape columns.  Disable with PILL_GALLERY_OCR=0 when
# indexing a very large gallery without imprint support.
GALLERY_OCR = os.getenv("PILL_GALLERY_OCR", "1").lower() not in {"0", "false", "no"}


def _cuda_available() -> bool:  # pragma: no cover - tiny helper
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _select_device() -> str:
    requested = os.getenv("PILL_DEVICE", "auto").strip().lower()
    if requested in {"auto", ""}:
        return "cuda" if _cuda_available() else "cpu"
    if requested == "cuda":
        return "cuda" if _cuda_available() else "cpu"
    if requested == "mps":
        try:
            import torch

            return "mps" if torch.backends.mps.is_available() else "cpu"
        except Exception:
            return "cpu"
    return "cpu"


# CUDA is used automatically when available, with a safe CPU fallback.
DEVICE = _select_device()

# ---------------------------------------------------------------------------
# Preprocessing / inference parameters
# ---------------------------------------------------------------------------
MAX_INPUT_DIMENSION = 1600  # downscale huge consumer photos before CV work
CROP_MARGIN_PX = 10
MIN_SEGMENT_AREA_RATIO = 0.002
MAX_SEGMENT_AREA_RATIO = 0.95

# Segmentation candidate scoring. Bounding boxes that touch the frame edge, are
# extremely elongated (calibration strips) or cover most of the frame are
# penalised so the pill silhouette wins over backgrounds and layout banners.
SEGMENT_ASPECT_SOFT_LIMIT = 3.0
SEGMENT_BORDER_PENALTY = 2.5

# Transparent PNGs (C3PI SEG layouts) carry an alpha channel that isolates the
# pill. Only use it when a meaningful part of the image is transparent.
ALPHA_MIN_TRANSPARENT_RATIO = 0.03

# Some reference layouts place several pill views on one background panel. When
# the winning region looks like such a panel, look for separate compact blobs
# inside it and keep one pill instead of the whole panel.
PANEL_REFINE_MIN_AREA_RATIO = 0.22
PANEL_REFINE_MIN_EXTENT = 0.90
PANEL_REFINE_MAX_ASPECT = 2.2
PANEL_REFINE_MIN_BLOB_AREA_RATIO = 0.04
PANEL_REFINE_MIN_CONTRAST = 12.0

# Composite ranking weights.  They are *not* renormalized when a signal is
# missing: a missing imprint contributes zero evidence, which prevents a
# visual-only match from being displayed as a high-confidence identification.
WEIGHT_VISUAL = 0.60
WEIGHT_OCR = 0.25
WEIGHT_SHAPE_COLOR = 0.15
TOTAL_BASE_WEIGHT = WEIGHT_VISUAL + WEIGHT_OCR + WEIGHT_SHAPE_COLOR

# Imprint comparison.  A normalized similarity below the conflict threshold is
# a hard contradiction when both imprints are present; such a candidate is not
# ranked, even if its visual cosine similarity is high.  A shared token does
# not rescue two clearly different imprints.
IMPRINT_CONFLICT_THRESHOLD = _env_float("PILL_IMPRINT_CONFLICT_THRESHOLD", 0.45)
IMPRINT_COMPATIBLE_THRESHOLD = _env_float("PILL_IMPRINT_COMPATIBLE_THRESHOLD", 0.85)

# Guard rails against partial-character "matches".  A one-character imprint
# such as "L" (often a truncated reference OCR result) cannot confirm a longer
# query such as "L484".  Very different lengths are partial evidence at best.
IMPRINT_MIN_INFORMATIVE_CHARS = _env_int("PILL_IMPRINT_MIN_CHARS", 2)
IMPRINT_MIN_LENGTH_RATIO = _env_float("PILL_IMPRINT_MIN_LENGTH_RATIO", 0.60)
IMPRINT_PARTIAL_MAX_SIMILARITY = _env_float(
    "PILL_IMPRINT_PARTIAL_MAX_SIMILARITY", 0.60
)
# When two imprints share no token and are less similar than this, they are a
# contradiction rather than a fuzzy near-match.
IMPRINT_NO_TOKEN_CONFLICT_BELOW = _env_float(
    "PILL_IMPRINT_NO_TOKEN_CONFLICT_BELOW", 0.80
)

# OCR confidence below this value is not allowed to confirm a candidate.  It is
# shown as uncertain evidence instead.  A contradiction still rejects the
# candidate: low confidence must never turn a conflict into a match.
OCR_RELIABLE_CONFIDENCE = _env_float("PILL_OCR_RELIABLE_CONFIDENCE", 0.55)

# Minimum OCR confidence for an imprint read to count as *reliable imprint
# evidence*.  It mirrors OCR_RELIABLE_CONFIDENCE by default, but the two knobs
# stay separate: OCR_RELIABLE_CONFIDENCE guards every OCR-derived signal while
# this one guards the imprint evidence specifically.  When both are set the
# stricter value wins.
IMPRINT_RELIABLE_CONFIDENCE = _env_float("PILL_IMPRINT_RELIABLE_CONFIDENCE", 0.55)

# Evidence thresholds describe *evidence sufficiency*, not a medical
# probability.  They are deliberately coarse and are reported as labels.
VISUAL_MIN_FOR_EVIDENCE = _env_float("PILL_VISUAL_MIN", 0.55)
# A candidate needs visual, imprint and shape/colour evidence.  With the fixed
# weights (0.60 + 0.25 + 0.15) a missing shape/colour signal leaves 0.85
# coverage, so the candidate bar is 0.90: unknown shape/colour cannot be
# reported as a confirmed match.
MIN_COVERAGE_FOR_CANDIDATE = _env_float("PILL_MIN_COVERAGE", 0.90)

# How many rejected (imprint-conflict) candidates to return for transparency.
MAX_REJECTED_CANDIDATES = _env_int("PILL_MAX_REJECTED", 10)

# ---------------------------------------------------------------------------
# Calibrated scoring & tier thresholds
# ---------------------------------------------------------------------------
# Calibrated probability thresholds for tier assignment.
# These replace the old single MIN_COVERAGE_FOR_CANDIDATE gate.
TIER_MATCH_THRESHOLD = _env_float("PILL_TIER_MATCH_THRESHOLD", 0.85)   # "Candidate match with supporting evidence"
TIER_UNCERTAIN_THRESHOLD = _env_float("PILL_TIER_UNCERTAIN_THRESHOLD", 0.50)  # "Uncertain evidence (not confirmed)"
# Below TIER_UNCERTAIN_THRESHOLD -> "No reliable match"

# Hard gate thresholds
SEGMENTATION_MIN_AREA_RATIO = _env_float("PILL_SEG_MIN_AREA", 0.02)
SEGMENTATION_MAX_AREA_RATIO = _env_float("PILL_SEG_MAX_AREA", 0.95)
MARGIN_MIN = _env_float("PILL_MARGIN_MIN", 0.10)  # Top-1 must beat top-2 by this much
MIN_TOKENS_FOR_IMPRINT_EVIDENCE = _env_int("PILL_MIN_TOKENS", 2)  # Single token = weak evidence
# A length-one OCR token is never sufficient imprint evidence, even when a
# reference record happens to contain the same character.
IMPRINT_MIN_RELIABLE_TOKEN_CHARS = _env_int("PILL_MIN_RELIABLE_TOKEN_CHARS", 2)
# The three user-facing tier labels are fixed so API/UI/evaluation cannot drift.
TIER_MATCH_LABEL = "Candidate match with supporting evidence"
TIER_UNCERTAIN_LABEL = "Uncertain evidence (not confirmed)"
TIER_NO_MATCH_LABEL = "No reliable match"
# NOTE: IMPRINT_PARTIAL_MAX_SIMILARITY is defined once above, next to the
# other imprint guard rails (PILL_IMPRINT_PARTIAL_MAX_SIMILARITY).  It used to
# be redefined here under a second, undocumented env var name, which silently
# shadowed the documented setting and made PILL_IMPRINT_PARTIAL_MAX_SIMILARITY
# a no-op.

# Calibration model path.  The artifact is JSON (not executable pickle) and is
# accepted only when its schema, feature names, and finite values validate.
CALIBRATION_MODEL_PATH = Path(
    os.getenv("PILL_CALIBRATION_MODEL", ROOT_DIR / "calibration_model.json")
).resolve()

# Optional learned metric-projection checkpoint.  The checkpoint is activated
# only when its validation report explicitly records an improvement.
METRIC_MODEL_PATH = Path(
    os.getenv("PILL_METRIC_MODEL", ROOT_DIR / "metric_model.json")
).resolve()

# OCR.  EasyOCR's detector is the latency bottleneck on CPU; 384 px keeps a
# warm end-to-end request around 1.5 s on a typical laptop. Raise
# PILL_OCR_MAX_DIMENSION for small imprints at the cost of latency.
OCR_ENABLED = os.getenv("PILL_OCR_ENABLED", "1").lower() not in {"0", "false", "no"}
OCR_MIN_CONFIDENCE = _env_float("PILL_OCR_MIN_CONFIDENCE", 0.25)
OCR_LANGUAGES = ["en"]
OCR_MAX_DIMENSION = _env_int("PILL_OCR_MAX_DIMENSION", 384)
OCR_CANVAS_SIZE = _env_int("PILL_OCR_CANVAS_SIZE", 416)
OCR_MAG_RATIO = _env_float("PILL_OCR_MAG_RATIO", 0.8)
# Extra orientations tried when the first pass finds nothing.  EasyOCR also
# receives these as ``rotation_info`` so it can detect inverted imprints.
OCR_ROTATION_INFO = [90, 180, 270]
OCR_MAX_VARIANTS = max(1, _env_int("PILL_OCR_MAX_VARIANTS", 4))

# More threads is not always faster for the small EasyOCR models. Four is the
# measured sweet spot on a standard laptop CPU.
TORCH_NUM_THREADS = _env_int("PILL_TORCH_THREADS", 4)

# API
MAX_UPLOAD_MB = _env_int("PILL_MAX_UPLOAD_MB", 15)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
DEFAULT_TOP_K = 3
MAX_TOP_K = 10
HISTORY_DEFAULT_LIMIT = 10

# ---------------------------------------------------------------------------
# Safety copy (MANDATORY in every API response)
# ---------------------------------------------------------------------------
DISCLAIMER = (
    "Visual similarity match only for educational/research purposes. "
    "Chemical composition cannot be verified via image. "
    "Requires pharmacist verification."
)

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".cr2",
}

SUPPORTED_METADATA_EXTENSIONS = {".xlsx", ".xls", ".csv", ".tsv", ".tab", ".txt"}
