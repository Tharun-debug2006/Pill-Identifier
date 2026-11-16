"""FastAPI server for the Pill Identifier.

Endpoints
---------
POST /api/v1/identify          upload a pill photo -> top-k visual matches
GET  /api/v1/history           last N search queries
GET  /api/v1/health            gallery/model status
GET  /api/v1/reference-image/{embedding_index}
GET  /                         minimal offline web UI
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

import src.db as db
from src.config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_TOP_K,
    DEVICE,
    DISCLAIMER,
    HISTORY_DEFAULT_LIMIT,
    MAX_TOP_K,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    OCR_ENABLED,
    STATIC_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    TIER_MATCH_LABEL,
)
from src.matcher import MatcherError, PillMatcher
from src.pill_pipeline import analyze_pill, warm_up

logger = logging.getLogger(__name__)


def _with_disclaimer(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach the mandatory safety disclaimer to every JSON payload."""
    payload["disclaimer"] = DISCLAIMER
    return payload


def _attach_image_urls(match: dict[str, Any], top_k: int) -> dict[str, Any]:
    """Attach API thumbnail URLs and keep one entry per pill group."""
    match = dict(match)
    match["image_url"] = f"/api/v1/reference-image/{match['embedding_index']}"
    views = match.get("views") or [
        {
            "embedding_index": match["embedding_index"],
            "image_path": match.get("image_path", ""),
            "image_view": match.get("image_view", ""),
            "visual_score": match.get("visual_score"),
            "imprint": match.get("imprint", ""),
            "reference_imprint": match.get("imprint_reference", ""),
        }
    ]
    for view in views:
        view["image_url"] = f"/api/v1/reference-image/{view['embedding_index']}"
    match["views"] = views[: max(1, top_k)]
    return match


def _unique_matches(
    matches: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    """Collapse sibling reference views into one result per pill group."""
    unique: list[dict[str, Any]] = []
    by_group: dict[str, dict[str, Any]] = {}
    for match in matches:
        key = str(
            match.get("group_key")
            or match.get("ndc11")
            or match.get("ndc")
            or match.get("pill_name")
        )
        if key in by_group:
            by_group[key].setdefault("views", []).append(
                {
                    "embedding_index": match["embedding_index"],
                    "image_path": match.get("image_path", ""),
                    "image_view": match.get("image_view", ""),
                    "visual_score": match.get("visual_score"),
                    "imprint": match.get("imprint", ""),
                    "reference_imprint": match.get("imprint_reference", ""),
                }
            )
            continue
        entry = dict(match)
        entry["views"] = [
            {
                "embedding_index": match["embedding_index"],
                "image_path": match.get("image_path", ""),
                "image_view": match.get("image_view", ""),
                "visual_score": match.get("visual_score"),
                "imprint": match.get("imprint", ""),
                "reference_imprint": match.get("imprint_reference", ""),
            }
        ]
        by_group[key] = entry
        unique.append(entry)
        if len(unique) >= top_k:
            break
    for rank, match in enumerate(unique, start=1):
        match["rank"] = rank
    return unique


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logging.basicConfig(
        level=os.getenv("PILL_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    db.init_db(DB_PATH)
    app.state.matcher = None
    app.state.startup_error = None
    app.state.warmup = {}
    try:
        app.state.matcher = await run_in_threadpool(PillMatcher)
        logger.info(
            "Gallery loaded: %s images, %s classes",
            app.state.matcher.stats()["gallery_images"],
            app.state.matcher.stats()["gallery_classes"],
        )
        # Load ResNet-18 and EasyOCR before accepting traffic so the first
        # request is not charged for one-time model initialization.
        app.state.warmup = await run_in_threadpool(warm_up, OCR_ENABLED)
        logger.info("Model warm-up: %s", app.state.warmup)
    except (MatcherError, FileNotFoundError, OSError) as exc:
        app.state.startup_error = str(exc)
        logger.warning("Gallery not available at startup: %s", exc)
    except Exception as exc:  # pragma: no cover - defensive
        app.state.startup_error = str(exc)
        logger.exception("Unexpected startup failure: %s", exc)
    yield
    app.state.matcher = None


app = FastAPI(
    title="Pill Identifier API",
    version="1.0.0",
    description=(
        "Offline CPU pill image recognition and similarity matching (ResNet-18 + "
        "EasyOCR + SQLite). Educational/research use only."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def safety_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Add the safety disclaimer as a header to *every* HTTP response."""
    response = await call_next(request)
    response.headers["X-Pill-Disclaimer"] = DISCLAIMER
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def _get_matcher(request: Request) -> PillMatcher:
    matcher = getattr(request.app.state, "matcher", None)
    if matcher is None:
        detail = getattr(request.app.state, "startup_error", None) or (
            "Gallery is not loaded. Run `python dataset_indexer.py` and restart the API."
        )
        raise HTTPException(status_code=503, detail=detail)
    return matcher


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=_with_disclaimer(
            {"error": str(exc.detail), "status_code": exc.status_code}
        ),
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    message = first.get("msg", "Invalid request")
    return JSONResponse(
        status_code=422,
        content=_with_disclaimer({"error": message, "status_code": 422}),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse(
        status_code=500,
        content=_with_disclaimer(
            {"error": "Internal processing error. Please try another image."}
        ),
    )


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.post("/api/v1/identify")
async def identify(
    request: Request,
    file: UploadFile = File(..., description="Pill photo (JPG/PNG/WEBP/TIFF/CR2)"),
    top_k: int = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K),
    include_ocr: bool = Query(True, description="Run EasyOCR imprint extraction"),
) -> dict[str, Any]:
    """Identify a pill from an uploaded image and return the top-k matches."""
    matcher = _get_matcher(request)

    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported image type '{suffix}'. "
                f"Allowed: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}"
            ),
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit.",
        )

    run_ocr = bool(include_ocr and OCR_ENABLED)
    started = time.perf_counter()
    try:
        analysis = await run_in_threadpool(
            analyze_pill, payload, run_ocr=run_ocr
        )
        diagnostics = await run_in_threadpool(
            matcher.diagnose, analysis, top_k
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"Could not process image: {exc}"
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Identification failed for %s: %s", filename, exc)
        raise HTTPException(
            status_code=500,
            detail="Pill analysis failed. Try a clearer photo of a single pill.",
        ) from exc
    latency_ms = (time.perf_counter() - started) * 1000.0

    matches = [
        _attach_image_urls(match, top_k)
        for match in _unique_matches(diagnostics["matches"], top_k)
    ]
    rejected = [
        _attach_image_urls(match, top_k)
        for match in diagnostics.get("rejected_candidates", [])
    ]

    top_match = matches[0]["pill_name"] if matches else ""
    # A row is only claimable as an identification when the calibrated hard
    # gates passed as well; otherwise it stays reference-only.
    can_claim = (
        bool(matches)
        and matches[0].get("evidence_status") == "candidate"
        and diagnostics.get("tier") == TIER_MATCH_LABEL
    )
    top_score = float(matches[0]["score"]) if matches else None
    try:
        await run_in_threadpool(
            db.log_search,
            query_filename=filename,
            query_ocr=analysis.imprint,
            query_ocr_confidence=analysis.imprint_confidence,
            query_color=analysis.color,
            query_shape=analysis.shape,
            top_match=top_match if can_claim else "",
            top_score=top_score,
            match_status=diagnostics.get("match_status", ""),
            latency_ms=latency_ms,
        )
    except Exception as exc:  # logging must never break identification
        logger.warning("Could not write search history: %s", exc)

    stats = matcher.stats()
    return _with_disclaimer(
        {
            "status": "ok",
            "match_status": diagnostics.get("match_status", "no_match"),
            "reason": diagnostics.get("reason", ""),
            "uncertainty": diagnostics.get("uncertainty", {}),
            "missing_information": diagnostics.get("missing_information", []),
            "imprint_reliable": diagnostics.get("imprint_reliable"),
            "tier": diagnostics.get("tier"),
            "tier_key": diagnostics.get("tier_key"),
            "calibrated_score": diagnostics.get("calibrated_score"),
            "reason_codes": diagnostics.get("reason_codes", []),
            "tier_reason_codes": diagnostics.get("tier_reason_codes", []),
            "evidence": diagnostics.get("evidence", {}),
            "gates_passed": diagnostics.get("gates_passed", {}),
            "segmentation": diagnostics.get("segmentation", {}),
            "calibration": diagnostics.get("calibration", {}),
            "query": {
                "filename": filename,
                **analysis.to_dict(),
            },
            "matches": matches,
            "rejected_candidates": rejected,
            "counts": diagnostics.get("counts", {}),
            "match_count": len(matches),
            "top_k": top_k,
            "ocr_enabled": run_ocr,
            "latency_ms": round(latency_ms, 2),
            "model": {
                "name": stats.get("model"),
                "device": DEVICE,
                "embedding_dim": stats.get("embedding_dim"),
                "gallery_images": stats.get("gallery_images"),
                "gallery_classes": stats.get("gallery_classes"),
                "imprint_coverage": stats.get("imprint_coverage"),
            },
            "scoring": {
                "base_weights": stats.get("base_weights"),
                "policy": stats.get("scoring_policy"),
                "note": (
                    "A trained calibrated evidence score controls ranking; it "
                    "is not a medical probability and cannot verify chemical "
                    "composition. Missing or contradictory evidence is reported "
                    "and cannot be promoted by visual similarity alone."
                ),
            },
        }
    )


@app.get("/api/v1/history")
async def history(
    limit: int = Query(
        HISTORY_DEFAULT_LIMIT, ge=1, le=50, description="Number of recent searches"
    )
) -> dict[str, Any]:
    """Return the most recent search queries, newest first."""
    rows = await run_in_threadpool(db.get_search_history, limit)
    return _with_disclaimer(
        {
            "status": "ok",
            "count": len(rows),
            "limit": limit,
            "history": rows,
        }
    )


@app.get("/api/v1/health")
async def health(request: Request) -> dict[str, Any]:
    """Report gallery, model and database status."""
    matcher = getattr(request.app.state, "matcher", None)
    stats = matcher.stats() if matcher is not None else None
    db_stats = await run_in_threadpool(db.database_stats, DB_PATH)
    return _with_disclaimer(
        {
            "status": "ok" if matcher is not None else "degraded",
            "device": DEVICE,
            "ocr_enabled": OCR_ENABLED,
            "gallery": stats,
            "database": db_stats,
            "warmup": getattr(request.app.state, "warmup", {}),
            "startup_error": getattr(request.app.state, "startup_error", None),
        }
    )


@app.get("/api/v1/reference-image/{embedding_index}")
async def reference_image(embedding_index: int) -> FileResponse:
    """Serve a gallery reference image for the UI (no user-controlled paths)."""
    row = await run_in_threadpool(db.get_reference_row, embedding_index)
    if row is None:
        raise HTTPException(status_code=404, detail="Reference image not found.")
    path = Path(row["image_path"]).resolve()
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Reference image file is missing.")

    # Paths come from the indexer's database, never from the request. Still,
    # verify the file lives under the dataset root recorded at build time.
    metadata = await run_in_threadpool(db.get_gallery_metadata, DB_PATH)
    data_root = Path(metadata.get("data_dir", str(DATA_DIR))).resolve()
    if not path.is_relative_to(data_root):
        raise HTTPException(
            status_code=403, detail="Reference image is outside the dataset root."
        )
    media_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(path, media_type=media_type)


# ---------------------------------------------------------------------------
# Static UI
# ---------------------------------------------------------------------------
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_model=None)
async def index() -> FileResponse | JSONResponse:
    """Serve the offline single-page UI, or API discovery JSON if absent."""
    index_file = STATIC_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file, media_type="text/html")
    return JSONResponse(
        _with_disclaimer(
            {
                "name": "Pill Identifier API",
                "docs": "/docs",
                "identify": "POST /api/v1/identify",
                "history": "GET /api/v1/history",
                "health": "GET /api/v1/health",
            }
        )
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("PILL_HOST", "127.0.0.1"),
        port=int(os.getenv("PILL_PORT", "8000")),
        log_level=os.getenv("PILL_LOG_LEVEL", "info").lower(),
    )
