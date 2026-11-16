"""Build the reference gallery: ResNet-18 embeddings + SQLite metadata.

The indexer is incremental and safe to re-run:

* no arbitrary class cap (``--max-classes 0`` indexes every eligible pill),
* every distinct reference view is kept at its highest resolution,
* embeddings are cached by image content hash in ``embeddings/embedding_cache.npz``,
* OCR results are cached in the ``ocr_cache`` SQLite table,
* existing ``pills.db`` / ``gallery_embeddings.npy`` are backed up first,
* a complete ``indexing_report.json`` records processed / skipped files.

Only reference images are indexed into the visual gallery.  Consumer/training
images are evaluation data and are never mixed into the gallery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import src.db as db
from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    DB_PATH,
    DEVICE,
    EMBEDDING_CACHE_ENABLED,
    EMBEDDING_CACHE_PATH,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_PATH,
    GALLERY_OCR,
    IMAGE_SIZE,
    INDEXING_REPORT_PATH,
    MAX_CLASSES,
    VIEWS_PER_CLASS,
    VISUAL_EMBEDDING_VERSION,
)
from src.metadata_utils import (
    ReferenceCandidate,
    build_inspection_report,
    count_images,
    find_metadata_file,
    load_catalog_candidates,
    print_inspection_report,
)
from src.pill_pipeline import (
    extract_color_hsv,
    extract_imprint_result,
    extract_visual_features_batch,
    normalize_imprint,
    preprocess_and_crop,
)

logger = logging.getLogger(__name__)

_COLOR_LABELS = {
    "white": "White",
    "off white": "Off-white",
    "offwhite": "Off-white",
    "cream": "Cream",
    "yellow": "Yellow",
    "orange": "Orange",
    "red": "Red",
    "pink": "Pink",
    "blue": "Blue",
    "green": "Green",
    "purple": "Purple",
    "brown": "Brown",
    "gray": "Gray",
    "grey": "Gray",
    "black": "Black",
}

_SHAPE_LABELS = {
    "round": "Round",
    "circle": "Round",
    "circular": "Round",
    "oval": "Oval",
    "ellipse": "Oval",
    "capsule": "Capsule",
    "oblong": "Capsule",
    "rectangle": "Rectangle",
    "rectangular": "Rectangle",
    "square": "Square",
}


def _normalize_color(value: str) -> str:
    lower = (value or "").strip().lower()
    if not lower:
        return ""
    for key, label in _COLOR_LABELS.items():
        if key in lower:
            return label
    return value.strip().title()


def _normalize_shape(value: str) -> str:
    lower = (value or "").strip().lower()
    if not lower:
        return ""
    for key, label in _SHAPE_LABELS.items():
        if key in lower:
            return label
    return value.strip().title()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------------
def load_embedding_cache(path: Path | str = EMBEDDING_CACHE_PATH) -> dict[str, np.ndarray]:
    """Load the content-hash -> embedding cache (empty on any failure)."""
    path = Path(path)
    if not EMBEDDING_CACHE_ENABLED or not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            hashes = data["hashes"]
            embeddings = data["embeddings"]
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Ignoring unreadable embedding cache %s: %s", path, exc)
        return {}

    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        logger.warning("Ignoring embedding cache with unexpected shape %s", embeddings.shape)
        return {}
    cache: dict[str, np.ndarray] = {}
    for index, value in enumerate(hashes):
        cache[str(value)] = np.asarray(embeddings[index], dtype=np.float32)
    return cache


def save_embedding_cache(
    cache: dict[str, np.ndarray], path: Path | str = EMBEDDING_CACHE_PATH
) -> None:
    """Atomically persist the embedding cache."""
    if not EMBEDDING_CACHE_ENABLED:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cache:
        return
    hashes = np.asarray(list(cache.keys()))
    embeddings = np.vstack([cache[key] for key in hashes]).astype(np.float32)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    with temp.open("wb") as handle:
        np.savez(handle, hashes=hashes, embeddings=embeddings)
    os.replace(temp, path)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------
def inspect_workspace(
    data_dir: Path | str = DATA_DIR,
    metadata_path: Path | str | None = None,
    *,
    max_classes: int = MAX_CLASSES,
    views_per_class: int = VIEWS_PER_CLASS,
) -> dict[str, Any]:
    """Inspect the dataset and print the required discovery report."""
    data_dir = Path(data_dir).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    metadata = (
        Path(metadata_path).resolve()
        if metadata_path
        else find_metadata_file(data_dir)
    )
    candidates, column_map, columns, rows, skipped = load_catalog_candidates(
        metadata,
        data_root=data_dir,
        max_classes=max_classes,
        views_per_class=views_per_class,
        record_type="reference",
        kind="reference",
        keep_all_images=False,
    )
    report = build_inspection_report(data_dir, metadata, columns, column_map, rows)
    report["candidate_views"] = len(candidates)
    report["candidate_classes"] = len({candidate.group_key for candidate in candidates})
    report["skipped_metadata_rows"] = len(skipped)
    report["device"] = DEVICE
    report["embedding_model"] = EMBEDDING_MODEL_NAME
    print_inspection_report(report)
    print(f"Resolvable reference views : {len(candidates)}")
    print(f"Distinct reference pills   : {report['candidate_classes']}")
    print(f"Unresolved metadata rows   : {len(skipped)}")
    print(f"Embedding model            : {EMBEDDING_MODEL_NAME} ({EMBEDDING_DIM}-d)")
    print(f"Compute device             : {DEVICE.upper()}")
    print("=" * 76 + "\n")
    return report


def _dedupe_candidates(
    candidates: Iterable[ReferenceCandidate],
) -> list[ReferenceCandidate]:
    seen: set[Path] = set()
    unique: list[ReferenceCandidate] = []
    for candidate in candidates:
        resolved = candidate.image_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(candidate)
    return unique


# ---------------------------------------------------------------------------
# Gallery build
# ---------------------------------------------------------------------------
def build_gallery(
    data_dir: Path | str = DATA_DIR,
    metadata_path: Path | str | None = None,
    max_classes: int = MAX_CLASSES,
    views_per_class: int = VIEWS_PER_CLASS,
    db_path: Path | str = DB_PATH,
    embeddings_path: Path | str = EMBEDDINGS_PATH,
    ocr_imprints: bool = GALLERY_OCR,
    verbose: bool = True,
    print_report: bool = True,
    backup: bool = True,
    incremental: bool = True,
    batch_size: int = BATCH_SIZE,
    report_path: Path | str = INDEXING_REPORT_PATH,
) -> dict[str, Any]:
    """Build ``gallery_embeddings.npy`` and the ``reference_pills`` table.

    ``max_classes <= 0`` and ``views_per_class <= 0`` mean unlimited.  The
    embeddings matrix is written to a temporary file and atomically replaced
    after the database commit, so an interrupted build cannot leave a
    half-written gallery behind.
    """
    data_dir = Path(data_dir).resolve()
    metadata_path = (
        Path(metadata_path).resolve()
        if metadata_path
        else find_metadata_file(data_dir)
    )
    db_path = Path(db_path).resolve()
    embeddings_path = Path(embeddings_path).resolve()
    report_path = Path(report_path).resolve()
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    batch_size = max(1, int(batch_size or BATCH_SIZE))

    started = time.perf_counter()
    candidates, column_map, columns, rows, metadata_skipped = load_catalog_candidates(
        metadata_path,
        data_root=data_dir,
        max_classes=max_classes,
        views_per_class=views_per_class,
        record_type="reference",
        kind="reference",
        keep_all_images=False,
    )
    candidates = _dedupe_candidates(candidates)
    inspection = build_inspection_report(
        data_dir, metadata_path, columns, column_map, rows
    )
    if verbose and print_report:
        print_inspection_report(inspection)

    class_count = len({candidate.group_key for candidate in candidates})
    if verbose:
        print(
            f"Indexing {len(candidates)} reference views across "
            f"{class_count} pills on {DEVICE.upper()}..."
        )

    # Initialise / migrate the database before using the OCR cache.
    db.init_db(db_path)
    embedding_cache = load_embedding_cache(EMBEDDING_CACHE_PATH)

    records: list[dict[str, Any]] = []
    embedding_rows: list[np.ndarray | None] = []
    pending: list[tuple[int, np.ndarray, str]] = []
    skipped: list[dict[str, str]] = list(metadata_skipped)
    seen_hashes: dict[str, str] = {}
    cache_hits = 0
    ocr_cache_hits = 0
    reused_ledger = 0

    with db.connect(db_path) as connection:
        for index, candidate in enumerate(candidates, start=1):
            path = candidate.image_path
            path_text = str(path)
            try:
                stat = path.stat()
                ledger = db.get_dataset_file(connection, path_text)
                if (
                    incremental
                    and ledger
                    and ledger.get("image_hash")
                    and int(ledger.get("size", -1)) == stat.st_size
                    and abs(float(ledger.get("mtime", 0.0)) - stat.st_mtime) < 1e-6
                ):
                    image_hash = str(ledger["image_hash"])
                    reused_ledger += 1
                else:
                    image_hash = _sha256_file(path)
            except OSError as exc:
                skipped.append({"path": path_text, "reason": f"unreadable file: {exc}"})
                db.upsert_dataset_file(
                    connection,
                    path=path_text,
                    record_type="reference",
                    source=candidate.source,
                    group_key=candidate.group_key,
                    status="skipped",
                    reason=f"unreadable file: {exc}",
                )
                continue

            duplicate_of = seen_hashes.get(image_hash)
            if duplicate_of is not None:
                reason = f"duplicate image content (same hash as {duplicate_of})"
                skipped.append({"path": path_text, "reason": reason})
                db.upsert_dataset_file(
                    connection,
                    path=path_text,
                    image_hash=image_hash,
                    size=stat.st_size,
                    mtime=stat.st_mtime,
                    record_type="reference",
                    source=candidate.source,
                    group_key=candidate.group_key,
                    status="skipped",
                    reason=reason,
                )
                continue
            seen_hashes[image_hash] = path_text

            try:
                color = _normalize_color(candidate.color)
                shape = _normalize_shape(candidate.shape)
                imprint = normalize_imprint(candidate.imprint)
                imprint_raw = candidate.imprint
                imprint_confidence: float | None = None
                ocr_engine = "metadata" if imprint else "disabled"

                needs_ocr = ocr_imprints and not imprint
                embedding_cache_key = f"{VISUAL_EMBEDDING_VERSION}:{image_hash}"
                cached_embedding = embedding_cache.get(embedding_cache_key)
                needs_crop = (
                    cached_embedding is None
                    or not color
                    or not shape
                    or needs_ocr
                )

                crop: np.ndarray | None = None
                pre = None
                if needs_crop:
                    pre = preprocess_and_crop(path, reference_mode=True)
                    crop = pre.cropped
                    if not color:
                        color = extract_color_hsv(crop, pre.mask)["bucket"]
                    if not shape:
                        shape = pre.shape

                if needs_ocr and crop is not None:
                    cached_ocr = db.get_ocr_cache(connection, image_hash)
                    if cached_ocr is not None:
                        imprint = normalize_imprint(
                            str(cached_ocr.get("normalized_text", ""))
                        )
                        imprint_raw = str(cached_ocr.get("raw_text", ""))
                        imprint_confidence = cached_ocr.get("confidence")
                        ocr_engine = str(cached_ocr.get("engine") or "easyocr")
                        ocr_cache_hits += 1
                    else:
                        result = extract_imprint_result(crop)
                        imprint = normalize_imprint(result.normalized)
                        imprint_raw = result.raw_text
                        imprint_confidence = result.confidence
                        ocr_engine = result.engine
                        db.upsert_ocr_cache(
                            connection,
                            image_hash=image_hash,
                            raw_text=result.raw_text,
                            normalized_text=result.normalized,
                            confidence=result.confidence,
                            engine=result.engine,
                        )

                record: dict[str, Any] = {
                    "pill_name": candidate.pill_name,
                    "ndc": candidate.ndc,
                    "ndc11": candidate.ndc11,
                    "part": candidate.part,
                    "rxcui": candidate.rxcui,
                    "imprint": imprint,
                    "imprint_raw": imprint_raw,
                    "imprint_confidence": imprint_confidence,
                    "color": color or "Unknown",
                    "shape": shape or "Unknown",
                    "image_path": path_text,
                    "image_hash": image_hash,
                    "image_view": candidate.image_view,
                    "image_type": candidate.image_type,
                    "source": candidate.source,
                    "record_type": candidate.record_type,
                    "group_key": candidate.group_key,
                    "metadata_json": json.dumps(candidate.metadata, ensure_ascii=True),
                }
                row_index = len(records)
                records.append(record)

                if cached_embedding is not None:
                    embedding_rows.append(cached_embedding)
                    cache_hits += 1
                else:
                    embedding_rows.append(None)
                    if crop is None:
                        pre = preprocess_and_crop(path, reference_mode=True)
                        crop = pre.cropped
                    pending.append((row_index, crop, image_hash))

                if len(pending) >= batch_size:
                    images = [item[1] for item in pending]
                    vectors = extract_visual_features_batch(images)
                    for (position, _crop, item_hash), vector in zip(pending, vectors):
                        embedding_rows[position] = vector
                        embedding_cache[f"{VISUAL_EMBEDDING_VERSION}:{item_hash}"] = vector
                    pending.clear()
                    connection.commit()

                if verbose and (
                    index == 1 or index % 25 == 0 or index == len(candidates)
                ):
                    print(
                        f"  processed {index}/{len(candidates)} "
                        f"(indexed {len(records)}, cached {cache_hits}, "
                        f"skipped {len(skipped)})"
                    )
            except Exception as exc:  # noqa: BLE001 - per-file isolation
                logger.warning("Skipping unreadable reference image %s: %s", path, exc)
                skipped.append({"path": path_text, "reason": str(exc)})
                db.upsert_dataset_file(
                    connection,
                    path=path_text,
                    image_hash=image_hash,
                    size=stat.st_size,
                    mtime=stat.st_mtime,
                    record_type="reference",
                    source=candidate.source,
                    group_key=candidate.group_key,
                    status="skipped",
                    reason=str(exc),
                )

        # Flush the last partial batch.
        if pending:
            images = [item[1] for item in pending]
            vectors = extract_visual_features_batch(images)
            for (position, _crop, item_hash), vector in zip(pending, vectors):
                embedding_rows[position] = vector
                embedding_cache[f"{VISUAL_EMBEDDING_VERSION}:{item_hash}"] = vector
            pending.clear()

        if not records:
            connection.commit()
            raise RuntimeError(
                "No reference images could be processed. Check the dataset folder "
                "and the image path columns reported above."
            )

        if any(vector is None for vector in embedding_rows):
            connection.commit()
            raise RuntimeError("Internal error: not every gallery row has an embedding.")

        embeddings = np.vstack(embedding_rows).astype(np.float32)
        if embeddings.shape != (len(records), EMBEDDING_DIM):
            connection.commit()
            raise RuntimeError(
                f"Embedding matrix shape mismatch: {embeddings.shape} "
                f"for {len(records)} records"
            )

        # Back up the previous artifacts immediately before replacing them.
        backup_info: dict[str, Any] | None = None
        if backup:
            backup_info = db.backup_artifacts(
                db_path=db_path,
                embeddings_path=embeddings_path,
                reason="gallery-rebuild",
            )

        # Stage the embeddings file, then replace it after the DB commit.
        temp_embeddings = embeddings_path.with_name(
            f".{embeddings_path.name}.{os.getpid()}.tmp.npy"
        )
        with temp_embeddings.open("wb") as handle:
            np.save(handle, embeddings, allow_pickle=False)

        db.reset_reference_table(connection)
        for embedding_index, record in enumerate(records):
            db.insert_reference_pill(
                connection,
                pill_name=record["pill_name"],
                imprint=record["imprint"],
                color=record["color"],
                shape=record["shape"],
                image_path=record["image_path"],
                embedding_index=embedding_index,
                ndc=record["ndc"],
                ndc11=record["ndc11"],
                part=record["part"],
                rxcui=record["rxcui"],
                imprint_raw=record["imprint_raw"],
                imprint_confidence=record["imprint_confidence"],
                image_hash=record["image_hash"],
                image_view=record["image_view"],
                image_type=record["image_type"],
                source=record["source"],
                record_type=record["record_type"],
                group_key=record["group_key"],
                metadata_json=record["metadata_json"],
            )
            db.upsert_dataset_file(
                connection,
                path=record["image_path"],
                image_hash=record["image_hash"],
                size=(
                    Path(record["image_path"]).stat().st_size
                    if Path(record["image_path"]).is_file()
                    else 0
                ),
                mtime=(
                    Path(record["image_path"]).stat().st_mtime
                    if Path(record["image_path"]).is_file()
                    else 0.0
                ),
                record_type="reference",
                source=record["source"],
                group_key=record["group_key"],
                status="indexed",
                reason="",
            )

        built_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.set_gallery_metadata(
            connection,
            {
                "model": EMBEDDING_MODEL_NAME,
                "embedding_dim": EMBEDDING_DIM,
                "image_size": IMAGE_SIZE,
                "device": DEVICE,
                "built_at": built_at,
                "metadata_path": str(metadata_path),
                "data_dir": str(data_dir),
                "classes": class_count,
                "images": len(records),
                "skipped": len(skipped),
                "ocr_imprints": ocr_imprints,
                "embedding_cache_hits": cache_hits,
                "ocr_cache_hits": ocr_cache_hits,
            },
        )
        db.set_indexing_state(
            connection,
            "last_build",
            {
                "built_at": built_at,
                "images": len(records),
                "classes": class_count,
                "skipped": len(skipped),
                "data_dir": str(data_dir),
                "metadata_path": str(metadata_path),
            },
        )
        connection.commit()

    os.replace(temp_embeddings, embeddings_path)
    save_embedding_cache(embedding_cache, EMBEDDING_CACHE_PATH)
    elapsed = time.perf_counter() - started

    summary: dict[str, Any] = {
        "metadata_path": str(metadata_path),
        "data_dir": str(data_dir),
        "classes": class_count,
        "images_indexed": len(records),
        "skipped": len(skipped),
        "skipped_details": skipped,
        "metadata_rows_skipped": len(metadata_skipped),
        "embedding_shape": list(embeddings.shape),
        "embedding_path": str(embeddings_path),
        "db_path": str(db_path),
        "device": DEVICE,
        "elapsed_seconds": round(elapsed, 2),
        "embedding_cache_hits": cache_hits,
        "ocr_cache_hits": ocr_cache_hits,
        "ledger_reused": reused_ledger,
        "incremental": bool(incremental),
        "gallery_ocr": bool(ocr_imprints),
        "max_classes": int(max_classes),
        "views_per_class": int(views_per_class),
        "mapped_columns": column_map.as_dict(),
        "total_images_in_dataset": count_images(data_dir),
        "built_at": built_at,
        "backup": backup_info,
    }

    report_path.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    summary["report_path"] = str(report_path)

    if verbose:
        print("-" * 76)
        print(f"Gallery built in          : {elapsed:.2f}s")
        print(f"Reference pills (groups)  : {class_count}")
        print(f"Reference views indexed   : {len(records)}")
        print(f"Skipped files             : {len(skipped)}")
        print(f"Embedding cache hits      : {cache_hits}")
        print(f"OCR cache hits            : {ocr_cache_hits}")
        print(f"Embeddings                : {embeddings.shape} -> {embeddings_path}")
        print(f"SQLite database           : {db_path}")
        print(f"Indexing report           : {report_path}")
        print(f"Compute device            : {DEVICE.upper()}")
        if backup_info and backup_info.get("directory"):
            print(f"Backup                    : {backup_info['directory']}")
        print("=" * 76 + "\n")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect the C3PI dataset and build the pill gallery."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Dataset root (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Explicit reference metadata .xlsx/.xls/.csv/.tsv/.txt (auto-detected)",
    )
    parser.add_argument(
        "--max-classes",
        type=int,
        default=MAX_CLASSES,
        help="Maximum distinct pills to index; 0 = all (default: %(default)s)",
    )
    parser.add_argument(
        "--views-per-class",
        type=int,
        default=VIEWS_PER_CLASS,
        help="Distinct reference views per pill; 0 = all (default: %(default)s)",
    )
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite database path")
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=EMBEDDINGS_PATH,
        help="Output .npy embeddings path",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Embedding batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--gallery-ocr",
        dest="gallery_ocr",
        action="store_true",
        default=GALLERY_OCR,
        help="OCR reference images when metadata has no imprint (default: on)",
    )
    parser.add_argument(
        "--no-gallery-ocr",
        dest="gallery_ocr",
        action="store_false",
        help="Disable reference-image OCR",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not back up the previous database/embeddings before rebuilding",
    )
    parser.add_argument(
        "--no-incremental",
        action="store_true",
        help="Ignore the file ledger when hashing (content cache still applies)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=INDEXING_REPORT_PATH,
        help="Where to write indexing_report.json",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Print the dataset inspection report and exit",
    )
    parser.add_argument("--verbose", action="store_true", help="Show per-image progress")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args()

    inspect_workspace(
        args.data_dir,
        args.metadata,
        max_classes=args.max_classes,
        views_per_class=args.views_per_class,
    )
    if args.inspect_only:
        return 0

    build_gallery(
        data_dir=args.data_dir,
        metadata_path=args.metadata,
        max_classes=args.max_classes,
        views_per_class=args.views_per_class,
        db_path=args.db,
        embeddings_path=args.embeddings,
        ocr_imprints=args.gallery_ocr,
        verbose=args.verbose,
        print_report=False,
        backup=not args.no_backup,
        incremental=not args.no_incremental,
        batch_size=args.batch_size,
        report_path=args.report,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
