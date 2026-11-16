"""SQLite persistence for the pill gallery, incremental indexing and history.

The schema is migrated in place.  Existing ``pills.db`` files are upgraded with
``ALTER TABLE ... ADD COLUMN`` so user search history and any previously indexed
gallery rows are never destroyed.  A rebuild only replaces the gallery table;
history and cached processing results survive.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from src.config import DB_PATH, EMBEDDINGS_PATH, BACKUP_DIR

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reference_pills (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ndc                TEXT NOT NULL DEFAULT '',
    ndc11              TEXT NOT NULL DEFAULT '',
    part               TEXT NOT NULL DEFAULT '',
    pill_name          TEXT NOT NULL DEFAULT '',
    generic_name       TEXT NOT NULL DEFAULT '',
    brand_name         TEXT NOT NULL DEFAULT '',
    rxcui              TEXT NOT NULL DEFAULT '',
    imprint            TEXT NOT NULL DEFAULT '',
    imprint_raw        TEXT NOT NULL DEFAULT '',
    imprint_confidence REAL,
    color              TEXT NOT NULL DEFAULT '',
    shape              TEXT NOT NULL DEFAULT '',
    image_path         TEXT NOT NULL,
    image_hash         TEXT NOT NULL DEFAULT '',
    image_view         TEXT NOT NULL DEFAULT '',
    image_type         TEXT NOT NULL DEFAULT '',
    source             TEXT NOT NULL DEFAULT '',
    record_type        TEXT NOT NULL DEFAULT 'reference',
    group_key          TEXT NOT NULL DEFAULT '',
    metadata_json      TEXT NOT NULL DEFAULT '{}',
    embedding_index    INTEGER NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS search_history (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp              TEXT NOT NULL,
    query_filename         TEXT NOT NULL DEFAULT '',
    query_ocr              TEXT NOT NULL DEFAULT '',
    query_ocr_confidence   REAL,
    query_color            TEXT NOT NULL DEFAULT '',
    query_shape            TEXT NOT NULL DEFAULT '',
    top_match              TEXT NOT NULL DEFAULT '',
    top_score              REAL,
    match_status           TEXT NOT NULL DEFAULT '',
    latency_ms             REAL
);

CREATE TABLE IF NOT EXISTS gallery_metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_files (
    path          TEXT PRIMARY KEY,
    image_hash    TEXT NOT NULL DEFAULT '',
    size          INTEGER NOT NULL DEFAULT 0,
    mtime         REAL NOT NULL DEFAULT 0,
    record_type   TEXT NOT NULL DEFAULT '',
    source        TEXT NOT NULL DEFAULT '',
    group_key     TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT '',
    reason        TEXT NOT NULL DEFAULT '',
    updated_at    TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS ocr_cache (
    image_hash       TEXT PRIMARY KEY,
    raw_text         TEXT NOT NULL DEFAULT '',
    normalized_text  TEXT NOT NULL DEFAULT '',
    confidence       REAL,
    engine           TEXT NOT NULL DEFAULT 'easyocr',
    updated_at       TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS indexing_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Indexes are created after column migration so an older database is upgraded
# before an index references a newly added column such as ``ndc11``.
_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_reference_pills_name
    ON reference_pills(pill_name);
CREATE INDEX IF NOT EXISTS idx_reference_pills_ndc
    ON reference_pills(ndc);
CREATE INDEX IF NOT EXISTS idx_reference_pills_ndc11
    ON reference_pills(ndc11);
CREATE INDEX IF NOT EXISTS idx_reference_pills_group
    ON reference_pills(group_key);
CREATE INDEX IF NOT EXISTS idx_reference_pills_hash
    ON reference_pills(image_hash);
CREATE INDEX IF NOT EXISTS idx_reference_pills_record_type
    ON reference_pills(record_type);
CREATE INDEX IF NOT EXISTS idx_dataset_files_hash
    ON dataset_files(image_hash);
CREATE INDEX IF NOT EXISTS idx_dataset_files_status
    ON dataset_files(status);
"""

# Columns added after the first released schema.  Kept explicit so migration is
# deterministic and never guesses from user data.
_REFERENCE_COLUMNS = {
    "ndc11": "TEXT NOT NULL DEFAULT ''",
    "part": "TEXT NOT NULL DEFAULT ''",
    "generic_name": "TEXT NOT NULL DEFAULT ''",
    "brand_name": "TEXT NOT NULL DEFAULT ''",
    "rxcui": "TEXT NOT NULL DEFAULT ''",
    "imprint_raw": "TEXT NOT NULL DEFAULT ''",
    "imprint_confidence": "REAL",
    "image_hash": "TEXT NOT NULL DEFAULT ''",
    "image_view": "TEXT NOT NULL DEFAULT ''",
    "image_type": "TEXT NOT NULL DEFAULT ''",
    "source": "TEXT NOT NULL DEFAULT ''",
    "record_type": "TEXT NOT NULL DEFAULT 'reference'",
    "group_key": "TEXT NOT NULL DEFAULT ''",
    "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
}

_HISTORY_COLUMNS = {
    "query_ocr_confidence": "REAL",
    "match_status": "TEXT NOT NULL DEFAULT ''",
}


@contextmanager
def connect(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with sensible defaults and close it reliably."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30.0)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA foreign_keys=ON")
        yield connection
    finally:
        connection.close()


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def migrate_schema(connection: sqlite3.Connection) -> list[str]:
    """Add missing columns without touching existing rows.

    Returns the list of newly added ``table.column`` names.
    """
    added: list[str] = []
    for table, columns in (
        ("reference_pills", _REFERENCE_COLUMNS),
        ("search_history", _HISTORY_COLUMNS),
    ):
        existing = _table_columns(connection, table)
        for name, declaration in columns.items():
            if name not in existing:
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {name} {declaration}"
                )
                added.append(f"{table}.{name}")
    return added


def init_db(db_path: Path | str = DB_PATH) -> list[str]:
    """Create tables/indexes and migrate an older database in place."""
    with connect(db_path) as connection:
        connection.executescript(_SCHEMA)
        added = migrate_schema(connection)
        connection.commit()
    return added


# ---------------------------------------------------------------------------
# Backups
# ---------------------------------------------------------------------------
def backup_artifacts(
    *,
    db_path: Path | str = DB_PATH,
    embeddings_path: Path | str = EMBEDDINGS_PATH,
    backup_root: Path | str = BACKUP_DIR,
    reason: str = "gallery-rebuild",
) -> dict[str, Any]:
    """Copy the database and embeddings to a timestamped backup directory.

    The SQLite copy uses the online backup API so a live/WAL database is copied
    consistently.  Existing user history is therefore preserved even if the
    rebuild is interrupted.
    """
    db_path = Path(db_path)
    embeddings_path = Path(embeddings_path)
    backup_root = Path(backup_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    destination = backup_root / stamp
    destination.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reason": reason,
        "files": {},
    }

    if db_path.is_file():
        target = destination / db_path.name
        source = sqlite3.connect(str(db_path))
        try:
            target_connection = sqlite3.connect(str(target))
            try:
                source.backup(target_connection)
            finally:
                target_connection.close()
        finally:
            source.close()
        manifest["files"]["database"] = str(target)

    if embeddings_path.is_file():
        target = destination / embeddings_path.name
        shutil.copy2(embeddings_path, target)
        manifest["files"]["embeddings"] = str(target)

    manifest_path = destination / "backup_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["directory"] = str(destination)
    manifest["manifest"] = str(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Gallery rows
# ---------------------------------------------------------------------------
def reset_reference_table(connection: sqlite3.Connection) -> None:
    """Delete all gallery rows before a full rebuild (history is untouched)."""
    connection.execute("DELETE FROM reference_pills")
    connection.execute("DELETE FROM sqlite_sequence WHERE name='reference_pills'")


def insert_reference_pill(
    connection: sqlite3.Connection,
    *,
    pill_name: str,
    imprint: str,
    color: str,
    shape: str,
    image_path: str,
    embedding_index: int,
    ndc: str = "",
    ndc11: str = "",
    part: str = "",
    generic_name: str = "",
    brand_name: str = "",
    rxcui: str = "",
    imprint_raw: str = "",
    imprint_confidence: float | None = None,
    image_hash: str = "",
    image_view: str = "",
    image_type: str = "",
    source: str = "",
    record_type: str = "reference",
    group_key: str = "",
    metadata_json: str = "{}",
) -> None:
    """Insert one gallery image row."""
    connection.execute(
        """
        INSERT INTO reference_pills
            (ndc, ndc11, part, pill_name, generic_name, brand_name, rxcui,
             imprint, imprint_raw, imprint_confidence, color, shape,
             image_path, image_hash, image_view, image_type, source,
             record_type, group_key, metadata_json, embedding_index)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ndc or "",
            ndc11 or "",
            part or "",
            pill_name or "",
            generic_name or "",
            brand_name or "",
            rxcui or "",
            imprint or "",
            imprint_raw or "",
            float(imprint_confidence) if imprint_confidence is not None else None,
            color or "",
            shape or "",
            image_path,
            image_hash or "",
            image_view or "",
            image_type or "",
            source or "",
            record_type or "reference",
            group_key or "",
            metadata_json or "{}",
            int(embedding_index),
        ),
    )


def fetch_reference_rows(
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Return gallery rows ordered to align with ``embedding_index``."""
    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM reference_pills ORDER BY embedding_index ASC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_reference_row(
    embedding_index: int, db_path: Path | str = DB_PATH
) -> dict[str, Any] | None:
    """Return one gallery row by its embedding index (used for thumbnails)."""
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM reference_pills WHERE embedding_index = ?",
            (int(embedding_index),),
        ).fetchone()
    return dict(row) if row is not None else None


def clear_reference_rows_for_type(
    connection: sqlite3.Connection, record_type: str
) -> None:
    """Delete gallery rows of one record type for incremental replacement."""
    connection.execute(
        "DELETE FROM reference_pills WHERE record_type = ?", (record_type,)
    )


# ---------------------------------------------------------------------------
# Dataset file ledger / caches
# ---------------------------------------------------------------------------
def upsert_dataset_file(
    connection: sqlite3.Connection,
    *,
    path: str,
    image_hash: str = "",
    size: int = 0,
    mtime: float = 0.0,
    record_type: str = "",
    source: str = "",
    group_key: str = "",
    status: str = "",
    reason: str = "",
) -> None:
    connection.execute(
        """
        INSERT INTO dataset_files
            (path, image_hash, size, mtime, record_type, source, group_key,
             status, reason, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            image_hash=excluded.image_hash,
            size=excluded.size,
            mtime=excluded.mtime,
            record_type=excluded.record_type,
            source=excluded.source,
            group_key=excluded.group_key,
            status=excluded.status,
            reason=excluded.reason,
            updated_at=excluded.updated_at
        """,
        (
            path,
            image_hash or "",
            int(size),
            float(mtime),
            record_type or "",
            source or "",
            group_key or "",
            status or "",
            reason or "",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )


def get_dataset_file(
    connection: sqlite3.Connection, path: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM dataset_files WHERE path = ?", (path,)
    ).fetchone()
    return dict(row) if row is not None else None


def upsert_ocr_cache(
    connection: sqlite3.Connection,
    *,
    image_hash: str,
    raw_text: str,
    normalized_text: str,
    confidence: float | None,
    engine: str = "easyocr",
) -> None:
    connection.execute(
        """
        INSERT INTO ocr_cache(image_hash, raw_text, normalized_text, confidence,
                              engine, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(image_hash) DO UPDATE SET
            raw_text=excluded.raw_text,
            normalized_text=excluded.normalized_text,
            confidence=excluded.confidence,
            engine=excluded.engine,
            updated_at=excluded.updated_at
        """,
        (
            image_hash,
            raw_text or "",
            normalized_text or "",
            float(confidence) if confidence is not None else None,
            engine or "easyocr",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )


def get_ocr_cache(
    connection: sqlite3.Connection, image_hash: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM ocr_cache WHERE image_hash = ?", (image_hash,)
    ).fetchone()
    return dict(row) if row is not None else None


def set_indexing_state(
    connection: sqlite3.Connection, key: str, value: Any
) -> None:
    if not isinstance(value, str):
        value = json.dumps(value, default=str)
    connection.execute(
        """
        INSERT INTO indexing_state(key, value) VALUES(?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value
        """,
        (key, value),
    )


def get_indexing_state(
    db_path: Path | str = DB_PATH,
) -> dict[str, str]:
    with connect(db_path) as connection:
        rows = connection.execute("SELECT key, value FROM indexing_state").fetchall()
    return {row["key"]: row["value"] for row in rows}


# ---------------------------------------------------------------------------
# Build metadata
# ---------------------------------------------------------------------------
def set_gallery_metadata(
    connection: sqlite3.Connection, values: dict[str, Any]
) -> None:
    """Upsert build metadata (model name, dimensions, build time, ...)."""
    for key, value in values.items():
        if not isinstance(value, str):
            value = json.dumps(value, default=str)
        connection.execute(
            """
            INSERT INTO gallery_metadata(key, value) VALUES(?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            (key, value),
        )


def get_gallery_metadata(
    db_path: Path | str = DB_PATH,
) -> dict[str, str]:
    """Read build metadata as a flat string dictionary."""
    with connect(db_path) as connection:
        rows = connection.execute("SELECT key, value FROM gallery_metadata").fetchall()
    return {row["key"]: row["value"] for row in rows}


# ---------------------------------------------------------------------------
# Search history
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_search(
    *,
    query_filename: str,
    query_ocr: str,
    query_color: str,
    query_shape: str,
    top_match: str,
    top_score: float | None,
    latency_ms: float,
    query_ocr_confidence: float | None = None,
    match_status: str = "",
    db_path: Path | str = DB_PATH,
) -> int:
    """Persist one API query and return its history row id."""
    with connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO search_history
                (timestamp, query_filename, query_ocr, query_ocr_confidence,
                 query_color, query_shape, top_match, top_score, match_status,
                 latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now(),
                query_filename or "",
                query_ocr or "",
                float(query_ocr_confidence)
                if query_ocr_confidence is not None
                else None,
                query_color or "",
                query_shape or "",
                top_match or "",
                float(top_score) if top_score is not None else None,
                match_status or "",
                float(latency_ms),
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)


def get_search_history(
    limit: int = 10, db_path: Path | str = DB_PATH
) -> list[dict[str, Any]]:
    """Return the most recent searches, newest first."""
    safe_limit = max(1, min(int(limit), 100))
    with connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, query_filename, query_ocr,
                   query_ocr_confidence, query_color, query_shape, top_match,
                   top_score, match_status, latency_ms
            FROM search_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def database_stats(db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Return simple counts for health checks and the UI."""
    with connect(db_path) as connection:
        gallery_count = connection.execute(
            "SELECT COUNT(*) AS n FROM reference_pills"
        ).fetchone()["n"]
        class_count = connection.execute(
            "SELECT COUNT(DISTINCT COALESCE(NULLIF(group_key, ''), "
            "NULLIF(ndc11, ''), NULLIF(ndc, ''), pill_name)) AS n "
            "FROM reference_pills"
        ).fetchone()["n"]
        history_count = connection.execute(
            "SELECT COUNT(*) AS n FROM search_history"
        ).fetchone()["n"]
        skipped_count = connection.execute(
            "SELECT COUNT(*) AS n FROM dataset_files WHERE status = 'skipped'"
        ).fetchone()["n"]
    return {
        "gallery_images": int(gallery_count),
        "gallery_classes": int(class_count),
        "search_history_rows": int(history_count),
        "skipped_files": int(skipped_count),
    }


def execute_many(
    connection: sqlite3.Connection,
    sql: str,
    parameters: Sequence[Sequence[Any]],
) -> None:
    """Small convenience wrapper for bulk inserts."""
    if parameters:
        connection.executemany(sql, parameters)
