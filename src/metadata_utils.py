"""Dataset discovery and metadata normalization for C3PI-style pill datasets.

Supported layouts
-----------------
* Bundled ``sampleData/reference/reference_sample.xlsx`` (one row per pill,
  several resolution/view columns).
* Bundled ``sampleData/consumer/sample_images.xlsx`` (one row per image,
  ``NDC11|Part|Image|Layout|Name``).
* Official training directory ``directory_consumer_grade_images.txt``
  (headerless, pipe-delimited, same five fields).
* Official reference directory ``directory_reference_images.xls`` (optional
  ``xlrd`` dependency; the official ``rximage.zip`` also contains metadata).
* Any CSV/TSV/TXT table with recognizable NDC/name/imprint/colour/shape columns.

Design rules
------------
* NDC and NDC11 are preserved separately.  Grouping uses NDC11 + Part when
  available.  A missing Part is represented as an empty string, never guessed.
* Metadata is copied from the row that supplied the image.  Values are not
  invented or copied across pill groups.
* Every unresolved/skipped image is returned with a reason so the indexer can
  write a complete skipped-file report.
"""

from __future__ import annotations

import csv
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence
from xml.etree import ElementTree as ET

from src.config import (
    DATA_DIR,
    DEVICE,
    MAX_CLASSES,
    REFERENCE_DIR,
    SAMPLE_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_METADATA_EXTENSIONS,
    TRAINING_DIR,
    VIEWS_PER_CLASS,
)
from src.imprint_utils import normalize_ndc11

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
_EMPTY_VALUES = {"", "nan", "none", "null", "n/a", "na", "-", "--"}
_README_NAMES = {"readme", "readme.txt", "aareadme", "license", "license.txt"}


def normalize_column(name: str) -> str:
    """Lowercase a column name and collapse non-alphanumerics to underscores."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def clean_value(value: Any) -> str:
    """Return a stripped string, treating Excel/CSV null markers as empty."""
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in _EMPTY_VALUES else text


def _looks_like_image_path(value: str) -> bool:
    if not value:
        return False
    lower = value.lower().split("?")[0]
    return any(lower.endswith(ext) for ext in SUPPORTED_IMAGE_EXTENSIONS)


def _is_metadata_file(path: Path) -> bool:
    name = path.name.lower()
    if name.startswith("~$") or name in _README_NAMES:
        return False
    return path.suffix.lower() in SUPPORTED_METADATA_EXTENSIONS


# ---------------------------------------------------------------------------
# XLSX reader (stdlib only)
# ---------------------------------------------------------------------------
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}


def _column_letters(cell_ref: str) -> str:
    return "".join(ch for ch in cell_ref if ch.isalpha())


def _column_index(cell_ref: str) -> int:
    """Convert an Excel cell reference such as ``AB12`` to a zero-based index."""
    letters = _column_letters(cell_ref).upper()
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return index - 1


def _xml_text(node: ET.Element) -> str:
    """Concatenate all text runs in a shared/inline string node."""
    return "".join(
        part.text or ""
        for part in node.iter(
            "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"
        )
    )


def _first_sheet_path(archive: zipfile.ZipFile) -> str:
    """Find the first worksheet XML path using workbook relationships."""
    try:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = workbook.find("m:sheets/m:sheet", _NS)
        if sheet is not None:
            rel_id = sheet.get(
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            )
            rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            for rel in rels.findall("r:Relationship", _REL_NS):
                if rel.get("Id") == rel_id:
                    target = rel.get("Target", "").lstrip("/")
                    if target.startswith("xl/"):
                        return target
                    return f"xl/{target}"
    except (KeyError, ET.ParseError):
        pass
    return "xl/worksheets/sheet1.xml"


def read_xlsx(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read the first worksheet of an XLSX file using only the stdlib."""
    try:
        with zipfile.ZipFile(path) as archive:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in archive.namelist():
                root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                shared = [_xml_text(si) for si in root.findall("m:si", _NS)]

            sheet_path = _first_sheet_path(archive)
            root = ET.fromstring(archive.read(sheet_path))
            raw_rows: list[dict[int, str]] = []

            sheet_data = root.find("m:sheetData", _NS)
            if sheet_data is None:
                return [], []

            for row in sheet_data.findall("m:row", _NS):
                values: dict[int, str] = {}
                for cell in row.findall("m:c", _NS):
                    ref = cell.get("r", "")
                    index = _column_index(ref) if ref else len(values)
                    cell_type = cell.get("t")
                    value_node = cell.find("m:v", _NS)

                    if cell_type == "s" and value_node is not None:
                        try:
                            value = shared[int(value_node.text or "0")]
                        except (ValueError, IndexError):
                            value = ""
                    elif cell_type == "inlineStr":
                        inline = cell.find("m:is", _NS)
                        value = _xml_text(inline) if inline is not None else ""
                    elif cell_type == "b" and value_node is not None:
                        value = "TRUE" if value_node.text == "1" else "FALSE"
                    else:
                        value = value_node.text if value_node is not None else ""
                    values[index] = clean_value(value)

                if any(v for v in values.values()):
                    raw_rows.append(values)

    except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError(f"Unreadable XLSX metadata file: {path}") from exc

    if not raw_rows:
        return [], []

    width = max(max(row.keys(), default=-1) for row in raw_rows) + 1
    header_values = [raw_rows[0].get(i, "") for i in range(width)]
    columns = _make_unique_headers(header_values)

    rows: list[dict[str, str]] = []
    for raw in raw_rows[1:]:
        rows.append({columns[i]: raw.get(i, "") for i in range(width)})
    return columns, rows


def read_xls(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read an old Excel ``.xls`` table when the optional ``xlrd`` is installed."""
    try:
        import xlrd  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ValueError(
            "The official reference directory is an .xls file. Install the "
            "optional dependency with `pip install xlrd`, or use the metadata "
            "inside rximage.zip / the sample XLSX instead."
        ) from exc

    try:
        workbook = xlrd.open_workbook(str(path), on_demand=True)
        sheet = workbook.sheet_by_index(0)
        raw = [
            [clean_value(sheet.cell_value(row, column)) for column in range(sheet.ncols)]
            for row in range(sheet.nrows)
        ]
    except Exception as exc:  # xlrd raises several format-specific errors
        raise ValueError(f"Unreadable XLS metadata file: {path}") from exc

    if not raw:
        return [], []
    header = _make_unique_headers(raw[0])
    width = len(header)
    rows = [
        {header[i]: (row[i] if i < len(row) else "") for i in range(width)}
        for row in raw[1:]
        if any(cell for cell in row)
    ]
    return header, rows


def _make_unique_headers(values: Sequence[str]) -> list[str]:
    columns: list[str] = []
    seen: dict[str, int] = {}
    for index, value in enumerate(values):
        base = clean_value(value) or f"column_{index + 1}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        columns.append(base if count == 0 else f"{base}_{count + 1}")
    return columns


# ---------------------------------------------------------------------------
# CSV / TSV / TXT reader
# ---------------------------------------------------------------------------
def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


_KNOWN_HEADER_TOKENS = {
    "name",
    "ndc",
    "ndc11",
    "imprint",
    "spl_imprint",
    "color",
    "shape",
    "image",
    "image_path",
    "filename",
    "file_name",
    "part",
    "layout",
}


def _sniff_delimiter(sample: str, suffix: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return "\t" if suffix in {".tsv", ".tab"} else ","


def read_delimited(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV/TSV/pipe-delimited text table with header sniffing."""
    text = _read_text(path)
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return [], []

    delimiter = _sniff_delimiter("\n".join(lines[:10]), path.suffix.lower())
    reader = csv.reader(lines, delimiter=delimiter)
    raw = [row for row in reader if any(cell.strip() for cell in row)]
    if not raw:
        return [], []

    first = [clean_value(cell) for cell in raw[0]]
    first_normalized = {normalize_column(cell) for cell in first}
    headerless_consumer = (
        delimiter == "|"
        and len(first) == 5
        and first_normalized.isdisjoint(_KNOWN_HEADER_TOKENS)
        and first[0].isdigit()
    )
    if headerless_consumer:
        # C3PI directory_consumer_grade_images.txt / sample_images.txt:
        # NDC11|Part|Image|Layout|Name
        columns = ["NDC11", "Part", "Image", "Layout", "Name"]
        data_rows = raw
    else:
        columns = _make_unique_headers(first)
        data_rows = raw[1:]

    rows: list[dict[str, str]] = []
    for row in data_rows:
        padded = list(row) + [""] * max(0, len(columns) - len(row))
        rows.append({columns[i]: clean_value(padded[i]) for i in range(len(columns))})
    return columns, rows


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a supported metadata table and return ``(columns, rows)``."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return read_xlsx(path)
    if suffix == ".xls":
        return read_xls(path)
    if suffix in {".csv", ".tsv", ".tab", ".txt"}:
        return read_delimited(path)
    raise ValueError(
        f"Unsupported metadata format '{suffix}'. Use .xlsx, .xls, .csv, .tsv or .txt."
    )


# ---------------------------------------------------------------------------
# Metadata discovery
# ---------------------------------------------------------------------------
def count_images(data_dir: Path) -> int:
    """Count supported image files recursively under ``data_dir``."""
    return sum(
        1
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def find_metadata_files(data_dir: Path) -> list[Path]:
    """Return plausible metadata tables under ``data_dir`` (README excluded)."""
    files = [
        path
        for path in data_dir.rglob("*")
        if path.is_file() and _is_metadata_file(path)
    ]
    return sorted(files)


def classify_metadata(path: Path) -> str:
    """Classify a metadata table as reference, training, consumer or generic."""
    text = str(path).lower()
    name = path.name.lower()
    if "directory_consumer_grade_images" in name or "directory_of_images" in name:
        return "training"
    if "directory_reference_images" in name:
        return "reference"
    if "sample_images" in name:
        return "consumer"
    if "reference_sample" in name:
        return "reference"
    if "reference" in text:
        return "reference"
    if "consumer" in text:
        return "consumer"
    if "training" in text:
        return "training"
    return "generic"


def find_metadata_file(data_dir: Path) -> Path:
    """Pick the most likely *reference* metadata table under ``data_dir``."""
    candidates = find_metadata_files(data_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No metadata table (.xlsx/.xls/.csv/.tsv/.txt) found under {data_dir}"
        )

    def score(path: Path) -> int:
        text = str(path).lower()
        name = path.name.lower()
        kind = classify_metadata(path)
        value = 0
        if kind == "reference":
            value += 1000
        elif kind == "training":
            value -= 40
        elif kind == "consumer":
            value -= 60
        if "reference" in text:
            value += 120
        if "c3pi" in text:
            value += 30
        if "metadata" in text or "sample" in text:
            value += 20
        if path.suffix.lower() == ".xlsx":
            value += 10
        if name.startswith("~$"):
            value -= 500
        return value

    return max(candidates, key=score)


def find_reference_metadata(data_dir: Path) -> Path:
    """Find reference metadata specifically, with a safe generic fallback."""
    candidates = [
        path for path in find_metadata_files(data_dir)
        if classify_metadata(path) == "reference"
    ]
    if candidates:
        return max(
            candidates,
            key=lambda path: (
                "reference" in str(path).lower(),
                path.suffix.lower() == ".xlsx",
                len(path.name),
            ),
        )
    return find_metadata_file(data_dir)


def find_training_metadata(data_dir: Path) -> Path | None:
    """Find consumer/training metadata (official directory files preferred)."""
    candidates = [
        path for path in find_metadata_files(data_dir)
        if classify_metadata(path) in {"training", "consumer"}
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda path: (
            "directory_consumer_grade_images" in path.name.lower(),
            "directory_of_images" in path.name.lower(),
            path.suffix.lower() == ".txt",
            len(path.name),
        ),
    )


# ---------------------------------------------------------------------------
# Column mapping
# ---------------------------------------------------------------------------
_ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    "name": (
        "pill_name",
        "pillname",
        "proprietary_name",
        "proprietaryname",
        "drug_name",
        "drugname",
        "display_name",
        "spl_product_name",
        "name",
    ),
    "ndc": (
        "ndc11",
        "ndc",
        "ndc_code",
        "ndccode",
        "product_ndc",
        "productndc",
        "ndc11_code",
        "ndc_number",
    ),
    "part": (
        "part",
        "part_number",
        "part_no",
        "partnum",
        "package_part",
        "part_number",
    ),
    "rxcui": ("rxcui", "rx_cui", "rxnorm_cui", "rxcui_code"),
    "imprint": (
        "imprint",
        "spl_imprint",
        "splimprint",
        "imprint_text",
        "imprinttext",
        "markings",
        "marking",
        "inscription",
    ),
    "color": (
        "color",
        "colour",
        "spl_color",
        "splcolor",
        "primary_color",
        "pill_color",
        "color_name",
    ),
    "shape": (
        "shape",
        "spl_shape",
        "splshape",
        "pill_shape",
        "shape_name",
        "dosage_form",
    ),
    "generic_name": ("generic_name", "genericname", "nonproprietary_name"),
    "brand_name": ("brand_name", "brandname", "proprietary_name"),
    "layout": ("layout", "image_type", "imagetype", "image_type_name", "type"),
}

_IMAGE_EXACT_ALIASES = {
    "image",
    "image_path",
    "imagepath",
    "image_name",
    "imagename",
    "image_file",
    "imagefile",
    "filename",
    "file_name",
    "filepath",
    "file_path",
    "path",
    "relative_path",
    "relativepath",
    "picture",
    "photo",
}

_RESOLUTION_RE = re.compile(r"(?:^|_)(original|1024|800|600|300|120)(?:$|_)", re.I)
_VIEW_RE = re.compile(r"(NLM|RXNAV|RXBASE|SEG|CALIBRATED|COOKED|SPL|REFERENCE|TEST)", re.I)


@dataclass
class ColumnMap:
    """Semantic column mapping discovered from an arbitrary metadata table."""

    name: str | None = None
    ndc: str | None = None
    part: str | None = None
    rxcui: str | None = None
    imprint: str | None = None
    color: str | None = None
    shape: str | None = None
    generic_name: str | None = None
    brand_name: str | None = None
    layout: str | None = None
    image_columns: list[str] = field(default_factory=list)

    @property
    def has_identity(self) -> bool:
        return bool(self.name or self.ndc)

    def as_dict(self) -> dict[str, Any]:
        return {
            "pill_name": self.name,
            "ndc": self.ndc,
            "part": self.part,
            "rxcui": self.rxcui,
            "imprint": self.imprint,
            "color": self.color,
            "shape": self.shape,
            "generic_name": self.generic_name,
            "brand_name": self.brand_name,
            "layout": self.layout,
            "image_columns": list(self.image_columns),
        }


def _score_role_column(column: str, role: str) -> int:
    normalized = normalize_column(column)
    aliases = _ROLE_ALIASES[role]
    if normalized in aliases:
        return 100
    tokens = set(normalized.split("_"))
    if role == "name":
        if "name" in tokens and not tokens & {"file", "image", "ndc", "object", "id"}:
            return 80
        if any(token in normalized for token in ("proprietary", "drug_name", "brand")):
            return 70
    elif role in {"part", "rxcui"}:
        if normalized.startswith(role):
            return 90
    else:
        for alias in aliases:
            if alias in normalized:
                return 60
    return 0


def is_image_column(column: str, sample_values: Iterable[str] = ()) -> bool:
    """Heuristically decide whether a column contains image paths/filenames."""
    normalized = normalize_column(column)
    if normalized in _IMAGE_EXACT_ALIASES:
        return True
    if normalized.endswith("objectid") or normalized.endswith("_id"):
        return False
    if normalized in {"layout", "image_type", "type", "part"}:
        return False
    if "image" in normalized and not normalized.endswith("id"):
        return True
    if normalized.endswith(("_path", "_file", "filename", "_filename")):
        return True
    if _RESOLUTION_RE.search(normalized):
        return True
    values = [clean_value(value) for value in sample_values if clean_value(value)]
    if values and sum(_looks_like_image_path(v) for v in values) >= max(1, len(values) // 2):
        return True
    return False


def detect_columns(
    columns: Sequence[str], rows: Sequence[dict[str, str]] | None = None
) -> ColumnMap:
    """Map raw column names to semantic roles.

    Exact aliases win; otherwise token/prefix heuristics are used.  Image
    columns are sorted so that original/1024px paths are tried first.
    """
    rows = rows or []
    sample = {
        column: [row.get(column, "") for row in rows[:20]] for column in columns
    }

    mapping = ColumnMap()
    for role in (
        "name",
        "ndc",
        "part",
        "rxcui",
        "imprint",
        "color",
        "shape",
        "generic_name",
        "brand_name",
        "layout",
    ):
        best_column = None
        best_score = 0
        for column in columns:
            score = _score_role_column(column, role)
            if score > best_score:
                best_column, best_score = column, score
        if best_column is not None:
            setattr(mapping, role, best_column)

    image_columns = [
        column for column in columns if is_image_column(column, sample.get(column, []))
    ]
    image_columns.sort(key=column_priority, reverse=True)
    mapping.image_columns = image_columns
    return mapping


def column_priority(column: str) -> int:
    """Score an image column: higher-resolution reference views score higher."""
    normalized = normalize_column(column)
    score = 0
    if "original" in normalized:
        score += 1000
    elif "1024" in normalized:
        score += 900
    elif "800" in normalized:
        score += 800
    elif "600" in normalized:
        score += 600
    elif "300" in normalized:
        score += 400
    elif "120" in normalized:
        score += 200
    else:
        score += 100
    if "nlm" in normalized or "rxbase" in normalized:
        score += 40
    if "rxnav" in normalized:
        score += 20
    if "thumb" in normalized or "small" in normalized:
        score -= 50
    return score


# ---------------------------------------------------------------------------
# Image path resolution
# ---------------------------------------------------------------------------
_BARE_FILE_INDEX: dict[str, Path] | None = None

def _build_bare_file_index(
    metadata_path: Path,
    data_root: Path | None = None,
) -> dict[str, Path]:
    """Build (once) a case-insensitive filename -> path index for image files.

    This replaces the previous per-value ``rglob``, which made metadata
    ingestion take tens of minutes on the official reference set.
    """
    global _BARE_FILE_INDEX
    if _BARE_FILE_INDEX is not None:
        return _BARE_FILE_INDEX

    roots: set[Path] = set()
    for item in (metadata_path.parent, metadata_path.parent.parent, data_root, data_root.parent if data_root else None):
        if item is not None:
            try:
                roots.add(Path(item).resolve())
            except OSError:
                pass
    for item in (REFERENCE_DIR, TRAINING_DIR, SAMPLE_DIR):
        try:
            roots.add(Path(item).resolve())
        except OSError:
            pass

    index: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        try:
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                    index.setdefault(path.name.lower(), path)
        except OSError:
            continue
    _BARE_FILE_INDEX = index
    return index


def _get_bare_file_index_entry(
    raw: str,
    metadata_path: Path,
    data_root: Path | None = None,
) -> Path | None:
    index = _build_bare_file_index(metadata_path, data_root)
    return index.get(clean_value(raw).lower())


def resolve_image_path(
    raw_value: str,
    metadata_path: Path,
    data_root: Path | None = None,
) -> Path | None:
    """Resolve a metadata image value against likely dataset roots."""
    raw = clean_value(raw_value).strip('"').strip("'")
    if not raw:
        return None

    raw = raw.replace("\\", "/")
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate.resolve() if candidate.is_file() else None

    bases: list[Path] = [
        metadata_path.parent,
        metadata_path.parent.parent,
    ]
    if data_root is not None:
        bases.extend([data_root, data_root.parent])
    # Official C3PI uses a split layout: metadata under datasets/C3PI/metadata
    # but (extracted) images under datasets/C3PI/{reference,training}.  Include
    # those roots so a relative gallery path can be resolved without moving
    # the metadata table.
    bases.extend([REFERENCE_DIR, TRAINING_DIR, SAMPLE_DIR])
    bases.append(Path.cwd())

    seen: set[Path] = set()
    for base in bases:
        resolved = (base / raw).resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved

# A bare filename can live in a sibling resolution folder.  This is only
    # attempted for basenames to keep discovery bounded.
    if "/" not in raw and "\\" not in raw:
        match = _get_bare_file_index_entry(raw, metadata_path, data_root)
        if match is not None:
            return match
    return None


def candidate_image_paths(
    row: dict[str, str],
    columns: ColumnMap,
    metadata_path: Path,
    data_root: Path | None = None,
) -> list[tuple[Path, int, str]]:
    """Resolve every plausible image path in a row, ranked by usefulness."""
    found: dict[Path, tuple[int, str]] = {}

    columns_to_check = list(columns.image_columns)
    # Catch image-path-like values in unmapped columns as a safety net.
    for column, value in row.items():
        if column not in columns_to_check and _looks_like_image_path(clean_value(value)):
            columns_to_check.append(column)

    for column in columns_to_check:
        value = clean_value(row.get(column, ""))
        if not value:
            continue
        path = resolve_image_path(value, metadata_path, data_root)
        if path is None:
            continue
        score = column_priority(column)
        if _RESOLUTION_RE.search(path.name):
            score += column_priority(path.name) // 10
        previous = found.get(path)
        if previous is None or score > previous[0]:
            found[path] = (score, column)

    ranked = [(path, score, column) for path, (score, column) in found.items()]
    ranked.sort(key=lambda item: (item[1], len(item[0].name)), reverse=True)
    return ranked


def _view_from_text(text: str) -> str:
    """Derive a stable image-view label from a column, filename or layout."""
    match = _VIEW_RE.search(text or "")
    if not match:
        return ""
    value = match.group(1).upper()
    if value in {"RXBASE", "NLM"}:
        return "NLM"
    if value in {"COOKED", "CALIBRATED"}:
        return "CALIBRATED"
    return value


def select_views(
    candidates: Sequence[tuple[Path, int, str]], max_views: int = VIEWS_PER_CLASS
) -> list[Path]:
    """Keep the best resolution for each distinct image family/view.

    ``max_views <= 0`` means keep every distinct view.  Resolutions of the same
    view are always collapsed to the highest-resolution file.
    """
    best_per_view: dict[str, tuple[Path, int]] = {}
    for path, score, column in candidates:
        view = _view_from_text(f"{column} {path.name}") or path.name.lower()
        previous = best_per_view.get(view)
        if previous is None or score > previous[1]:
            best_per_view[view] = (path, score)

    ordered = sorted(best_per_view.values(), key=lambda item: item[1], reverse=True)
    views: list[Path] = []
    for path, _score in ordered:
        if path not in views:
            views.append(path)
        if max_views > 0 and len(views) >= max_views:
            break
    return views


# ---------------------------------------------------------------------------
# Reference / training record discovery
# ---------------------------------------------------------------------------
@dataclass
class ReferenceCandidate:
    """One gallery/evaluation image plus the pill metadata it belongs to."""

    image_path: Path
    pill_name: str
    ndc: str = ""
    ndc11: str = ""
    part: str = ""
    rxcui: str = ""
    imprint: str = ""
    color: str = ""
    shape: str = ""
    group_key: str = ""
    image_view: str = ""
    image_type: str = ""
    source: str = ""
    record_type: str = "reference"
    metadata: dict[str, str] = field(default_factory=dict)


def _first_non_empty(rows: Sequence[dict[str, str]], column: str | None) -> str:
    if not column:
        return ""
    for row in rows:
        value = clean_value(row.get(column, ""))
        if value:
            return value
    return ""


def _group_key(
    row: dict[str, str],
    columns: ColumnMap,
    index: int,
    *,
    ndc11: str = "",
    part: str = "",
) -> str:
    ndc = clean_value(row.get(columns.ndc, "")) if columns.ndc else ""
    name = clean_value(row.get(columns.name, "")) if columns.name else ""
    if ndc11:
        base = f"ndc11:{ndc11}"
    elif ndc:
        base = f"ndc:{re.sub(r'[^0-9]', '', ndc) or ndc.lower()}"
    elif name:
        base = f"name:{name.lower()}"
    else:
        base = f"row:{index}"
    if part:
        base += f"|part:{part}"
    return base


def _candidate_from_row(
    *,
    path: Path,
    row: dict[str, str],
    column_map: ColumnMap,
    group_rows: Sequence[dict[str, str]],
    group_key: str,
    column: str,
    record_type: str,
    source: str,
) -> ReferenceCandidate:
    ndc = clean_value(row.get(column_map.ndc, "")) if column_map.ndc else ""
    ndc11 = normalize_ndc11(ndc)
    part = clean_value(row.get(column_map.part, "")) if column_map.part else ""
    name = clean_value(row.get(column_map.name, "")) if column_map.name else ""
    if not name:
        name = _first_non_empty(group_rows, column_map.name)
    if not name:
        # An explicit fallback identifier, not an invented drug name.
        name = ndc11 or ndc or path.stem
    layout = clean_value(row.get(column_map.layout, "")) if column_map.layout else ""
    image_type = layout or column
    image_view = _view_from_text(f"{column} {path.name} {layout}")

    return ReferenceCandidate(
        image_path=path,
        pill_name=name,
        ndc=ndc or ndc11,
        ndc11=ndc11,
        part=part,
        rxcui=(
            clean_value(row.get(column_map.rxcui, ""))
            if column_map.rxcui
            else ""
        ),
        imprint=(
            clean_value(row.get(column_map.imprint, ""))
            if column_map.imprint
            else ""
        ),
        color=(
            clean_value(row.get(column_map.color, ""))
            if column_map.color
            else ""
        ),
        shape=(
            clean_value(row.get(column_map.shape, ""))
            if column_map.shape
            else ""
        ),
        group_key=group_key,
        image_view=image_view,
        image_type=image_type,
        source=source,
        record_type=record_type,
        metadata=dict(row),
    )


def load_catalog_candidates(
    metadata_path: Path,
    data_root: Path | None = None,
    *,
    max_classes: int = MAX_CLASSES,
    views_per_class: int = VIEWS_PER_CLASS,
    record_type: str = "reference",
    kind: str | None = None,
    keep_all_images: bool | None = None,
) -> tuple[list[ReferenceCandidate], ColumnMap, list[str], list[dict[str, str]], list[dict[str, str]]]:
    """Load a metadata table into image candidates.

    Returns ``(candidates, column_map, columns, rows, skipped)``.  ``skipped``
    contains ``{"path", "reason", "group_key"}`` entries for images that could
    not be resolved, so the indexer can report them instead of silently
    dropping records.
    """
    columns, rows = read_table(metadata_path)
    if not rows:
        raise ValueError(f"Metadata table has no data rows: {metadata_path}")

    column_map = detect_columns(columns, rows)
    if not column_map.has_identity:
        raise ValueError(
            f"Could not identify NDC/name columns in {metadata_path}. "
            f"Columns: {columns[:12]}"
        )

    kind = kind or classify_metadata(metadata_path)
    if kind == "reference":
        record_type = "reference"
    elif kind == "training":
        record_type = "training"
    elif kind == "consumer":
        record_type = "consumer"
    if keep_all_images is None:
        keep_all_images = record_type != "reference"

    source = f"c3pi_{kind}:{metadata_path.name}"

    groups: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for index, row in enumerate(rows):
        ndc = clean_value(row.get(column_map.ndc, "")) if column_map.ndc else ""
        part = clean_value(row.get(column_map.part, "")) if column_map.part else ""
        key = _group_key(
            row, column_map, index, ndc11=normalize_ndc11(ndc), part=part
        )
        groups.setdefault(key, []).append((index, row))

    skipped: list[dict[str, str]] = []
    candidates: list[ReferenceCandidate] = []
    group_items = list(groups.items())
    if max_classes and max_classes > 0:
        group_items = group_items[:max_classes]

    for group_key, indexed_rows in group_items:
        group_rows = [row for _index, row in indexed_rows]
        resolved: dict[Path, tuple[dict[str, str], int, str]] = {}
        for _index, row in indexed_rows:
            paths = candidate_image_paths(row, column_map, metadata_path, data_root)
            if not paths:
                skipped.append(
                    {
                        "path": "",
                        "reason": "no resolvable image path in metadata row",
                        "group_key": group_key,
                    }
                )
            for path, score, column in paths:
                previous = resolved.get(path)
                if previous is None or score > previous[1]:
                    resolved[path] = (row, score, column)

        if not resolved:
            continue

        if keep_all_images:
            selected = sorted(
                resolved.items(), key=lambda item: item[1][1], reverse=True
            )
        else:
            # Keep the highest-resolution file for each distinct view.  A
            # view is NLM/RXNAV/SEG/... plus the filename, so separate views
            # are retained but resolution siblings are collapsed.
            best_per_view: dict[str, tuple[Path, dict[str, str], int, str]] = {}
            for path, (row, score, column) in resolved.items():
                view = _view_from_text(f"{column} {path.name}") or path.name.lower()
                previous = best_per_view.get(view)
                if previous is None or score > previous[2]:
                    best_per_view[view] = (path, row, score, column)
            selected = [
                (path, (row, score, column))
                for path, row, score, column in best_per_view.values()
            ]
            selected.sort(key=lambda item: item[1][1], reverse=True)
            if views_per_class and views_per_class > 0:
                selected = selected[:views_per_class]

        for path, (row, _score, column) in selected:
            candidates.append(
                _candidate_from_row(
                    path=path,
                    row=row,
                    column_map=column_map,
                    group_rows=group_rows,
                    group_key=group_key,
                    column=column,
                    record_type=record_type,
                    source=source,
                )
            )

    if not candidates:
        raise ValueError(
            "No images could be resolved from the metadata table. Check the "
            "image-path columns or pass --data-dir/--reference-dir correctly."
        )
    return candidates, column_map, columns, rows, skipped


def load_reference_candidates(
    metadata_path: Path,
    data_root: Path | None = None,
    max_classes: int = MAX_CLASSES,
    views_per_class: int = VIEWS_PER_CLASS,
) -> tuple[list[ReferenceCandidate], ColumnMap, list[str], list[dict[str, str]]]:
    """Backward-compatible reference loader (4-tuple, no skipped list)."""
    candidates, column_map, columns, rows, _skipped = load_catalog_candidates(
        metadata_path,
        data_root=data_root,
        max_classes=max_classes,
        views_per_class=views_per_class,
        record_type="reference",
        kind="reference",
        keep_all_images=False,
    )
    return candidates, column_map, columns, rows


def load_evaluation_candidates(
    metadata_path: Path,
    data_root: Path | None = None,
    *,
    max_classes: int = MAX_CLASSES,
) -> tuple[list[ReferenceCandidate], ColumnMap, list[str], list[dict[str, str]], list[dict[str, str]]]:
    """Load consumer/training images for evaluation (never for the gallery)."""
    return load_catalog_candidates(
        metadata_path,
        data_root=data_root,
        max_classes=max_classes,
        views_per_class=0,
        record_type="training",
        kind=classify_metadata(metadata_path),
        keep_all_images=True,
    )


def discover_images(
    data_dir: Path,
    max_classes: int = MAX_CLASSES,
    views_per_class: int = VIEWS_PER_CLASS,
) -> list[ReferenceCandidate]:
    """Fallback discovery when metadata is unusable: group images by basename.

    Pill names are inferred from the filename stem, so metadata is strongly
    preferred.  This path is explicit in the indexing report.
    """
    images = [
        path
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    best: dict[str, tuple[Path, int]] = {}
    for path in images:
        score = column_priority(str(path))
        key = path.name.lower()
        previous = best.get(key)
        if previous is None or score > previous[1]:
            best[key] = (path, score)

    ordered = sorted(best.values(), key=lambda item: item[1], reverse=True)
    candidates: list[ReferenceCandidate] = []
    seen_groups: set[str] = set()
    counts: dict[str, int] = {}
    for path, _score in ordered:
        stem = path.stem
        group = stem.split("_")[0] if "_" in stem else stem
        if group not in seen_groups:
            if max_classes and max_classes > 0 and len(seen_groups) >= max_classes:
                break
            seen_groups.add(group)
        if views_per_class and views_per_class > 0 and counts.get(group, 0) >= views_per_class:
            continue
        counts[group] = counts.get(group, 0) + 1
        candidates.append(
            ReferenceCandidate(
                image_path=path,
                pill_name=group,
                ndc=group if group.replace("-", "").isdigit() else "",
                ndc11=normalize_ndc11(group),
                group_key=f"filename:{group}",
                image_type="filename",
                image_view=_view_from_text(path.name),
                source="filename_fallback",
                record_type="reference",
            )
        )
    return candidates


# ---------------------------------------------------------------------------
# Inspection report
# ---------------------------------------------------------------------------
def dataset_summary(data_dir: Path) -> dict[str, Any]:
    """Count files by broad type without reading image pixels."""
    summary: dict[str, Any] = {
        "data_dir": str(data_dir),
        "image_files": 0,
        "metadata_files": [],
        "image_bytes": 0,
        "metadata_bytes": 0,
    }
    for path in data_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        if suffix in SUPPORTED_IMAGE_EXTENSIONS:
            summary["image_files"] += 1
            summary["image_bytes"] += size
        elif _is_metadata_file(path):
            summary["metadata_files"].append(
                {"path": str(path), "bytes": size, "kind": classify_metadata(path)}
            )
            summary["metadata_bytes"] += size
    return summary


def build_inspection_report(
    data_dir: Path,
    metadata_path: Path,
    columns: Sequence[str],
    column_map: ColumnMap,
    rows: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Create the human-readable inspection report used by the indexer CLI."""
    summary = dataset_summary(data_dir)
    mapped = column_map.as_dict()
    missing_fields = [
        label
        for label, key in (
            ("NDC", "ndc"),
            ("Part", "part"),
            ("Imprint", "imprint"),
            ("Colour", "color"),
            ("Shape", "shape"),
        )
        if not mapped.get(key)
    ]
    return {
        "data_dir": str(data_dir),
        "metadata_path": str(metadata_path),
        "metadata_kind": classify_metadata(metadata_path),
        "metadata_rows": len(rows),
        "metadata_columns": list(columns),
        "mapped_columns": mapped,
        "missing_metadata_columns": missing_fields,
        "total_image_files": summary["image_files"],
        "image_bytes": summary["image_bytes"],
        "metadata_files": summary["metadata_files"],
        "device": DEVICE,
        "sample_rows": [
            {
                column: clean_value(row.get(column, ""))
                for column in columns
                if clean_value(row.get(column, ""))
            }
            for row in rows[:3]
        ],
    }


def print_inspection_report(report: dict[str, Any]) -> None:
    """Pretty-print the dataset inspection report."""
    mapped = report["mapped_columns"]
    print("\n" + "=" * 76)
    print("PILL IDENTIFIER - DATASET INSPECTION REPORT")
    print("=" * 76)
    print(f"Data directory      : {report['data_dir']}")
    print(f"Metadata table      : {report['metadata_path']}")
    print(f"Metadata kind       : {report.get('metadata_kind', 'unknown')}")
    print(f"Metadata rows       : {report['metadata_rows']}")
    print(f"Total image files   : {report['total_image_files']}")
    print(f"Metadata files      : {len(report.get('metadata_files', []))}")
    print(f"Compute device      : {report.get('device', DEVICE).upper()}")
    print("-" * 76)
    print("Mapped columns:")
    print(f"  Pill name / ID    : {mapped.get('pill_name') or '(not present)'}")
    print(f"  NDC               : {mapped.get('ndc') or '(not present)'}")
    print(f"  Part              : {mapped.get('part') or '(not present)'}")
    print(f"  RxCUI             : {mapped.get('rxcui') or '(not present)'}")
    print(f"  Imprint           : {mapped.get('imprint') or '(not present; OCR fallback)'}")
    print(f"  Color             : {mapped.get('color') or '(not present; measured)'}")
    print(f"  Shape             : {mapped.get('shape') or '(not present; measured)'}")
    print(f"  Layout            : {mapped.get('layout') or '(not present)'}")
    image_columns = mapped.get("image_columns") or []
    print(f"  Image columns     : {', '.join(image_columns) if image_columns else '(not present)'}")
    missing = report.get("missing_metadata_columns") or []
    if missing:
        print(f"  Missing fields    : {', '.join(missing)} (never fabricated)")
    print("-" * 76)
    print("First rows (non-empty fields):")
    for index, row in enumerate(report["sample_rows"], start=1):
        preview = ", ".join(f"{key}={value}" for key, value in list(row.items())[:6])
        if len(row) > 6:
            preview += ", ..."
        print(f"  {index}. {preview}")
    print("=" * 76 + "\n")
