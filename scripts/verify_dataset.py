"""Verify the downloaded C3PI dataset and write a JSON report."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASETS_DIR,
    DOWNLOAD_MANIFEST_PATH,
    METADATA_DIR,
    REFERENCE_DIR,
    SAMPLE_DIR,
    TRAINING_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_images(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(
        1
        for item in root.rglob("*")
        if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def verify() -> dict:
    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_root": str(DATASETS_DIR),
        "disk_free_bytes": shutil.disk_usage(
            DATASETS_DIR if DATASETS_DIR.exists() else PROJECT_ROOT
        ).free,
        "directories": {},
        "metadata": [],
        "reference_archive": None,
        "reference_extraction": {},
        "manifest": None,
        "errors": [],
    }

    for key, path in {
        "sample": SAMPLE_DIR,
        "reference": REFERENCE_DIR,
        "training": TRAINING_DIR,
        "metadata": METADATA_DIR,
    }.items():
        exists = path.is_dir()
        report["directories"][key] = {
            "path": str(path),
            "exists": exists,
            "image_count": _count_images(path) if exists else 0,
            "file_count": sum(1 for _ in path.rglob("*") if _.is_file()) if exists else 0,
        }

    if METADATA_DIR.is_dir():
        for path in sorted(p for p in METADATA_DIR.iterdir() if p.is_file()):
            report["metadata"].append({"name": path.name, "bytes": path.stat().st_size})

    archive = REFERENCE_DIR / "rximage.zip"
    part = REFERENCE_DIR / "rximage.zip.part"
    md5_file = METADATA_DIR / "rximage.MD5"
    expected_md5 = None
    if md5_file.is_file():
        expected_md5 = md5_file.read_text().strip().split()[0].lower()

    archive_report = {
        "archive_path": str(archive),
        "part_path": str(part),
        "archive_exists": archive.is_file(),
        "part_exists": part.is_file(),
        "part_bytes": part.stat().st_size if part.is_file() else 0,
        "expected_md5": expected_md5,
    }
    if archive.is_file():
        archive_report["archive_bytes"] = archive.stat().st_size
        archive_report["actual_md5"] = _md5(archive)
        archive_report["md5_matches"] = archive_report["actual_md5"] == expected_md5
        try:
            with zipfile.ZipFile(archive) as zf:
                archive_report["zip_ok"] = zf.testzip() is None
                archive_report["zip_entries"] = len(zf.namelist())
        except (zipfile.BadZipFile, OSError) as exc:
            archive_report["zip_ok"] = False
            archive_report["zip_error"] = str(exc)
    report["reference_archive"] = archive_report

    report["reference_extraction"] = {
        "image_count": _count_images(REFERENCE_DIR),
        "file_count": (
            sum(1 for p in REFERENCE_DIR.rglob("*") if p.is_file())
            if REFERENCE_DIR.is_dir()
            else 0
        ),
    }

    if DOWNLOAD_MANIFEST_PATH.is_file():
        try:
            report["manifest"] = json.loads(DOWNLOAD_MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            report["errors"].append(f"Could not read manifest: {exc}")

    if not archive.is_file() and part.is_file():
        report["errors"].append(f"Reference archive is only partial ({archive_report['part_bytes']} bytes).")
    if archive.is_file() and archive_report.get("md5_matches") is False:
        report["errors"].append(
            "Reference archive MD5 mismatch: got "
            f"{archive_report.get('actual_md5')}, expected {expected_md5}."
        )
    if archive.is_file() and archive_report.get("zip_ok") is False:
        report["errors"].append("Reference archive ZIP integrity check failed.")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the C3PI dataset.")
    parser.add_argument("--json", type=Path, default=None, help="Write report to this path")
    args = parser.parse_args()

    report = verify()
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

