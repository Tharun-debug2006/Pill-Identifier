"""Official C3PI dataset availability report.

This module never downloads anything.  It inspects the canonical NLM resource
inventory, checks which pieces are already present locally, and reports disk
requirements so a full download can be planned safely.

Run::

    python dataset_catalog.py
    python dataset_catalog.py --check-remote --json dataset_availability.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    DATASETS_DIR,
    METADATA_DIR,
    REFERENCE_DIR,
    ROOT_DIR,
    SAMPLE_DIR,
    TRAINING_DIR,
)

BASE_URL = "https://data.lhncbc.nlm.nih.gov/public/Pills"
CATALOG_URL = (
    "https://catalog.data.gov/dataset/"
    "computational-photography-project-for-pill-identification-c3pi"
)
PROJECT_URL = (
    "https://lhncbc.nlm.nih.gov/project/"
    "c3pi-computational-photography-project-pill-identification"
)
LICENSE = "ODC Open Database License (ODbL) - http://opendefinition.org/licenses/odc-odbl/"


@dataclass
class Resource:
    key: str
    name: str
    url: str
    local_dir: Path
    expected_bytes: int | None
    kind: str
    description: str
    extraction_bytes: int | None = None
    requires_approval: bool = False
    files: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["local_dir"] = str(self.local_dir)
        data["url"] = self.url
        return data


REFERENCE_METADATA_FILES = [
    ("directory_consumer_grade_images.txt", 15903982),
    ("directory_consumer_grade_images.xlsx", 7002006),
    ("directory_of_images.txt", 15903982),
    ("directory_of_images.xlsx", 7001609),
    ("directory_reference_images.xls", 5338624),
    ("rximage.MD5", None),
    ("RxImageImageLayouts.docx", 5818243),
]


def default_resources() -> list[Resource]:
    return [
        Resource(
            key="sample",
            name="C3PI sample data",
            url=f"{BASE_URL}/sampleData.zip",
            local_dir=SAMPLE_DIR,
            expected_bytes=517_235_426,
            extraction_bytes=520_000_000,
            kind="zip",
            description=(
                "One pill (NDC 00781-2823-13) with consumer and reference "
                "images. Safe validation set and the project default."
            ),
        ),
        Resource(
            key="reference",
            name="Reference images (rximage)",
            url=f"{BASE_URL}/rximage.zip",
            local_dir=REFERENCE_DIR,
            expected_bytes=7_344_200_543,
            extraction_bytes=8_200_000_000,
            kind="zip",
            description=(
                ">4000 high-quality reference pill images at six resolutions "
                "plus associated RxImage metadata. These are the only images "
                "used for the visual gallery."
            ),
        ),
        Resource(
            key="metadata",
            name="Directory / metadata tables",
            url=f"{BASE_URL}/",
            local_dir=METADATA_DIR,
            expected_bytes=sum(
                size for _name, size in REFERENCE_METADATA_FILES if size
            ),
            extraction_bytes=None,
            kind="files",
            description=(
                "Reference and consumer directory tables, layout examples and "
                "MD5 checksums. Small enough to download first."
            ),
            files=[
                {
                    "name": name,
                    "url": f"{BASE_URL}/{name}",
                    "expected_bytes": size,
                }
                for name, size in REFERENCE_METADATA_FILES
            ],
        ),
        Resource(
            key="training",
            name="Consumer-grade training images",
            url=f"{BASE_URL}/",
            local_dir=TRAINING_DIR,
            expected_bytes=2_600_000_000_000,
            extraction_bytes=None,
            kind="discs",
            requires_approval=True,
            description=(
                "133,000+ consumer-grade images in 110 PillProjectDiscN "
                "folders. Up to ~2.6 TB on disk; never download without "
                "explicit approval. Used for training/evaluation only, not "
                "for the gallery."
            ),
        ),
    ]


def directory_size(path: Path) -> tuple[int, int]:
    """Return ``(file_count, total_bytes)`` under ``path``."""
    if not path.is_dir():
        return 0, 0
    count = 0
    total = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        try:
            total += item.stat().st_size
            count += 1
        except OSError:
            continue
    return count, total


def remote_size(url: str, timeout: float = 20.0) -> dict[str, Any]:
    """HEAD a URL and return status/size without downloading the body."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            return {
                "ok": True,
                "status": int(getattr(response, "status", 200)),
                "content_length": int(length) if length else None,
                "content_type": response.headers.get("Content-Type"),
                "accept_ranges": response.headers.get("Accept-Ranges"),
            }
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def _gb(value: int | None) -> str:
    if value is None:
        return "unknown"
    return f"{value / 1_000_000_000:.2f} GB"


def build_availability_report(check_remote: bool = False) -> dict[str, Any]:
    resources = default_resources()
    free_bytes = shutil.disk_usage(ROOT_DIR).free

    resource_reports: list[dict[str, Any]] = []
    for resource in resources:
        file_count, local_bytes = directory_size(resource.local_dir)
        item = resource.as_dict()
        item["local_file_count"] = file_count
        item["local_bytes"] = local_bytes
        item["present"] = file_count > 0
        if check_remote and resource.key != "training":
            item["remote"] = remote_size(resource.url)
        elif check_remote and resource.key == "training":
            item["remote"] = remote_size(f"{BASE_URL}/index.html")
        resource_reports.append(item)

    reference_metadata = []
    for name, expected in REFERENCE_METADATA_FILES:
        candidates = list(METADATA_DIR.glob(name)) if METADATA_DIR.is_dir() else []
        if not candidates and SAMPLE_DIR.is_dir():
            candidates = list(SAMPLE_DIR.rglob(name))
        path = candidates[0] if candidates else None
        reference_metadata.append(
            {
                "name": name,
                "url": f"{BASE_URL}/{name}",
                "expected_bytes": expected,
                "local_path": str(path) if path else None,
                "present": path is not None,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "catalog_url": CATALOG_URL,
        "project_url": PROJECT_URL,
        "base_url": BASE_URL,
        "license": LICENSE,
        "notes": [
            "C3PI was sunset in 2018; no new images or identifier updates.",
            "Images and metadata are for research and development only.",
            "Visual similarity is not a chemical verification.",
            "Reference images form the gallery; consumer/training images are "
            "evaluation data and must not leak into the gallery.",
            "Large downloads require explicit user approval.",
        ],
        "paths": {
            "datasets_root": str(DATASETS_DIR),
            "sample": str(SAMPLE_DIR),
            "reference": str(REFERENCE_DIR),
            "training": str(TRAINING_DIR),
            "metadata": str(METADATA_DIR),
        },
        "disk": {
            "free_bytes": free_bytes,
            "free_gb": round(free_bytes / 1_000_000_000, 2),
        },
        "resources": resource_reports,
        "reference_metadata": reference_metadata,
    }


def print_report(report: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("C3PI DATASET AVAILABILITY REPORT")
    print("=" * 78)
    print(f"Generated       : {report['generated_at']}")
    print(f"Catalogue       : {report['catalog_url']}")
    print(f"License         : {report['license']}")
    print(f"Free disk       : {report['disk']['free_gb']:.2f} GB")
    print("-" * 78)
    for item in report["resources"]:
        print(f"{item['name']}  [{item['key']}]")
        print(f"  URL           : {item['url']}")
        print(f"  Local folder  : {item['local_dir']}")
        print(
            f"  Local size    : {item['local_file_count']} files, "
            f"{_gb(item['local_bytes'])}"
        )
        print(f"  Download size : {_gb(item['expected_bytes'])}")
        print(f"  Disk required : {_gb(item['extraction_bytes'])}")
        print(f"  Present       : {'yes' if item['present'] else 'no'}")
        if item.get("requires_approval"):
            print("  Approval      : REQUIRED before download (large dataset)")
        remote = item.get("remote")
        if remote:
            if remote.get("ok"):
                print(
                    "  Remote check  : ok "
                    f"(HTTP {remote.get('status')}, "
                    f"{_gb(remote.get('content_length'))})"
                )
            else:
                print(f"  Remote check  : failed ({remote.get('error')})")
        print(f"  Notes         : {item['description']}")
        print("-" * 78)
    print("Reference metadata files:")
    for item in report["reference_metadata"]:
        state = "present" if item["present"] else "missing"
        print(
            f"  {item['name']:<42} {state:<8} "
            f"{_gb(item['expected_bytes'])}"
        )
    print("=" * 78)
    print("No data was downloaded by this report.\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report official C3PI resource availability (no downloads)."
    )
    parser.add_argument(
        "--check-remote",
        action="store_true",
        help="HEAD the official URLs to confirm they are reachable",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Write the report as JSON to this path",
    )
    args = parser.parse_args()

    report = build_availability_report(check_remote=args.check_remote)
    print_report(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        print(f"JSON report written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
