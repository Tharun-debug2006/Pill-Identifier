"""Resumable, verifiable C3PI downloader.

Safety model
------------
* Nothing is downloaded unless ``--download`` is passed.
* Large resources (reference images, training images) additionally require
  ``--confirm-large``.
* Existing files are never overwritten.  Partial downloads use ``.part`` files
  and resume with HTTP Range requests.
* ZIP archives are size-checked, optionally CRC-checked, and extracted with
  path-traversal protection.  Existing extracted files are skipped.
* Every action is recorded in ``datasets/C3PI/download_manifest.json``.

Examples::

    python dataset_downloader.py --list
    python dataset_downloader.py --resource metadata --download
    python dataset_downloader.py --resource sample --download --verify
    python dataset_downloader.py --resource reference --download --confirm-large
    python dataset_downloader.py --resource training --discs 1-3 --download --confirm-large
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    DATASETS_DIR,
    DOWNLOAD_MANIFEST_PATH,
    METADATA_DIR,
    REFERENCE_DIR,
    SAMPLE_DIR,
    TRAINING_DIR,
)
from src.dataset_catalog import BASE_URL, default_resources

USER_AGENT = "PillIdentifier-C3PI-Downloader/1.0 (+research; contact local operator)"
CHUNK_SIZE = 1024 * 1024
LARGE_THRESHOLD_BYTES = 1_000_000_000  # 1 GB


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def human_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    for unit in units:
        if size < 1000 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1000.0
    return f"{size:.2f} TB"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    digest = hashlib.md5()  # noqa: S324 - official checksum file uses MD5
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
class Manifest:
    """Atomic JSON manifest of downloads and extractions."""

    def __init__(self, path: Path | str = DOWNLOAD_MANIFEST_PATH) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "base_url": BASE_URL,
            "resources": {},
        }
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data.update(loaded)
                    self.data.setdefault("resources", {})
            except (OSError, ValueError):
                pass

    def update(self, key: str, **values: Any) -> dict[str, Any]:
        entry = self.data["resources"].setdefault(key, {})
        entry.update(values)
        entry["updated_at"] = _utc_now()
        self.data["updated_at"] = entry["updated_at"]
        self.save()
        return entry

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temp.write_text(
            json.dumps(self.data, indent=2, default=str), encoding="utf-8"
        )
        os.replace(temp, self.path)


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
def download_file(
    url: str,
    target: Path | str,
    *,
    expected_bytes: int | None = None,
    resume: bool = True,
    timeout: float = 120.0,
    max_bytes: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Download ``url`` to ``target``, resuming a ``.part`` file when possible.

    Existing completed files are never overwritten.  A size mismatch leaves the
    partial file in place so the next run can resume.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")

    if target.exists():
        actual = target.stat().st_size
        if expected_bytes is None or actual == expected_bytes:
            return {
                "status": "present",
                "path": str(target),
                "bytes": actual,
            }
        raise FileExistsError(
            f"{target} exists with {actual} bytes but {expected_bytes} were "
            "expected. It is never overwritten automatically; move it aside "
            "and re-run."
        )

    if max_bytes is not None and expected_bytes is not None and expected_bytes > max_bytes:
        return {
            "status": "skipped-too-large",
            "path": str(target),
            "bytes": expected_bytes,
            "reason": f"exceeds --max-bytes ({max_bytes})",
        }

    start = 0
    if part.exists():
        if resume:
            start = part.stat().st_size
            if expected_bytes is not None and start >= expected_bytes:
                # A complete .part can be promoted if it matches exactly.
                if start == expected_bytes:
                    os.replace(part, target)
                    return {
                        "status": "completed-from-part",
                        "path": str(target),
                        "bytes": start,
                    }
                part.unlink()
                start = 0
        else:
            part.unlink()
            start = 0

    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)

    if show_progress:
        print(f"  GET {url}")
        if start:
            print(f"      resuming at {human_bytes(start)}")

    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and start:
            # Range not satisfiable: the part is probably already complete.
            os.replace(part, target)
            return {"status": "completed-from-part", "path": str(target), "bytes": start}
        raise

    with response:
        status = int(getattr(response, "status", 200))
        mode = "ab" if start and status == 206 else "wb"
        if mode == "wb":
            start = 0

        total = expected_bytes
        content_length = response.headers.get("Content-Length")
        if total is None and content_length:
            total = start + int(content_length)

        downloaded = start
        last_report = 0.0
        with part.open(mode) as handle:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if max_bytes is not None and downloaded > max_bytes:
                    handle.close()
                    raise RuntimeError(
                        f"Download exceeded --max-bytes ({max_bytes}); "
                        f"partial file kept at {part}"
                    )
                if show_progress and time.time() - last_report >= 2.0:
                    if total:
                        percent = 100.0 * downloaded / total
                        print(
                            f"      {human_bytes(downloaded)} / {human_bytes(total)} "
                            f"({percent:.1f}%)"
                        )
                    else:
                        print(f"      {human_bytes(downloaded)}")
                    last_report = time.time()

    actual = part.stat().st_size
    if expected_bytes is not None and actual != expected_bytes:
        raise ValueError(
            f"Size mismatch for {url}: got {actual} bytes, expected "
            f"{expected_bytes}. Partial file kept at {part} for resume."
        )

    os.replace(part, target)
    if show_progress:
        print(f"      saved {human_bytes(actual)} -> {target}")
    return {"status": "downloaded", "path": str(target), "bytes": actual}


def verify_zip(path: Path | str) -> dict[str, Any]:
    """Check ZIP integrity (CRC) and return entry statistics."""
    path = Path(path)
    if not path.is_file():
        return {"ok": False, "error": "file not found", "path": str(path)}
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            bad = archive.testzip()
    except (zipfile.BadZipFile, OSError) as exc:
        return {"ok": False, "error": str(exc), "path": str(path)}
    return {
        "ok": bad is None,
        "path": str(path),
        "entries": len(names),
        "bad_member": bad,
        "bytes": path.stat().st_size,
    }


def _safe_member_target(destination: Path, member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"absolute path in archive: {member_name}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(f"path traversal in archive: {member_name}")
    target = (destination / Path(*parts)).resolve()
    if target != destination and destination not in target.parents:
        raise ValueError(f"path escapes destination: {member_name}")
    return target


def safe_extract_zip(
    zip_path: Path | str,
    destination: Path | str,
    *,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Extract a ZIP without overwriting existing files or escaping ``destination``."""
    zip_path = Path(zip_path)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped = 0
    rejected: list[str] = []
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        for index, info in enumerate(infos, start=1):
            try:
                target = _safe_member_target(destination, info.filename)
            except ValueError as exc:
                rejected.append(str(exc))
                continue

            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:  # symlink entry
                rejected.append(f"symlink entry skipped: {info.filename}")
                continue

            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                skipped += 1
                continue
            try:
                with archive.open(info) as source, target.open("xb") as handle:
                    shutil.copyfileobj(source, handle, CHUNK_SIZE)
                extracted += 1
            except FileExistsError:
                skipped += 1

            if show_progress and (index % 500 == 0 or index == len(infos)):
                print(f"      extracted {index}/{len(infos)} entries")

    return {
        "destination": str(destination),
        "extracted": extracted,
        "skipped_existing": skipped,
        "rejected": rejected,
        "entries": len(infos),
    }


# ---------------------------------------------------------------------------
# Resource operations
# ---------------------------------------------------------------------------
def _disk_check(required: int, label: str) -> None:
    anchor = DATASETS_DIR
    while not anchor.exists() and anchor.parent != anchor:
        anchor = anchor.parent
    free = shutil.disk_usage(anchor).free
    if required and free < required:
        raise RuntimeError(
            f"Not enough free disk for {label}: need about "
            f"{human_bytes(required)}, only {human_bytes(free)} available."
        )


def _zip_target(resource_key: str) -> tuple[Path, Path]:
    """Return ``(archive_path, extract_dir)`` for an archived resource."""
    if resource_key == "sample":
        return SAMPLE_DIR / "sampleData.zip", SAMPLE_DIR
    if resource_key == "reference":
        return REFERENCE_DIR / "rximage.zip", REFERENCE_DIR
    raise ValueError(f"{resource_key} is not an archive")


def download_archive(
    resource: Any,
    *,
    manifest: Manifest,
    verify: bool,
    extract: bool,
    resume: bool,
    show_progress: bool,
) -> dict[str, Any]:
    archive_path, extract_dir = _zip_target(resource.key)
    # The server is authoritative; the catalogue size is only a fallback.
    server_expected = remote_content_length(resource.url, timeout=60.0)
    expected = server_expected or resource.expected_bytes
    required = (expected or 0) + (resource.extraction_bytes or 0)
    _disk_check(required, resource.name)

    result = download_file(
        resource.url,
        archive_path,
        expected_bytes=expected,
        resume=resume,
        show_progress=show_progress,
    )

    verification = None
    if verify and archive_path.is_file():
        print(f"  verifying ZIP integrity: {archive_path}")
        verification = verify_zip(archive_path)
        if not verification.get("ok"):
            manifest.update(
                resource.key,
                archive=str(archive_path),
                download=result,
                verification=verification,
                status="verification-failed",
            )
            raise RuntimeError(
                f"ZIP verification failed for {archive_path}: "
                f"{verification.get('error') or verification.get('bad_member')}"
            )

    extraction = None
    if extract and archive_path.is_file():
        print(f"  extracting (never overwriting) -> {extract_dir}")
        extraction = safe_extract_zip(
            archive_path, extract_dir, show_progress=show_progress
        )

    entry = manifest.update(
        resource.key,
        archive=str(archive_path),
        download=result,
        verification=verification,
        extraction=extraction,
        status="complete",
        size_bytes=archive_path.stat().st_size if archive_path.is_file() else None,
        sha256=_sha256(archive_path) if archive_path.is_file() else None,
    )
    return entry


def remote_content_length(url: str, timeout: float = 30.0) -> int | None:
    """Return the server's authoritative Content-Length, or ``None``.

    The static catalogue sizes are a useful estimate but the server is the
    authority for a metadata file.  Using HEAD here prevents a stale catalogue
    value from rejecting a complete official download.
    """
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = response.headers.get("Content-Length")
            return int(value) if value else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def download_metadata(
    resource: Any,
    *,
    manifest: Manifest,
    resume: bool,
    show_progress: bool,
) -> dict[str, Any]:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for item in resource.files:
        target = METADATA_DIR / item["name"]
        expected = item.get("expected_bytes")
        server_expected = remote_content_length(item["url"])
        if server_expected is not None:
            expected = server_expected
        result = download_file(
            item["url"],
            target,
            expected_bytes=expected,
            resume=resume,
            show_progress=show_progress,
        )
        results.append(
            {
                **item,
                "expected_bytes": expected,
                "catalogue_bytes": item.get("expected_bytes"),
                "result": result,
            }
        )
    entry = manifest.update(
        resource.key,
        files=results,
        status="complete",
        size_bytes=sum(
            Path(item["result"]["path"]).stat().st_size
            for item in results
            if Path(item["result"]["path"]).is_file()
        ),
    )
    return entry


# ---------------------------------------------------------------------------
# Training discs
# ---------------------------------------------------------------------------
def parse_discs(value: str, maximum: int = 110) -> list[int]:
    """Parse ``all`` or a comma/range list such as ``1-5,8,10-12``."""
    if value.strip().lower() == "all":
        return list(range(1, maximum + 1))
    discs: set[int] = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                start, end = end, start
            discs.update(range(start, end + 1))
        else:
            discs.add(int(token))
    invalid = [disc for disc in discs if disc < 1 or disc > maximum]
    if invalid:
        raise ValueError(f"Disc numbers out of range 1-{maximum}: {invalid}")
    return sorted(discs)


def _fetch_text(url: str, timeout: float = 60.0) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def list_remote_files(url: str) -> list[str]:
    """Return file names from a simple Apache/nginx index page."""
    text = _fetch_text(url)
    names = set()
    for match in re.finditer(r'href="([^"]+)"', text, flags=re.I):
        name = match.group(1)
        if name.startswith(("?", "#", "/", "../")):
            continue
        if name.endswith("/"):
            continue
        names.add(name.split("?")[0])
    return sorted(names)


def download_discs(
    discs: list[int],
    *,
    manifest: Manifest,
    resume: bool,
    max_bytes: int | None,
    show_progress: bool,
) -> dict[str, Any]:
    """Download the image files of selected PillProjectDiscN folders."""
    root_url = f"{BASE_URL}"
    total_started = time.time()
    per_disc: list[dict[str, Any]] = []
    total_bytes = 0

    for disc in discs:
        disc_name = f"PillProjectDisc{disc}"
        images_url = f"{root_url}/{disc_name}/images/"
        try:
            names = list_remote_files(images_url)
        except (urllib.error.URLError, OSError) as exc:
            per_disc.append({"disc": disc, "error": str(exc)})
            continue

        downloaded = 0
        skipped = 0
        failed: list[dict[str, str]] = []
        for name in names:
            if max_bytes is not None and total_bytes >= max_bytes:
                break
            url = f"{images_url}{name}"
            target = TRAINING_DIR / disc_name / "images" / name
            try:
                result = download_file(
                    url,
                    target,
                    resume=resume,
                    max_bytes=(
                        None
                        if max_bytes is None
                        else max(0, max_bytes - total_bytes)
                    ),
                    show_progress=show_progress,
                )
                if result["status"] == "downloaded":
                    downloaded += 1
                    total_bytes += int(result.get("bytes") or 0)
                else:
                    skipped += 1
            except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
                failed.append({"name": name, "error": str(exc)})

        per_disc.append(
            {
                "disc": disc,
                "files_found": len(names),
                "downloaded": downloaded,
                "existing": skipped,
                "failed": failed,
            }
        )
        manifest.update(
            "training",
            discs=per_disc,
            status="in-progress",
            total_bytes=total_bytes,
            elapsed_seconds=round(time.time() - total_started, 1),
        )

    entry = manifest.update(
        "training",
        discs=per_disc,
        status="complete",
        total_bytes=total_bytes,
        elapsed_seconds=round(time.time() - total_started, 1),
    )
    return entry


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _resource_by_key(key: str) -> Any:
    for resource in default_resources():
        if resource.key == key:
            return resource
    raise KeyError(key)


def print_resources() -> None:
    print("\n" + "=" * 78)
    print("C3PI DOWNLOAD RESOURCES")
    print("=" * 78)
    for resource in default_resources():
        approval = "  [REQUIRES --confirm-large]" if resource.requires_approval else ""
        print(f"{resource.key:<10} {resource.name}{approval}")
        print(f"  URL          : {resource.url}")
        print(f"  Download     : {human_bytes(resource.expected_bytes)}")
        print(f"  Disk needed  : {human_bytes(resource.extraction_bytes)}")
        print(f"  Destination  : {resource.local_dir}")
        print(f"  Notes        : {resource.description}")
        print("-" * 78)
    print("Add --download to start. Nothing is downloaded by default.\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resumable C3PI resource downloader (dry-run by default)."
    )
    parser.add_argument("--list", action="store_true", help="List resources and exit")
    parser.add_argument(
        "--resource",
        choices=["sample", "reference", "metadata", "training", "all"],
        help="Resource to download",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Actually download (without this flag only a plan is printed)",
    )
    parser.add_argument(
        "--confirm-large",
        action="store_true",
        help="Confirm multi-GB downloads (required for reference/training)",
    )
    parser.add_argument(
        "--extract",
        dest="extract",
        action="store_true",
        default=True,
        help="Extract ZIP resources after download (default: on)",
    )
    parser.add_argument(
        "--no-extract",
        dest="extract",
        action="store_false",
        help="Download ZIPs without extracting",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify ZIP CRC integrity after download",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Discard partial .part files and restart downloads",
    )
    parser.add_argument(
        "--discs",
        default="1",
        help="Training discs to fetch: 'all' or e.g. '1-5,8' (default: 1)",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Hard cap on bytes downloaded in this run",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DOWNLOAD_MANIFEST_PATH,
        help="Manifest JSON path",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Less progress output",
    )
    args = parser.parse_args()

    if args.list or not args.resource:
        print_resources()
        return 0

    manifest = Manifest(args.manifest)
    show_progress = not args.quiet

    if args.resource == "all":
        keys = ["metadata", "sample", "reference"]
    else:
        keys = [args.resource]

    large_keys = [
        key
        for key in keys
        if (
            lambda item: item.requires_approval or (item.expected_bytes or 0) >= LARGE_THRESHOLD_BYTES
        )(_resource_by_key(key))
    ]

    print("\n" + "=" * 78)
    print("C3PI DOWNLOAD PLAN")
    print("=" * 78)
    for key in keys:
        resource = _resource_by_key(key)
        print(
            f"{key:<10} {human_bytes(resource.expected_bytes):>12}  -> {resource.local_dir}"
        )
    if large_keys:
        print(
            "Large resources in this plan: " + ", ".join(large_keys)
        )
        if not args.confirm_large:
            print(
                "\nRefusing to download large resources without --confirm-large.\n"
                "Re-run with --confirm-large after checking free disk space."
            )
            return 2

    if not args.download:
        print("\nDry run only. Add --download to start.\n")
        return 0

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    for key in keys:
        resource = _resource_by_key(key)
        print(f"\n[{key}] {resource.name}")
        if resource.kind == "zip":
            download_archive(
                resource,
                manifest=manifest,
                verify=args.verify,
                extract=args.extract,
                resume=args.resume,
                show_progress=show_progress,
            )
        elif resource.kind == "files":
            download_metadata(
                resource,
                manifest=manifest,
                resume=args.resume,
                show_progress=show_progress,
            )
        elif resource.kind == "discs":
            discs = parse_discs(args.discs)
            print(f"  discs: {discs[0]}..{discs[-1]} ({len(discs)} selected)")
            download_discs(
                discs,
                manifest=manifest,
                resume=args.resume,
                max_bytes=args.max_bytes,
                show_progress=show_progress,
            )

    print("\nDownload complete. Manifest:")
    print(f"  {manifest.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
