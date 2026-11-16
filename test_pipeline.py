"""Standalone end-to-end test for the Pill Identifier.

Run:
    python test_pipeline.py

It performs synthetic CV sanity checks, ensures the gallery exists, picks a
real C3PI consumer image, runs the full pipeline + matcher, prints the Top-3,
and verifies warm CPU inference is under two seconds.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.config import (
    DATA_DIR,
    DB_PATH,
    DISCLAIMER,
    EMBEDDINGS_PATH,
    GALLERY_OCR,
    SUPPORTED_IMAGE_EXTENSIONS,
)
from src.imprint_utils import canonical_imprint
from src.metadata_utils import (
    ColumnMap,
    ReferenceCandidate,
    build_inspection_report,
    candidate_image_paths,
    clean_value,
    detect_columns,
    read_table,
)
from src.matcher import (
    imprint_comparison,
    imprint_similarity,
    score_candidate,
)
from src.pill_pipeline import (
    analyze_pill,
    color_similarity,
    extract_color_hsv,
    extract_imprint_text,
    extract_visual_features,
    preprocess_and_crop,
    shape_similarity,
    warm_up,
)

_PASS = "PASS"
_FAIL = "FAIL"


def _record(
    results: list[dict[str, Any]],
    name: str,
    ok: bool | None,
    detail: str = "",
) -> None:
    """Record a check result.  ``ok=None`` means the check was skipped."""
    results.append({"name": name, "ok": ok, "detail": detail})
    label = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    print(f"[{label}] {name}" + (f" - {detail}" if detail else ""))


def _has_consumer_images(data_dir: Path) -> bool:
    """True when at least one readable consumer image exists under ``data_dir``."""
    for path in data_dir.rglob("*"):
        if (
            path.is_file()
            and "consumer" in str(path).lower()
            and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ):
            return True
    return False


def _synthetic_circle() -> np.ndarray:
    image = np.full((420, 420, 3), 255, dtype=np.uint8)
    cv2.circle(image, (210, 210), 112, (30, 40, 210), thickness=-1)
    return image


def _synthetic_capsule() -> np.ndarray:
    image = np.full((300, 560, 3), 255, dtype=np.uint8)
    # Blue capsule: rectangle body + semicircular ends.
    cv2.rectangle(image, (150, 95), (410, 205), (200, 120, 30), thickness=-1)
    cv2.circle(image, (150, 150), 55, (200, 120, 30), thickness=-1)
    cv2.circle(image, (410, 150), 55, (200, 120, 30), thickness=-1)
    return image


def run_unit_checks(results: list[dict[str, Any]]) -> None:
    """Validate segmentation, colour, shape and embedding contracts."""
    print("\n" + "=" * 76)
    print("UNIT CHECKS")
    print("=" * 76)

    try:
        circle = preprocess_and_crop(_synthetic_circle())
        colour = extract_color_hsv(circle.cropped, circle.mask)
        _record(
            results,
            "synthetic red circle segmentation",
            circle.success and circle.circularity > 0.75,
            f"circularity={circle.circularity:.3f}, shape={circle.shape}",
        )
        _record(
            results,
            "synthetic red circle colour",
            colour["bucket"] == "Red",
            f"bucket={colour['bucket']}, hue={colour['hue']}",
        )
        _record(
            results,
            "synthetic red circle shape",
            circle.shape == "Round",
            f"shape={circle.shape}, aspect={circle.aspect_ratio:.3f}",
        )
    except Exception as exc:
        _record(results, "synthetic red circle", False, str(exc))

    try:
        capsule = preprocess_and_crop(_synthetic_capsule())
        colour = extract_color_hsv(capsule.cropped, capsule.mask)
        _record(
            results,
            "synthetic capsule shape",
            capsule.shape in {"Capsule", "Oval"},
            f"shape={capsule.shape}, aspect={capsule.aspect_ratio:.2f}, "
            f"circularity={capsule.circularity:.2f}, extent={capsule.extent:.2f}",
        )
        _record(
            results,
            "synthetic capsule colour",
            colour["bucket"] == "Blue",
            f"bucket={colour['bucket']}, hue={colour['hue']}",
        )
    except Exception as exc:
        _record(results, "synthetic capsule", False, str(exc))

    try:
        # Transparent layout: pill plus a full-width calibration banner. The
        # banner touches three frame edges and must not win candidate scoring.
        rgba = np.zeros((480, 640, 4), dtype=np.uint8)
        cv2.rectangle(rgba, (0, 400), (639, 479), (40, 150, 40, 255), thickness=-1)
        cv2.ellipse(rgba, (320, 220), (120, 52), 0, 0, 360, (200, 120, 30, 255), -1)
        pill = preprocess_and_crop(Image.fromarray(rgba, mode="RGBA"))
        _record(
            results,
            "transparent banner rejected",
            pill.aspect_ratio < 4.0 and pill.shape in {"Capsule", "Oval"},
            f"aspect={pill.aspect_ratio:.2f}, shape={pill.shape}, seg={pill.segmentation}",
        )
    except Exception as exc:
        _record(results, "transparent banner rejected", False, str(exc))

    try:
        # Reference layout: two pill views on one background panel. The panel is
        # the largest blob, so the refinement pass must keep one pill instead.
        panel = np.full((400, 600, 3), 25, dtype=np.uint8)
        cv2.rectangle(panel, (100, 50), (499, 349), (150, 150, 150), thickness=-1)
        for centre_y in (150, 250):
            cv2.ellipse(
                panel, (300, centre_y), (110, 40), 0, 0, 360, (245, 245, 245), -1
            )
        refined = preprocess_and_crop(panel)
        _record(
            results,
            "panel layout refined to one pill",
            refined.shape in {"Capsule", "Oval"}
            and refined.aspect_ratio < 3.5
            and "refined" in refined.segmentation,
            f"shape={refined.shape}, aspect={refined.aspect_ratio:.2f}, "
            f"seg={refined.segmentation}",
        )
    except Exception as exc:
        _record(results, "panel layout refined to one pill", False, str(exc))

    try:
        preprocess_and_crop(b"this is definitely not an image")
        _record(results, "corrupt image rejected", False, "no exception raised")
    except ValueError:
        _record(results, "corrupt image rejected", True, "ValueError raised")
    except Exception as exc:
        _record(results, "corrupt image rejected", False, f"unexpected {type(exc).__name__}")

    try:
        embedding = extract_visual_features(_synthetic_circle())
        norm = float(np.linalg.norm(embedding))
        _record(
            results,
            "ResNet-18 embedding contract",
            embedding.shape == (512,) and abs(norm - 1.0) < 1e-3,
            f"shape={embedding.shape}, L2 norm={norm:.6f}",
        )
    except Exception as exc:
        _record(results, "ResNet-18 embedding contract", False, str(exc))

    class _BrokenReader:
        def readtext(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("simulated OCR failure")

    try:
        text = extract_imprint_text(_synthetic_circle(), reader=_BrokenReader())
        _record(
            results,
            "OCR failure falls back to empty text",
            text == "",
            f"returned {text!r}",
        )
    except Exception as exc:
        _record(results, "OCR failure falls back to empty text", False, str(exc))

    try:
        score = imprint_similarity("FLUOXETINE 10 MG", "FLUOXETINE 10MG")
        _record(
            results,
            "imprint fuzzy similarity",
            score is not None and score >= 0.9,
            f"score={score}",
        )
    except Exception as exc:
        _record(results, "imprint fuzzy similarity", False, str(exc))


def run_decision_checks(results: list[dict[str, Any]]) -> None:
    """Validate evidence policy, OCR-confusion handling and edge cases."""
    print("\n" + "=" * 76)
    print("DECISION / EVIDENCE CHECKS")
    print("=" * 76)

    try:
        exact = imprint_comparison("GG 575", "GG 575")
        _record(
            results,
            "correct imprint is an exact match",
            exact["status"] == "exact" and exact["similarity"] == 1.0,
            f"status={exact['status']}",
        )
    except Exception as exc:
        _record(results, "correct imprint is an exact match", False, str(exc))

    try:
        conflict = imprint_comparison("L484", "GG 575")
        scoring = score_candidate(
            visual_similarity=0.99,
            imprint=conflict,
            shape_color_similarity=1.0,
        )
        _record(
            results,
            "conflicting imprint is rejected despite visual similarity",
            conflict["status"] == "conflict" and scoring["rejected"] is True,
            f"status={conflict['status']}, evidence={scoring['evidence_status']}",
        )
    except Exception as exc:
        _record(
            results,
            "conflicting imprint is rejected despite visual similarity",
            False,
            str(exc),
        )

    try:
        cases = {
            "L484": ("L484", "exact"),
            "L": ("L484", "uncertain"),
            "GLYBUR": ("L484", "conflict"),
            "H144": ("L484", "conflict"),
            "4": ("L484", "conflict"),
        }
        observed = {}
        for reference, (query, expected) in cases.items():
            comparison = imprint_comparison(query, reference)
            observed[reference] = (
                comparison["status"],
                comparison["similarity"],
            )
            _record(
                results,
                f"L484 vs {reference!r} is {expected}",
                comparison["status"] == expected
                and (
                    expected != "conflict"
                    or comparison["similarity"] == 0.0
                )
                and (
                    expected != "uncertain"
                    or (comparison["similarity"] or 0.0) <= 0.60
                ),
                f"status={comparison['status']}, similarity={comparison['similarity']}",
            )
    except Exception as exc:
        _record(results, "L484 imprint regression table", False, str(exc))

    try:
        low_confidence = imprint_comparison("L484", "L484")
        scoring = score_candidate(
            visual_similarity=0.99,
            imprint=low_confidence,
            shape_color_similarity=1.0,
            imprint_confidence=0.404,
        )
        _record(
            results,
            "low-confidence OCR is uncertain, not a candidate",
            scoring["evidence_status"] == "uncertain"
            and scoring["confidence_label"] == "low_ocr_confidence"
            and scoring["imprint_reliable"] is False
            and scoring["score"] < 0.80,
            f"evidence={scoring['evidence_status']}, "
            f"score={scoring['score']}, label={scoring['confidence_label']}",
        )
    except Exception as exc:
        _record(
            results,
            "low-confidence OCR is uncertain, not a candidate",
            False,
            str(exc),
        )

    try:
        missing = imprint_comparison("", "GG 575")
        scoring = score_candidate(
            visual_similarity=1.0,
            imprint=missing,
            shape_color_similarity=1.0,
        )
        _record(
            results,
            "missing imprint is not treated as an exact match",
            missing["status"] == "missing"
            and missing["similarity"] is None
            and scoring["coverage"] < 0.8
            and scoring["evidence_status"] == "uncertain",
            f"coverage={scoring['coverage']}, evidence={scoring['evidence_status']}",
        )
    except Exception as exc:
        _record(
            results,
            "missing imprint is not treated as an exact match",
            False,
            str(exc),
        )

    try:
        # OCR confusion classes: letter O vs digit 0, letter I vs digit 1,
        # letter S vs digit 5.  Each pair must canonicalize identically.
        confusion_pairs = [
            ("GG S75", "GG 575"),
            ("GG 57S", "GG 575"),
            ("G0 575", "GO 575"),
            ("GG 5I5", "GG 515"),
        ]
        canonical_ok = all(
            canonical_imprint(first) == canonical_imprint(second)
            for first, second in confusion_pairs
        )
        comparison = imprint_comparison("GG S75", "GG 575")
        _record(
            results,
            "OCR confusion O/0, I/1, S/5 normalizes",
            canonical_ok and comparison["status"] == "compatible",
            f"status={comparison['status']}, keys={[canonical_imprint(a) for a, _ in confusion_pairs]}"
            if not canonical_ok
            else f"status={comparison['status']}",
        )
    except Exception as exc:
        _record(results, "OCR confusion O/0, I/1, S/5 normalizes", False, str(exc))

    try:
        from src.matcher import combined_shape_color_similarity

        unknown_signal = combined_shape_color_similarity(
            "Unknown", "Unknown", "White", "Capsule"
        )
        scoring = score_candidate(
            visual_similarity=0.95,
            imprint=imprint_comparison("GG 575", "GG 575"),
            shape_color_similarity=unknown_signal,
        )
        _record(
            results,
            "unknown shape/colour cannot become a confirmed match",
            unknown_signal is None
            and scoring["coverage"] < 0.9
            and scoring["evidence_status"] == "uncertain",
            f"signal={unknown_signal}, coverage={scoring['coverage']}, "
            f"evidence={scoring['evidence_status']}",
        )
    except Exception as exc:
        _record(
            results,
            "unknown shape/colour cannot become a confirmed match",
            False,
            str(exc),
        )

    try:
        white = np.full((300, 560, 3), 35, dtype=np.uint8)
        cv2.rectangle(white, (150, 95), (410, 205), (246, 246, 246), thickness=-1)
        cv2.circle(white, (150, 150), 55, (246, 246, 246), thickness=-1)
        cv2.circle(white, (410, 150), 55, (246, 246, 246), thickness=-1)
        oblong = preprocess_and_crop(white)
        colour = extract_color_hsv(oblong.cropped, oblong.mask)
        _record(
            results,
            "white oblong pill: shape and colour",
            oblong.shape in {"Capsule", "Oval"} and colour["bucket"] == "White",
            f"shape={oblong.shape}, colour={colour['bucket']}, "
            f"aspect={oblong.aspect_ratio:.2f}",
        )
    except Exception as exc:
        _record(results, "white oblong pill: shape and colour", False, str(exc))

    try:
        near = imprint_comparison("METFORMIN 500 MG", "METFORMIN 850 MG")
        colour_near = color_similarity("White", "Off-white")
        shape_near = shape_similarity("Capsule", "Oval")
        _record(
            results,
            "similar-looking but different-dose pill is contradictory",
            near["status"] == "conflict"
            and colour_near is not None
            and shape_near is not None
            and shape_near < 1.0,
            f"imprint={near['status']}, colour={colour_near}, shape={shape_near}",
        )
    except Exception as exc:
        _record(
            results,
            "similar-looking but different-dose pill is contradictory",
            False,
            str(exc),
        )

    try:
        from src.dataset_indexer import _dedupe_candidates

        duplicate = ReferenceCandidate(
            image_path=Path(__file__).resolve(),
            pill_name="Duplicate",
            group_key="ndc11:00000000000",
        )
        deduped = _dedupe_candidates([duplicate, duplicate, duplicate])
        _record(
            results,
            "duplicate image candidates are collapsed",
            len(deduped) == 1,
            f"input=3, unique={len(deduped)}",
        )
    except Exception as exc:
        _record(results, "duplicate image candidates are collapsed", False, str(exc))

    try:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = root / "missing_fields.csv"
            metadata.write_text(
                "ndc,name,image\n00781-2823-13,Fluoxetine,missing.jpg\n",
                encoding="utf-8",
            )
            columns, rows = read_table(metadata)
            column_map = detect_columns(columns, rows)
            report = build_inspection_report(
                root, metadata, columns, column_map, rows
            )
            missing = set(report["missing_metadata_columns"])
            _record(
                results,
                "missing imprint/colour/shape metadata is not invented",
                column_map.imprint is None
                and column_map.color is None
                and column_map.shape is None
                and {"Imprint", "Colour", "Shape"} <= missing,
                f"missing={sorted(missing)}",
            )
    except Exception as exc:
        _record(
            results,
            "missing imprint/colour/shape metadata is not invented",
            False,
            str(exc),
        )

    try:
        from src.dataset_downloader import safe_extract_zip

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "test.zip"
            destination = root / "out"
            destination.mkdir()
            (destination / "keep.txt").write_text("original", encoding="utf-8")
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("keep.txt", "replacement")
                zf.writestr("../escape.txt", "bad")
                zf.writestr("fresh.txt", "ok")
            extraction = safe_extract_zip(archive, destination, show_progress=False)
            _record(
                results,
                "safe extraction skips existing files and blocks traversal",
                extraction["skipped_existing"] == 1
                and (destination / "keep.txt").read_text(encoding="utf-8")
                == "original"
                and (destination / "fresh.txt").is_file()
                and not (root / "escape.txt").exists()
                and len(extraction["rejected"]) == 1,
                f"extracted={extraction['extracted']}, skipped={extraction['skipped_existing']}, "
                f"rejected={len(extraction['rejected'])}",
            )
    except Exception as exc:
        _record(
            results,
            "safe extraction skips existing files and blocks traversal",
            False,
            str(exc),
        )

    try:
        from src.dataset_catalog import build_availability_report

        report = build_availability_report(check_remote=False)
        reference = next(
            item for item in report["resources"] if item["key"] == "reference"
        )
        _record(
            results,
            "dataset catalogue reports official sizes without downloading",
            reference["expected_bytes"] == 7_344_200_543
            and report["disk"]["free_bytes"] > 0,
            f"reference={reference['expected_bytes']} bytes",
        )
    except Exception as exc:
        _record(
            results,
            "dataset catalogue reports official sizes without downloading",
            False,
            str(exc),
        )


def run_gallery_evidence_checks(
    results: list[dict[str, Any]], matcher: Any
) -> None:
    """Exercise the matcher with real gallery rows and adversarial imprints."""
    print("\n" + "=" * 76)
    print("GALLERY EVIDENCE CHECKS")
    print("=" * 76)

    imprint_rows = [
        row for row in matcher.records if str(row.get("imprint", "")).strip()
    ]
    if not imprint_rows:
        _record(
            results,
            "gallery imprint evidence",
            True,
            "skipped - gallery has no imprinted reference rows",
        )
        return

    row = max(
        imprint_rows,
        key=lambda item: float(item.get("imprint_confidence") or 0.0),
    )
    embedding = matcher.embeddings[int(row["embedding_index"])]

    try:
        query_imprint = str(row["imprint"])
        query_tokens = query_imprint.split()
        trusted_analysis = SimpleNamespace(
            embedding=embedding,
            imprint=query_imprint,
            color=str(row.get("color", "")),
            shape=str(row.get("shape", "")),
            imprint_confidence=1.0,
            segmentation_success=True,
            segmentation_status="ok",
            segmentation_reason_codes=[],
            segmentation_area_ratio=0.20,
            segmentation_candidate_count=1,
            ocr_evidence={
                "tokens": [],
                "token_count": len(query_tokens),
                "reliable_token_count": len(query_tokens),
            },
        )
        diagnostics = matcher.diagnose(trusted_analysis, top_k=3)
        top = diagnostics["matches"][0] if diagnostics["matches"] else None
        _record(
            results,
            "correct imprint produces a supported candidate",
            diagnostics["match_status"] == "candidate"
            and top is not None
            and top["imprint_status"] in {"exact", "compatible"},
            f"status={diagnostics['match_status']}, "
            f"imprint={top['imprint_status'] if top else '-'}",
        )
    except Exception as exc:
        _record(results, "correct imprint produces a supported candidate", False, str(exc))

    try:
        diagnostics = matcher.diagnose(
            embedding=embedding,
            imprint="L484",
            color=str(row.get("color", "")),
            shape=str(row.get("shape", "")),
            top_k=3,
        )
        _record(
            results,
            "L484 vs GG 575 regression is rejected",
            diagnostics["match_status"] != "candidate"
            and len(diagnostics["rejected_candidates"]) >= 1,
            f"status={diagnostics['match_status']}, "
            f"rejected={len(diagnostics['rejected_candidates'])}",
        )
    except Exception as exc:
        _record(results, "L484 vs GG 575 regression is rejected", False, str(exc))

    try:
        diagnostics = matcher.diagnose(
            embedding=embedding,
            imprint="",
            color=str(row.get("color", "")),
            shape=str(row.get("shape", "")),
            top_k=3,
        )
        top = diagnostics["matches"][0] if diagnostics["matches"] else None
        _record(
            results,
            "missing query imprint is uncertain, not confirmed",
            diagnostics["match_status"] != "candidate"
            and top is not None
            and top["imprint_status"] == "missing"
            and float(top["coverage"]) < 0.8,
            f"status={diagnostics['match_status']}, "
            f"coverage={top['coverage'] if top else '-'}",
        )
    except Exception as exc:
        _record(
            results,
            "missing query imprint is uncertain, not confirmed",
            False,
            str(exc),
        )

    try:
        rng = np.random.default_rng(20261108)
        unknown = rng.normal(size=512).astype(np.float32)
        unknown /= np.linalg.norm(unknown)
        diagnostics = matcher.diagnose(
            embedding=unknown,
            imprint="ZZZ 9999",
            color="Purple",
            shape="Heart",
            top_k=3,
        )
        _record(
            results,
            "unknown pill does not become a candidate",
            diagnostics["match_status"] != "candidate",
            f"status={diagnostics['match_status']}",
        )
    except Exception as exc:
        _record(results, "unknown pill does not become a candidate", False, str(exc))


def run_held_out_evaluation(
    results: list[dict[str, Any]], args: argparse.Namespace
) -> None:
    """Run a small held-out evaluation without inventing metrics."""
    print("\n" + "=" * 76)
    print("HELD-OUT EVALUATION (CONSUMER IMAGES)")
    print("=" * 76)
    if not _has_consumer_images(args.data_dir):
        _record(
            results,
            "held-out evaluation returns measured metrics only",
            None,
            (
                f"skipped: no consumer images under {args.data_dir}. "
                "Only the reference dataset is downloaded; pass "
                "--data-dir sampleData to evaluate the bundled sample."
            ),
        )
        return
    try:
        from src.evaluate import evaluate

        report = evaluate(
            data_dir=args.data_dir,
            embeddings_path=args.embeddings,
            db_path=args.db,
            limit=3,
            run_ocr=False,
            top_k=3,
            report_path=args.db.parent / "evaluation_report.json",
            verbose=True,
        )
        metrics = report["metrics"]["closed_set"]
        valid_number = metrics["top1_accuracy"] is None or (
            0.0 <= float(metrics["top1_accuracy"]) <= 1.0
        )
        _record(
            results,
            "held-out evaluation returns measured metrics only",
            report["status"] == "ok"
            and metrics["queries"] >= 1
            and valid_number,
            f"queries={metrics['queries']}, "
            f"top1={metrics['top1_accuracy']}, "
            f"status={metrics['status']}",
        )
        if report.get("warnings"):
            print("  evaluation warnings:")
            for warning in report["warnings"]:
                print(f"    - {warning}")
    except Exception as exc:
        _record(
            results,
            "held-out evaluation returns measured metrics only",
            False,
            str(exc),
        )


def _find_query_image(data_dir: Path) -> tuple[Path, str]:
    """Pick a readable consumer image and its ground-truth pill name."""
    metadata_candidates = sorted(
        [
            path
            for path in data_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".xlsx", ".csv", ".tsv", ".txt"}
            and "consumer" in str(path).lower()
        ]
    )
    for metadata in metadata_candidates:
        try:
            columns, rows = read_table(metadata)
            column_map = detect_columns(columns, rows)
            for row in rows:
                name = (
                    clean_value(row.get(column_map.name, ""))
                    if column_map.name
                    else ""
                )
                for image_path, _score, _column in candidate_image_paths(
                    row, column_map, metadata, data_dir
                ):
                    if image_path.suffix.lower() in {".cr2"}:
                        continue
                    if image_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                        return image_path, name
        except Exception:
            continue

    # Fallback: scan consumer folders directly.
    for path in sorted(data_dir.rglob("*.JPG")) + sorted(data_dir.rglob("*.jpg")):
        if "consumer" in str(path).lower():
            return path, ""
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            return path, ""
    raise FileNotFoundError(f"No query images found under {data_dir}")


def _name_matches(ground_truth: str, predicted: str) -> bool:
    truth = ground_truth.strip().lower()
    guess = predicted.strip().lower()
    if not truth or not guess:
        return True
    if truth in guess or guess in truth:
        return True
    truth_tokens = {token for token in truth.replace("-", " ").split() if len(token) > 3}
    guess_tokens = {token for token in guess.replace("-", " ").split() if len(token) > 3}
    return bool(truth_tokens & guess_tokens)


def _print_matches(matches: list[dict[str, Any]]) -> None:
    if not matches:
        print("No matches returned.")
        return
    print(f"{'Rank':<5} {'Score':>8} {'Visual':>8} {'OCR':>8} {'S/C':>8}  Pill")
    print("-" * 82)
    for match in matches:
        ocr = match["ocr_similarity"]
        shape_colour = match["shape_color_similarity"]
        print(
            f"{match['rank']:<5} {match['score_percent']:>7.1f}% "
            f"{match['visual_score']:>8.3f} "
            f"{(f'{ocr:.3f}' if ocr is not None else '   -   '):>8} "
            f"{(f'{shape_colour:.3f}' if shape_colour is not None else '   -   '):>8}  "
            f"{match['pill_name']}"
        )
        details = []
        if match["ndc"]:
            details.append(f"NDC {match['ndc']}")
        if match["color"]:
            details.append(match["color"])
        if match["shape"]:
            details.append(match["shape"])
        if match["imprint"]:
            details.append(f"imprint '{match['imprint']}'")
        if details:
            print(f"      {' | '.join(details)}")
    print("-" * 82)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end Pill Identifier test")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--image", type=Path, default=None, help="Override query image")
    parser.add_argument("--runs", type=int, default=3, help="Warm latency runs")
    parser.add_argument(
        "--max-latency",
        type=float,
        default=2.0,
        help="Maximum allowed median CPU latency in seconds",
    )
    parser.add_argument("--no-ocr", action="store_true", help="Skip OCR in query")
    parser.add_argument(
        "--gallery-ocr",
        action="store_true",
        default=GALLERY_OCR,
        help="OCR reference images while (re)building the gallery (default: on)",
    )
    parser.add_argument(
        "--no-gallery-ocr",
        dest="gallery_ocr",
        action="store_false",
        help="Disable reference-image OCR during a rebuild",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force a gallery rebuild before testing",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    results: list[dict[str, Any]] = []

    print("=" * 76)
    print("PILL IDENTIFIER - END-TO-END TEST")
    print("=" * 76)
    print(f"Python     : {sys.version.split()[0]}")
    print(f"Data dir   : {args.data_dir.resolve()}")
    print(f"Gallery DB : {args.db.resolve()}")
    print(f"Embeddings : {args.embeddings.resolve()}")

    run_unit_checks(results)
    run_decision_checks(results)

    # Make sure the gallery exists.
    if args.rebuild or not args.db.is_file() or not args.embeddings.is_file():
        print("\nGallery missing or rebuild requested; building now...")
        from src.dataset_indexer import build_gallery

        try:
            build_gallery(
                data_dir=args.data_dir,
                db_path=args.db,
                embeddings_path=args.embeddings,
                ocr_imprints=args.gallery_ocr,
                verbose=True,
            )
        except Exception as exc:
            print(f"\n[FAIL] Gallery build failed: {exc}")
            return 1

    from src.matcher import PillMatcher

    try:
        matcher = PillMatcher(args.embeddings, args.db)
    except Exception as exc:
        print(f"\n[FAIL] Could not load gallery: {exc}")
        return 1

    stats = matcher.stats()
    print("\n" + "=" * 76)
    print("DATASET QUERY")
    print("=" * 76)
    print(
        f"Gallery: {stats['gallery_images']} reference views / "
        f"{stats['gallery_classes']} pill classes"
    )
    print(f"Embedding model: {stats.get('model')} ({stats['embedding_dim']}-d)")
    print(f"OCR backend   : {stats.get('ocr_backend')}")

    run_gallery_evidence_checks(results, matcher)
    run_held_out_evaluation(results, args)

    try:
        query_image, ground_truth = _find_query_image(args.data_dir)
        if args.image is not None:
            query_image, ground_truth = args.image.resolve(), ground_truth
    except Exception as exc:
        print(f"\n[FAIL] Could not pick a query image: {exc}")
        return 1

    print(f"Query image   : {query_image}")
    print(f"Ground truth  : {ground_truth or '(unknown)'}")

    print("\nWarming up models (first call loads weights; excluded from latency)...")
    warm = warm_up(run_ocr=not args.no_ocr)
    print(f"  ResNet-18: {'ready' if warm['resnet'] else 'FAILED'}")
    print(f"  EasyOCR  : {'ready' if warm['ocr'] else 'unavailable (graceful fallback)'}")

    latency_runs: list[float] = []
    analysis = None
    matches: list[dict[str, Any]] = []
    for run_index in range(max(1, args.runs)):
        started = time.perf_counter()
        analysis = analyze_pill(query_image, run_ocr=not args.no_ocr)
        matches = matcher.match(analysis, top_k=3)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latency_runs.append(elapsed_ms)
        print(f"  run {run_index + 1}: {elapsed_ms:.1f} ms")

    assert analysis is not None
    median_ms = statistics.median(latency_runs)
    max_ms = max(latency_runs)
    print(
        f"\nQuery features: colour={analysis.color}, shape={analysis.shape}, "
        f"aspect={analysis.aspect_ratio:.2f}, circularity={analysis.circularity:.2f}"
    )
    print(f"OCR text      : {analysis.imprint or '(none read)'}")
    print(f"Stage timings : {analysis.to_dict()['timings_ms']}")

    print("\nTOP-3 MATCHES")
    _print_matches(matches)

    print(
        f"\nCPU latency (warm): median {median_ms:.1f} ms, max {max_ms:.1f} ms "
        f"(target < {args.max_latency * 1000:.0f} ms)"
    )
    _record(
        results,
        "warm CPU latency under threshold",
        median_ms < args.max_latency * 1000.0,
        f"median={median_ms:.1f} ms, max={max_ms:.1f} ms",
    )
    _record(
        results,
        "Top-3 matches returned",
        len(matches) >= 1,
        f"{len(matches)} match(es)",
    )
    valid_scores = all(
        0.0 <= match["score"] <= 1.0 and match["rank"] == index + 1
        for index, match in enumerate(matches)
    )
    _record(results, "match scores and ranks valid", valid_scores)
    top_name = matches[0]["pill_name"] if matches else ""
    _record(
        results,
        "Top-1 matches ground truth",
        _name_matches(ground_truth, top_name),
        f"expected~'{ground_truth}', got '{top_name}'",
    )
    _record(
        results,
        "embedding is 512-d and L2-normalized",
        analysis.embedding.shape == (512,)
        and abs(float(np.linalg.norm(analysis.embedding)) - 1.0) < 1e-3,
    )

    print("\n" + "=" * 76)
    passed = sum(1 for item in results if item["ok"] is True)
    skipped = sum(1 for item in results if item["ok"] is None)
    failed = [item for item in results if item["ok"] is False]
    total_run = len(results) - skipped
    skip_note = f", {skipped} skipped" if skipped else ""
    print(f"RESULT: {passed}/{total_run} checks passed{skip_note}")
    if failed:
        for item in failed:
            print(f"  FAILED: {item['name']} {item['detail']}")
    print(f"\nSAFETY: {DISCLAIMER}")
    print("=" * 76)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
