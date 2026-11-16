from pathlib import Path
from src.metadata_utils import load_catalog_candidates

ROOT = Path(__file__).resolve().parents[1]


def test_sample_reference_mapping():
    metadata = ROOT / "sampleData" / "reference" / "reference_sample.xlsx"
    data_root = ROOT / "sampleData"
    candidates, column_map, columns, rows, skipped = load_catalog_candidates(
        metadata,
        data_root=data_root,
        max_classes=0,
        views_per_class=0,
        record_type="reference",
        kind="reference",
        keep_all_images=False,
    )
    assert len(candidates) >= 1
    assert column_map.ndc is not None
    assert column_map.name is not None
    for candidate in candidates:
        assert candidate.image_path.is_file()
        assert candidate.pill_name
        assert candidate.ndc11


def test_candidate_dedupe_and_paths():
    metadata = ROOT / "sampleData" / "consumer" / "sample_images.xlsx"
    data_root = ROOT / "sampleData"
    candidates, column_map, columns, rows, skipped = load_catalog_candidates(
        metadata,
        data_root=data_root,
        max_classes=0,
        views_per_class=0,
        record_type="consumer",
        kind="consumer",
        keep_all_images=True,
    )
    assert len(candidates) >= 1
    paths = [c.image_path for c in candidates]
    assert all(p.is_file() for p in paths)
