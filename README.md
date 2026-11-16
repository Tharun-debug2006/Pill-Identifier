# Pill Identifier — Offline Evidence-Aware Visual Matcher

A fully offline pill identification system built for a SEPM project. It combines
**ResNet-18 ImageNet embeddings**, **EasyOCR imprint reading**, **OpenCV
colour/shape analysis**, **CIELAB visual normalization**, **structured OCR token
evidence** and **SQLite** behind a **FastAPI** service and a light, clinical
web UI. A trained and calibrated evidence combiner controls ranking, and hard
abstention gates decide between three fixed tiers:

1. **Candidate match with supporting evidence**
2. **Uncertain evidence (not confirmed)**
3. **No reliable match**

CUDA is used automatically when available, with a safe CPU fallback.

> **Safety notice**
> Visual similarity match only for educational/research purposes.
> Chemical composition cannot be verified via image.
> Requires pharmacist verification.

---

## Key behaviours

- **Reference images only in the gallery.** Consumer/training images are
  evaluation data and are never mixed into the visual index.
- **Normalized visual preprocessing.** Pill crops are exposure-normalized in
  CIELAB, glare is conservatively attenuated, and letterboxing preserves aspect
  ratio before the ResNet-18 embedding.
- **Segmentation can abstain explicitly.** `no_pill_detected`,
  `multiple_pills_detected`, `pill_too_small`, `pill_too_large` and
  `segmentation_failed` are reported as reason codes, not hidden.
- **Structured OCR evidence.** Every token carries confidence, quality and a
  reliability flag. A length-one token, a low-confidence read, or a single
  surviving token cannot confirm an imprint.
- **Imprint contradictions are hard-rejected.** A different imprint such as
  `L484` versus `GG 575` cannot be rescued by high visual similarity. Rejected
  rows report `imprint_similarity = 0.0`; the unpenalized fuzzy value is kept
  separately as `imprint_raw_similarity` for transparency.
- **A learned combiner controls ranking.** A trained logistic model plus an
  isotonic calibration stage orders candidates. The fixed
  visual/imprint/shape-colour score is retained only as a diagnostic signal.
- **Calibrated hard gates before any claim.** Every ranked row carries a
  calibrated tier (`match` / `uncertain` / `no_match`) with its gate results. A
  candidate is only claimed when the imprint evidence is reliable, the leader
  beats the best *other* pill by a clear margin, segmentation is plausible, the
  colour/shape evidence agrees, and the calibrated probability clears
  `PILL_TIER_MATCH_THRESHOLD`. A tier can only demote a row, never promote one.
- **Missing evidence is reported, not hidden.** Every response carries
  `match_status`, `tier`, `tier_key`, `calibrated_score`, `reason_codes`,
  `gates_passed`, `coverage`, `missing_information`, `uncertainty` and the
  evidence breakdown.
- **Scores are ranking/evidence scores, not medical probabilities.** No
  fabricated confidence percentages.
- **Safety precedes coverage.** A wrong confident claim is worse than
  abstaining. The evaluator fails when the wrong-confident rate rises above the
  preserved baseline.
- **Unlimited, incremental indexing.** No `MAX_CLASSES=100` cap; embeddings and
  OCR results are cached by image content hash.
- **Resumable, verified downloads.** Dry-run by default, `.part` resume, size and
  ZIP CRC checks, non-overwriting extraction, manifest.
- **Existing user history is preserved.** `pills.db` and
  `gallery_embeddings.npy` are backed up before a rebuild.

---

## Quick start

### 1. Prerequisites

- Python 3.10+ (developed and tested with Python 3.12.10)
- Windows, Linux or macOS
- ~1 GB free disk space for the models and app dependencies
- Optional: ~15 GB for the full C3PI reference archive and extracted images
  (the bundled `sampleData/` gallery needs far less)
- Optional: an NVIDIA GPU (an RTX 5050 8 GB is detected automatically)

### 2. Install

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first model load downloads the torchvision ResNet-18 checkpoint (~45 MB)
and the EasyOCR English models (~100 MB). After that, the project runs
completely offline.

### 3. Inspect the local dataset

```powershell
python dataset_indexer.py --inspect-only
```

This prints the discovery report: dataset root, metadata table, mapped columns,
total image count, resolvable reference views, unresolved rows and compute
device.

### 4. Build the gallery

```powershell
python dataset_indexer.py --verbose
```

Reference imprint OCR is **on by default** because the official reference
metadata does not contain imprint/colour/shape columns. Colour and shape are
measured from the segmented pill. The current gallery was built with the
`resnet18-imagenet1k-v1-lab-letterbox-v2` embedding contract.

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--max-classes N` | Limit to N pills for a smoke test; `0` = all (default) |
| `--views-per-class N` | Distinct reference views per pill; `0` = all (default) |
| `--batch-size N` | Embedding batch size (default 16) |
| `--no-gallery-ocr` | Skip reference imprint OCR |
| `--no-backup` | Do not back up the previous DB/embeddings |
| `--no-incremental` | Ignore the file ledger when hashing |
| `--report PATH` | Where to write `indexing_report.json` |

Generated artifacts:

| File | Contents |
| --- | --- |
| `gallery_embeddings.npy` | `(N, 512)` float32, one row per reference view |
| `pills.db` | Gallery, history, dataset ledger, OCR cache, indexing state |
| `embeddings/embedding_cache.npz` | Content-hash → ResNet-18 embedding cache |
| `indexing_report.json` | Counts, skipped files and reasons, cache hits |
| `backups/<timestamp>/` | Pre-rebuild database and embedding backups |

Then train the calibrated combiner (deterministic `NDC11 + Part` group splits,
generic one-token OCR-omission augmentation):

```powershell
python train_calibration.py --negatives 3
```

This writes `calibration_model.json` (`pill-calibration-v3`). Without a valid
artifact the matcher can still rank references with an explicitly untrained
fallback, but it can never claim a match. The optional metric projection is
trained separately with `python train_metric.py --epochs 20`; it is intentionally
inactive.

### 5. Run the tests

```powershell
python -m pytest -q tests
```

Current result: **50 tests passed** against the full reference gallery (8,472
views / 4,236 pill groups), including the four recovered consumer regression
images. The suite covers segmentation rejection reasons, CIELAB/glare
normalization, structured OCR token evidence, imprint confusion normalization,
calibration artifact validation, grouped splits, API disclaimer safety, the
known-failure abstentions, the correct APO/CIP candidate, and the evaluation
metric definitions.

`test_pipeline.py` remains available as a scripted end-to-end check:

```powershell
python test_pipeline.py --data-dir sampleData
```

Running plain `python test_pipeline.py` uses `datasets/C3PI` as the data
directory. Because the full consumer-grade images are not downloaded, the
held-out evaluation is reported as **SKIP** there; pass `--data-dir sampleData`
to run it against the bundled consumer images.

### 6. Evaluate on consumer images

```powershell
python evaluate.py --data-dir sampleData
python evaluate.py --data-dir sampleData --limit 3 --no-ocr
```

Evaluation filters out gallery paths, reference-layout images, duplicates and
missing files. Metrics are reported only for evaluated queries; insufficient
data is stated explicitly rather than invented.

The report includes:

- Top-1 and Top-3 retrieval;
- claimed coverage, abstention, selective accuracy and selective risk;
- wrong-confident rate overall and among claimed matches;
- three-tier confusion counts;
- deterministic product-group split metrics;
- OCR character accuracy only when annotated imprints exist;
- warm p50/p95 latency (the first query is discarded as a warm-up);
- a safety regression gate against `baseline_evaluation_report.json`.

If the official metadata is selected but its consumer images are absent, the
evaluator reports `no_resolvable_evaluation_images` instead of crashing or
inventing scores.

### 7. Start the API and web UI

```powershell
python app.py
```

or:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/> for the offline UI, or
<http://127.0.0.1:8000/docs> for the interactive OpenAPI docs.

At startup the server loads the gallery, warms up ResNet-18 and EasyOCR, and only
then accepts traffic, so the first request is not charged for model loading.

---

## Official C3PI resources

The catalogue and resources were inspected before implementation:

- Catalogue: <https://catalog.data.gov/dataset/computational-photography-project-for-pill-identification-c3pi>
- Index: <https://data.lhncbc.nlm.nih.gov/public/Pills/index.html>
- License: ODC Open Database License (ODbL)
- C3PI was sunset in 2018; images and metadata are for research/development only.

| Resource | Official size | Role |
| --- | --- | --- |
| `sampleData.zip` | 517,235,426 B (~0.52 GB) | One pill, local validation set (bundled here) |
| `rximage.zip` | 7,344,200,543 B (~7.34 GB) | Reference images; the **only** gallery source |
| Metadata tables | ~56.97 MB | Reference/consumer directories, layouts, MD5 |
| Training discs | up to ~2.6 TB | 133k+ consumer images; evaluation/training only |

Show the availability report without downloading anything:

```powershell
python dataset_catalog.py
python dataset_catalog.py --check-remote --json dataset_availability.json
```

### Downloading (opt-in, resumable)

Nothing is downloaded unless `--download` is passed, and multi-GB resources
additionally require `--confirm-large`.

```powershell
# List resources
python dataset_downloader.py --list

# Small metadata tables first
python dataset_downloader.py --resource metadata --download

# Reference images (requires explicit approval + free disk)
python dataset_downloader.py --resource reference --download --confirm-large --verify

# A few training discs only
python dataset_downloader.py --resource training --discs 1-3 --download --confirm-large --max-bytes 20000000000
```

The downloader:

- resumes `.part` files with HTTP Range requests and verifies final size,
- optionally verifies the ZIP CRC before extraction,
- never overwrites existing files or extracted data,
- blocks path traversal and symlink entries,
- writes `datasets/C3PI/download_manifest.json`.

Recommended layout after download:

```
datasets/C3PI/
├── sample/
├── reference/
├── training/
├── metadata/
└── download_manifest.json
```

If an extracted reference set exists, the default data directory automatically
switches from `sampleData/` to `datasets/C3PI/`. Index it with:

```powershell
python dataset_indexer.py --verbose
```

---

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/v1/identify` | Upload an image, return evidence-aware Top-K matches |
| GET | `/api/v1/history` | Last N searches (default 10, max 50) |
| GET | `/api/v1/health` | Gallery/model/device/database status |
| GET | `/api/v1/reference-image/{embedding_index}` | Thumbnail for a gallery view |
| GET | `/` | Offline single-page UI |

Query parameters for `/api/v1/identify`:

- `top_k` — 1–10, default 3
- `include_ocr` — default `true`

### Response semantics

| Field | Meaning |
| --- | --- |
| `match_status` | `candidate`, `uncertain`, `imprint_conflict` or `no_match` |
| `tier` | One of the three fixed safety labels |
| `tier_key` | `match`, `uncertain` or `no_match` |
| `calibrated_score` | Learned/calibrated evidence score; **not** a medical probability |
| `reason_codes` | Machine-readable reasons that blocked or qualified the decision |
| `tier_reason_codes` | Reasons attached to the selected tier |
| `gates_passed` | Per-gate pass/fail map used by the tier decision |
| `evidence` | Structured visual, imprint, shape/colour, segmentation and calibration evidence |
| `reason` | Plain-language explanation of the decision |
| `matches[]` | Candidate and uncertain rows, one entry per NDC11+Part group |
| `rejected_candidates[]` | Visually similar rows rejected by imprint contradiction |
| `counts` | Number of `candidate`, `uncertain`, `no_match` and `rejected` rows |
| `segmentation` | Status, area ratio and segmentation reason codes |
| `calibration` | Whether the calibrated artifact is trained or a fallback |
| `score` / `score_percent` | Fixed-weight diagnostic score, not the final ranking |
| `potential_score` | Score before rejection/reservation, kept for diagnostics |
| `visual_score` | Cosine similarity, clipped to 0–1 |
| `ocr_similarity` / `imprint_similarity` | Normalized imprint similarity, or `null` when missing; `0.0` for a contradiction |
| `imprint_raw_similarity` | Unpenalized fuzzy value for a contradiction |
| `imprint_status` | `exact`, `compatible`, `uncertain`, `conflict` or `missing` |
| `imprint_reliable` | `false` when the OCR evidence is too weak to confirm |
| `shape_color_similarity` | Combined colour/shape evidence, or `null` |
| `coverage` | Fraction of the fixed evidence weights available (0–1) |
| `score_components` | Diagnostic contribution of each signal |
| `evidence_status` | `candidate`, `uncertain` or `rejected` |
| `missing_information` | Named signals that were unavailable |
| `uncertainty` | Level, coverage, missing fields and a non-probability note |
| `views[]` | Reference views for the same pill group with thumbnail URLs |
| `disclaimer` | Mandatory safety notice |

Every JSON response (including errors and validation failures) contains the
`disclaimer` field, and every HTTP response carries the same text in the
`X-Pill-Disclaimer` header.

### curl examples

```bash
# Identify a pill
curl -X POST "http://127.0.0.1:8000/api/v1/identify?top_k=3" \
  -F "file=@tests/fixtures/known_failures/apo_cip_250_correct.jpg"

# Recent searches
curl "http://127.0.0.1:8000/api/v1/history?limit=10"

# Health
curl "http://127.0.0.1:8000/api/v1/health"
```

On Windows PowerShell, use `curl.exe` instead of `curl` (PowerShell aliases
`curl` to `Invoke-WebRequest`).

Example response (truncated, from the APO/CIP regression fixture):

```json
{
  "status": "ok",
  "match_status": "candidate",
  "tier": "Candidate match with supporting evidence",
  "tier_key": "match",
  "calibrated_score": 0.9891,
  "reason_codes": [],
  "reason": "Candidate supported by imprint and visual evidence. This is not a confirmed medication; pharmacist verification is required.",
  "query": {
    "filename": "apo_cip_250_correct.jpg",
    "shape": "Round",
    "color": "White",
    "imprint": "APO 250",
    "imprint_confidence": 0.794,
    "segmentation_status": "ok",
    "segmentation": "otsu-contour (18.0% of frame)"
  },
  "matches": [
    {
      "rank": 1,
      "pill_name": "Ciprofloxacin 250 MG Oral Tablet",
      "ndc11": "60505130801",
      "imprint": "APO CIP 250",
      "imprint_status": "compatible",
      "visual_score": 0.878,
      "coverage": 1.0,
      "evidence_status": "candidate",
      "tier": "Candidate match with supporting evidence",
      "tier_key": "match",
      "calibrated_score": 0.9891,
      "reason_codes": [],
      "image_url": "/api/v1/reference-image/0",
      "views": [
        {"embedding_index": 0, "image_view": "NLM", "image_url": "/api/v1/reference-image/0"}
      ]
    }
  ],
  "rejected_candidates": [],
  "counts": {"candidate": 1, "uncertain": 0, "no_match": 1, "rejected": 0},
  "segmentation": {
    "ok": true,
    "status": "ok",
    "area_ratio": 0.18,
    "reason_codes": ["multiple_views_detected"]
  },
  "calibration": {"trained": true, "status": "trained"},
  "gates_passed": {
    "segmentation_ok": true,
    "visual_ok": true,
    "imprint_readable": true,
    "imprint_token_count": true,
    "no_weak_token": true,
    "shape_color_ok": true,
    "margin_ok": true,
    "calibrated_ok": true,
    "evidence_ok": true,
    "calibration_trained": true
  },
  "missing_information": [],
  "uncertainty": {
    "level": "moderate",
    "coverage": 1.0,
    "missing_information": [],
    "note": "Scores summarize visual/evidence agreement only; they are not medical probabilities and cannot verify composition."
  },
  "disclaimer": "Visual similarity match only for educational/research purposes. Chemical composition cannot be verified via image. Requires pharmacist verification."
}
```

---

## How it works

```
upload
  │
  ▼
pill_pipeline.load_image_bgr      EXIF rotate, alpha composite, downscale
  │
  ▼
visual_normalization              CIELAB exposure normalization, glare
  │                               attenuation, aspect-preserving letterbox
  ▼
preprocess_and_crop               Otsu + alpha candidates, scored contours,
  │                               panel refinement, 10 px margin, white composite
  ├── extract_color_hsv           HSV bucket (White/Red/Blue/...)
  ├── classify_shape              Round/Oval/Capsule/Rectangle/Square
  ├── ResNet-18 (fc=Identity)     512-d L2-normalized embedding (CUDA/CPU)
  └── EasyOCR + variants          structured tokens, confidence, quality,
  │                               reliability and reason codes
  ▼
matcher.diagnose                  cosine search, token-aware imprint comparison,
  │                               hard contradiction rejection, evidence status
  ▼
calibration.py                    learned logistic combiner + isotonic
  │                               calibration + non-bypassable tier gates
  ▼
FastAPI + SQLite                  grouped response + history + disclaimer
```

### Preprocessing, normalization and segmentation

- Loads and EXIF-rotates the image, composites alpha onto white and bounds the
  working size.
- Normalizes the pill crop in **CIELAB** to reduce exposure and white-balance
  shifts, applies conservative glare attenuation, then letterboxes to preserve
  aspect ratio for the embedding.
- Otsu threshold with automatic polarity correction turns the pill into the
  foreground. Morphological opening/closing removes speckle and fills imprints.
- External contours are scored by area, bounding-box extent, circularity,
  aspect ratio, distance from the frame centre, **frame-border contact** and
  **oversized area**. This prevents calibration strips, banners and backgrounds
  from winning.
- Transparent PNGs contribute a second candidate set from the alpha channel.
  C3PI "SEG" layouts store the pill and a wide colour strip in alpha; the strip
  is rejected by the aspect/border penalties.
- If the winning region looks like a multi-view layout panel, a refinement pass
  re-thresholds inside it. A replacement is accepted only when at least two
  separated, compact, pill-like blobs exist, so bicolor capsules are not split
  and ordinary single-pill crops are untouched.
- Segmentation reports `segmentation_status`,
  `segmentation_reason_codes`, candidate count and area ratio. A failed or
  ambiguous segmentation can never be promoted to a match tier.

### Imprint comparison and OCR evidence

- Display normalization plus OCR-confusion canonicalization (`O/0`, `I/1`,
  `S/5`, `B/8`, `Z/2`, `G/6`).
- RapidFuzz `ratio` and `token_sort_ratio` with a difflib fallback. `WRatio`
  and `partial_ratio` are deliberately **not** used because they reward a
  single matching character (`L484` vs `L` would otherwise score 0.90).
- OCR is aggregated from structured tokens. Confidence is combined
  conservatively, length-one tokens are rejected as confirmation evidence, and
  a safe numeric-spacing repair handles readings such as `25 0` → `250`.
- A context OCR pass is allowed only when the crop already contains multiple
  fragments/tokens or a reliable multi-character token appears in a detected
  multi-view layout. A lone short or low-confidence read is never "fixed" by
  guessing from the whole image.
- Short imprints (fewer than `PILL_IMPRINT_MIN_CHARS` characters) and large
  length differences are capped as **uncertain** partial evidence.
- Numeric tokens are compared as a set: `METFORMIN 500 MG` versus
  `METFORMIN 850 MG` is a **conflict**, not a fuzzy near-match.
- Missing imprint is `missing`, not exact. A fuzzy score cannot override a clear
  contradiction, and low OCR confidence cannot turn one into a candidate.

### Scoring and calibrated tiers

The fixed weights remain a diagnostic signal:

```
diagnostic = (0.60 * visual + 0.25 * imprint + 0.15 * shape_colour) / 1.00
```

The denominator stays fixed at `TOTAL_BASE_WEIGHT = 1.00`; unavailable signals
contribute zero and reduce `coverage`. The final ranking is driven by a trained
logistic combiner over visual, token-coverage, reliability and shape/colour
features, followed by isotonic calibration. The artifact is JSON
(`pill-calibration-v3`) and is validated before activation. If it is missing or
schema-incompatible, an explicitly untrained fallback can rank references but
can **never** claim a match.

Every ranked row then receives a tier from non-bypassable gates:

| Gate | Meaning |
| --- | --- |
| `segmentation_ok` | The pill was segmented and its area ratio is plausible |
| `visual_ok` | Visual similarity clears the configured evidence threshold |
| `imprint_readable` | The OCR read is confident and reliable enough to confirm |
| `imprint_token_count` | Both query and reference have enough informative tokens |
| `no_weak_token` | A single-character token cannot confirm a longer imprint |
| `shape_color_ok` | Colour and shape agree with the reference |
| `margin_ok` | The leader beats the best **other** pill by `PILL_MARGIN_MIN` (other views of the same pill do not count) |
| `calibrated_ok` | The calibrated score is ≥ `PILL_TIER_MATCH_THRESHOLD` |
| `evidence_ok` | The row is not a contradiction or unresolved partial read |
| `calibration_trained` | The active artifact is trained and schema-valid |

The tier can only **demote**: a row is reported as
`Candidate match with supporting evidence` only while all gates pass; otherwise
it is `Uncertain evidence (not confirmed)` or `No reliable match`. The
calibrated score is not a medical probability.

Calibration training uses deterministic product-group splits
(`NDC11 + Part`) so the same physical product never leaks across
train/validation/test. It is trained on gallery pairs plus simulated partial-OCR
imprint variants; those are synthetic OCR perturbations, not medicine-specific
rules. A learned metric projection was also trained but is intentionally
inactive (see the metric-learning note in `evaluation_report.md`).

---

## Project layout

```
Pill Indentifer/
├── app.py                  FastAPI endpoints, startup warm-up, safety headers
├── calibration.py          Learned combiner, isotonic calibration, tier gates
├── config.py               Paths, weights, thresholds, device/OCR settings
├── db.py                   SQLite schema/migrations, backups, caches, ledger
├── dataset_catalog.py      Official resource availability report (no downloads)
├── dataset_downloader.py   Resumable/verified downloads and safe extraction
├── dataset_indexer.py       Inspection report + incremental gallery build
├── evaluate.py             Grouped/safety/latency evaluation with honest metrics
├── imprint_utils.py        Display/OCR-confusion normalization
├── matcher.py              Contradiction-aware scoring and calibrated ranking
├── metadata_utils.py       C3PI discovery, XLS/XLSX/CSV/TSV parsing, grouping
├── metric_learning.py      Optional learned projection (trained, inactive)
├── pill_pipeline.py        CV segmentation, colour/shape, ResNet-18, EasyOCR
├── splits.py               Deterministic NDC11+Part group splits
├── train_calibration.py    Calibration training (JSON artifact)
├── train_metric.py         Metric-projection training
├── visual_normalization.py CIELAB/glare normalization and letterboxing
├── test_pipeline.py        Scripted end-to-end check
├── tests/                  Pytest suite, including known-failure fixtures
├── requirements.txt
├── static/index.html       Offline evidence-aware web UI
├── sampleData/             Bundled C3PI sample subset
├── datasets/C3PI/          Official layout (created by the downloader, gitignored)
├── backups/                Pre-rebuild artifacts (gitignored)
├── pills.db                Generated gallery + history (gitignored)
└── gallery_embeddings.npy  Generated embeddings (gitignored)
```

---

## Measured results (bundled sample only)

These numbers are real measurements from the current local run
(`python evaluate.py --data-dir sampleData`, OCR enabled, first query discarded
as warm-up). They are a smoke test, **not** a benchmark of real-world accuracy.

| Metric | Current run |
| --- | --- |
| Gallery | 8,472 reference views / 4,236 pill groups |
| Eligible evaluation queries | 7 consumer images (10 excluded) |
| Top-1 / Top-3 accuracy | **28.6% / 42.9%** |
| Claimed matches / coverage | **2 / 28.6%** |
| Abstention rate | **71.4%** |
| Wrong-confident rate (all queries) | **0.0%** |
| Wrong-confident rate (claimed only) | **0.0%** |
| Selective accuracy / risk | **100% / 0.0%** |
| Tier counts | `match` 2, `uncertain` 0, `no_match` 5 |
| Open-set unknown rejection | not measurable (no open-set queries) |
| Warm end-to-end latency (CPU) | **p50 3132.5 ms**, **p95 3660.4 ms** |
| Safety regression gate | **ok** (observed 0.0% vs ceiling 0.0%) |
| `python -m pytest -q tests` | **50 passed** |

Warnings emitted by the evaluator are intentional:

- only 7 closed-set queries, so this is a smoke test;
- no open-set queries, so unknown-pill rejection cannot be measured here;
- OCR character accuracy is `insufficient_annotations` because the evaluated
  consumer metadata has no annotated imprints.

### Honest before/after comparison

The preserved baseline report (`baseline_evaluation_report.json`) covers only
three consumer images and every row abstained, so its 100% Top-1/Top-3 was
*retrieval* accuracy without any claimed match. The current calibrated system
claims only two of seven queries, both correct.

| View | Baseline (3 shared images) | Current (same 3 images) | Current (all 7 images) |
| --- | --- | --- | --- |
| Top-1 accuracy | 100% | **33.3%** (1/3) | **28.6%** |
| Top-3 accuracy | 100% | **66.7%** (2/3) | **42.9%** |
| Claimed matches | 0 (all abstained) | 1 (correct) | 2 (both correct) |
| Wrong-confident rate | 0.0% | **0.0%** | **0.0%** |
| Selective accuracy | n/a (no claims) | 100% | 100% |

The lower Top-1 is an intentional safety trade-off: ranking no longer trusts
visual similarity alone. `Disc81` now abstains because its OCR read (`KI`, 0.268)
is too weak to confirm, and `Disc63` is rejected as
`multiple_pills_detected`. Both were previously "correct" only as abstentions
with no evidence.

Stage breakdown from the same run: preprocess p50 ~1751 ms, colour ~267 ms,
ResNet-18 ~377 ms, EasyOCR ~631 ms; pipeline total p50 ~2741 ms. OCR and
first-pass preprocessing dominate CPU cost; lower `PILL_OCR_MAX_DIMENSION` or
disable OCR if you need faster responses. On CUDA the same pipeline uses the
GPU automatically.

---

## Configuration

All paths and key parameters can be overridden with environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PILL_DATA_DIR` | sample or `datasets/C3PI` | Dataset root |
| `PILL_DATASETS_DIR` | `./datasets/C3PI` | Official dataset root |
| `PILL_SAMPLE_DIR` | `./sampleData` | Bundled sample |
| `PILL_REFERENCE_DIR` | `<datasets>/reference` | Reference image extraction |
| `PILL_TRAINING_DIR` | `<datasets>/training` | Consumer/training images |
| `PILL_METADATA_DIR` | `<datasets>/metadata` | Official metadata tables |
| `PILL_DB_PATH` | `./pills.db` | SQLite database |
| `PILL_EMBEDDINGS_PATH` | `./gallery_embeddings.npy` | Gallery embeddings |
| `PILL_BACKUP_DIR` | `./backups` | Pre-rebuild backups |
| `PILL_EMBEDDING_CACHE` | `./embeddings/embedding_cache.npz` | Embedding cache |
| `PILL_INDEXING_REPORT` | `./indexing_report.json` | Indexer report |
| `PILL_EVALUATION_REPORT` | `./evaluation_report.json` | Evaluation report |
| `PILL_MAX_CLASSES` | `0` | Distinct pills to index; `0` = all |
| `PILL_VIEWS_PER_CLASS` | `0` | Distinct views per pill; `0` = all |
| `PILL_BATCH_SIZE` | `16` | Embedding batch size |
| `PILL_GALLERY_OCR` | `1` | OCR reference images when metadata lacks imprint |
| `PILL_DEVICE` | `auto` | `auto`, `cuda`, `mps` or `cpu` |
| `PILL_IMPRINT_CONFLICT_THRESHOLD` | `0.45` | Below this, imprints contradict |
| `PILL_IMPRINT_COMPATIBLE_THRESHOLD` | `0.85` | At/above this, imprints are compatible |
| `PILL_IMPRINT_MIN_CHARS` | `2` | Shorter imprints are partial evidence only |
| `PILL_IMPRINT_MIN_LENGTH_RATIO` | `0.60` | Large length gaps become uncertain |
| `PILL_IMPRINT_PARTIAL_MAX_SIMILARITY` | `0.60` | Cap for partial/uncertain imprints |
| `PILL_IMPRINT_NO_TOKEN_CONFLICT_BELOW` | `0.80` | No shared token + below this = conflict |
| `PILL_OCR_RELIABLE_CONFIDENCE` | `0.55` | Below this, OCR cannot confirm a candidate |
| `PILL_IMPRINT_RELIABLE_CONFIDENCE` | `0.55` | Below this, an imprint read is not reliable evidence |
| `PILL_TIER_MATCH_THRESHOLD` | `0.85` | Calibrated probability needed for a `match` tier |
| `PILL_TIER_UNCERTAIN_THRESHOLD` | `0.50` | Calibrated probability needed for an `uncertain` tier |
| `PILL_MARGIN_MIN` | `0.10` | The leader must beat the best other pill by this much |
| `PILL_MIN_TOKENS` | `2` | Tokens an imprint needs before it is strong evidence |
| `PILL_CALIBRATION_MODEL` | `calibration_model.json` | Trained calibration artifact (validated `pill-calibration-v3`; fallback model when absent) |
| `PILL_METRIC_MODEL` | `metric_model.json` | Trained metric projection. Present but intentionally inactive until consumer-domain validation |
| `PILL_VISUAL_MIN` | `0.55` | Minimum visual evidence for a candidate |
| `PILL_MIN_COVERAGE` | `0.90` | Minimum evidence coverage for a candidate |
| `PILL_OCR_ENABLED` | `1` | Set `0` to disable query-time OCR |
| `PILL_OCR_MAX_DIMENSION` | `384` | OCR input cap (latency/size trade-off) |
| `PILL_OCR_MIN_CONFIDENCE` | `0.25` | Minimum EasyOCR confidence |
| `PILL_OCR_MAX_VARIANTS` | `4` | OCR preprocessing/orientation variants |
| `PILL_MAX_UPLOAD_MB` | `15` | Upload size limit |
| `PILL_TORCH_THREADS` | `4` | CPU threads for torch models |
| `PILL_HOST` / `PILL_PORT` | `127.0.0.1` / `8000` | API bind address |
| `PILL_LOG_LEVEL` | `INFO` | Uvicorn/app log level |

Segmentation parameters and score weights live in `config.py` as named
constants.

---

## Dataset notes

The bundled `sampleData/` is the **C3PI sample subset**, not the full C3PI
corpus:

- 1 reference NDC (`00781-2823-13`, Fluoxetine 10 MG Oral Capsule)
- 2 high-resolution reference views (NLM + RXNAV)
- 17 consumer/layout rows, 29 image files in total
- Reference metadata: `sampleData/reference/reference_sample.xlsx`
- Consumer metadata: `sampleData/consumer/sample_images.xlsx`
- Reference metadata lacks Part, imprint, colour and shape

The full C3PI **reference** archive is also present locally in this workspace:

- `datasets/C3PI/reference/rximage.zip` — 7,344,200,543 bytes, SHA-256
  verified, 48,328 ZIP entries, 48,318 files extracted
- `datasets/C3PI/metadata/` — official directory tables, `rximage.MD5` and
  layout documentation (56.97 MB)
- Current gallery: **8,472 reference views / 4,236 pill groups**, built from
  reference images only

The full **consumer-grade** image set has not been downloaded. The bundled
`sampleData/consumer/` images are used for the held-out smoke evaluation, so
metrics remain a smoke test rather than a benchmark:

- 7 eligible consumer queries (10 excluded as gallery/reference-layout/duplicate
  or missing files) in the current run;
- all 7 share the single sample product NDC (`00781-2823-13`), so Top-1 is
  measured against one product group, not a broad catalogue;
- evaluation runs never add consumer images to the gallery.

Four recovered consumer images are kept as safety regression fixtures in
`tests/fixtures/known_failures/` (correct APO/CIP `250`, blue/white capsule,
`L484`, red `G2`). A fifth image referenced in the original bug report was not
present locally and has not been invented.

The loader auto-detects XLS/XLSX, CSV, TSV and pipe-delimited metadata, maps
common C3PI column names, preserves NDC/NDC11/Part/RxCUI/provenance, and groups
rows by `ndc11 + part`. Empty Part values are preserved, never guessed. It does
not assume that every training image has a reference image.

---

## Limitations

- **Visual similarity only.** Scores are not probabilities and cannot confirm
  chemical composition, dosage or manufacturer. Pharmacist verification is
  mandatory.
- **Smoke-test evaluation.** The gallery now has 4,236 pill groups, but the
  held-out evaluation uses only the bundled consumer images (7 eligible
  queries), so ranking metrics are still a smoke test, not a benchmark.
- **Real-world domain gap is not fully measured.** The official C3PI
  consumer/training images are not downloaded locally. Consumer-domain
  accuracy, real pharmacy lighting and open-set rejection remain unproven at
  scale.
- **No open-set evidence yet.** Unknown-pill rejection is implemented and
  exercised with synthetic embeddings and the four known-failure fixtures, but
  it cannot be measured on the bundled sample because there are no queries
  outside the gallery.
- **OCR character accuracy is unmeasured.** No broad annotated ground-truth
  imprint corpus is available, so the evaluator reports
  `insufficient_annotations` instead of a fabricated score.
- **The metric-learning projection is inactive.** It improved gallery-pair MRR
  on validation/test, but not validation Top-1, and it reduced the consumer APO
  query similarity. Activating it without consumer-domain validation would be
  unsafe.
- **OCR and image preprocessing dominate CPU latency.** Imprint reading is
  sensitive to imprint depth, contrast and resolution, and preprocessing
  (decode/normalization/segmentation) is the largest measured stage. Blank or
  worn imprints fall back gracefully, but the imprint term is then unavailable
  and the result is reported as uncertain. Lower `PILL_OCR_MAX_DIMENSION` or set
  `PILL_OCR_ENABLED=0` if you need faster responses.
- **Reference OCR is imperfect.** Some reference imprints are missing or only
  partially read. Missing imprints are reported as missing, never filled in.
- **CPU latency.** With the full gallery plus EasyOCR, the measured warm CPU
  latency is **p50 ~3133 ms / p95 ~3660 ms** on this machine, above the
  2-second smoke-test target. Matcher imprint comparisons are cached per
  distinct reference imprint to limit the overhead.
- **Layout-dependent preprocessing.** Studio/layout images segment well; very
  cluttered backgrounds, multiple loose pills, glare, blur or extreme angles can
  still confuse contour selection.
- **Training images are not a gallery.** Indexing consumer images would inflate
  coverage but leak evaluation data; the current design deliberately avoids it.
- **CR2 support** depends on the Pillow build and installed raw plugins; convert
  to JPEG/TIFF if a raw file cannot be opened.

---

## Safety

This project is for **educational and research use only**. It must not be used
to make clinical or dosing decisions. Always verify a pill with a pharmacist or
a validated analytical method.

C3PI data is provided under the ODC Open Database License (ODbL), was sunset in
2018, and is intended for research and development. No new images or identifier
updates are expected.
