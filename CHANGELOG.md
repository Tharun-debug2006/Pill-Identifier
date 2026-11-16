# Changelog

## [Unreleased] — accuracy and safety hardening

### Added

- `visual_normalization.py`: CIELAB exposure normalization, conservative glare
  attenuation and aspect-preserving letterboxing before embedding.
- Structured OCR evidence: per-token confidence, quality, reliability and reason
  codes; conservative aggregation; length-one rejection; safe numeric-spacing
  repair; constrained multi-view context OCR.
- `segmentation_status` and `segmentation_reason_codes`
  (`no_pill_detected`, `multiple_pills_detected`, `pill_too_small`,
  `pill_too_large`, `segmentation_failed`) plus candidate count and area ratio.
- `calibration.py` rewritten around a schema-validated JSON artifact
  (`pill-calibration-v3`): learned logistic combiner, isotonic calibration,
  exact three-tier labels and non-bypassable gates.
- Learned features `query_token_coverage`, `reference_token_coverage`,
  `imprint_reliable` and `ocr_reliable`.
- `splits.py`, `train_calibration.py`, `metric_learning.py`, `train_metric.py`
  and `requirements-dev.txt`.
- API response fields: `tier`, `tier_key`, `reason_codes`, `gates_passed`,
  `calibrated_score`, `evidence` and `disclaimer` (shape preserved otherwise).
- `tests/test_segmentation.py`, `tests/test_ocr_evidence.py`,
  `tests/test_calibration.py`, `tests/test_api_safety.py`,
  `tests/test_known_failures.py` and `tests/test_evaluation_metrics.py`.
- `evaluate.py` now reports Top-1/Top-3, wrong-confident rate (all and claimed),
  coverage/abstention, selective accuracy/risk, tier confusion, grouped product
  splits, OCR character accuracy, warm p50/p95 latency and a wrong-confident
  regression gate against `baseline_evaluation_report.json`.
- Light, clinical UI (`static/index.html`): persistent sticky safety banner,
  upload → safety → analysis → outcome → reference comparison → evidence table
  → rejected rows → latency footer; distinct tier styling; safe `textContent`
  rendering; phone layout without horizontal overflow.

### Changed

- Ranking is now controlled by the trained, calibrated combiner. Fixed weights
  remain diagnostic only.
- Full gallery rebuilt with `resnet18-imagenet1k-v1-lab-letterbox-v2`
  (8,472 views / 4,236 groups, zero skipped).
- Calibration trained on deterministic `NDC11 + Part` group splits
  (2,979/641/616) with generic one-token OCR-omission augmentation.
- Test suite expanded to **50 passing tests**.
- README documents the new API semantics, gates, measured results and limits.

### Safety outcomes

- APO/CIP `250` still returns `Candidate match with supporting evidence`
  (NDC `60505130801`).
- Blue/white visual-only capsule returns `No reliable match`.
- Low-confidence `L484` returns `No reliable match`.
- Red `G2` OCR read `2` returns `No reliable match`.
- Measured wrong-confident rate is 0.0%; the evaluator fails if it rises above
  the preserved baseline.

### Notes

- Full C3PI consumer/training images are not locally available, so real-world
  domain-gap and open-set benchmarks remain limited.
- Only 7 eligible consumer evaluation images exist locally, all for one product.
- OCR character accuracy cannot be reported without annotated imprints.
- The learned metric projection is implemented but intentionally inactive: it
  improved gallery-pair MRR but not validation Top-1 and reduced consumer-query
  similarity.
- Four recovered failure images are regression fixtures; a fifth referenced
  image was not present locally and was not invented.
