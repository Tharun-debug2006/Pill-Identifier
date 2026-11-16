# Models Directory

This directory contains trained model artifacts. These files are generated during training and are excluded from version control via `.gitignore`.

## Expected Files

```
models/
├── calibration_model.json    # Trained logistic combiner + isotonic calibration
├── metric_model.json         # Learned metric projection (optional, inactive by default)
└── baseline_evaluation_report.json  # Preserved baseline for regression testing
```

## Generating Models

### Calibration Model
The calibration model is trained on the gallery using deterministic product-group splits:

```bash
# Build the gallery first (if not already done)
python src/dataset_indexer.py --verbose

# Train calibration model
python src/train_calibration.py --negatives 3
```

This produces `calibration_model.json` with schema version `pill-calibration-v3`. The model is validated before activation.

### Metric Model (optional)
The metric projection is trained with supervised contrastive loss but is intentionally inactive by default:

```bash
python src/train_metric.py --epochs 20
```

This produces `metric_model.json`. The projection is only activated when its validation report explicitly records an improvement.

## Model Artifacts

### calibration_model.json
- **Format**: JSON (non-executable, schema-validated)
- **Schema**: `pill-calibration-v3`
- **Contents**: Logistic regression coefficients, intercept, isotonic calibration knots, metadata
- **Validation**: Checked on load for schema version, feature names, finite values, and calibration consistency
- **Fallback**: An explicitly untrained fallback is used when the artifact is missing or invalid

### metric_model.json
- **Format**: JSON
- **Schema**: `pill-metric-v1`
- **Contents**: Residual projection weights, alpha parameter, metadata
- **Status**: Intentionally inactive until consumer-domain validation improves

## Usage

The models are automatically loaded by the matcher when the API starts. If a valid trained calibration model exists, it enables the "Candidate match with supporting evidence" tier. Without it, the matcher can still rank references but can never claim a match.

## License

Model artifacts are derived from the C3PI dataset (ODbL) and are for research/educational use only.