# Data Directory

This directory contains the C3PI dataset files. It is excluded from version control via `.gitignore`.

## Expected Structure

```
data/
├── sampleData/           # Bundled C3PI sample subset (included in repo)
│   ├── reference/
│   │   └── reference_sample.xlsx
│   └── consumer/
│       ├── sample_images.xlsx
│       └── sample_images.txt
└── C3PI/                 # Full C3PI dataset (downloaded separately)
    ├── reference/
    │   ├── rximage.zip   # ~7.3 GB reference images
    │   └── ...
    ├── training/
    │   └── PillProjectDisc*/  # Consumer images (~2.6 TB total)
    ├── metadata/
    │   └── *.xlsx, *.txt  # Directory tables
    └── download_manifest.json
```

## Obtaining the Data

### Sample Data (included)
The `sampleData/` directory is included in the repository and contains one pill (NDC 00781-2823-13, Fluoxetine 10 MG) with both reference and consumer images.

### Full C3PI Dataset (not included)
The full C3PI dataset must be downloaded separately due to its size:

```bash
# Show available resources
python src/dataset_catalog.py

# Download metadata tables first (small)
python src/dataset_downloader.py --resource metadata --download

# Download reference images (requires --confirm-large, ~7.3 GB)
python src/dataset_downloader.py --resource reference --download --confirm-large --verify

# Download specific training discs (optional, very large)
python src/dataset_downloader.py --resource training --discs 1-3 --download --confirm-large
```

See the [C3PI Catalogue](https://catalog.data.gov/dataset/computational-photography-project-for-pill-identification-c3pi) for more information.

## License

C3PI data is provided under the ODC Open Database License (ODbL). The dataset was sunset in 2018 and is intended for research and development only.