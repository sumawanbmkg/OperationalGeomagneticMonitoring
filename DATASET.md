# Dataset Management

Datasets and large model checkpoints are **not stored in this GitHub repository**.
They are hosted on **Zenodo** for persistent archiving and citation.

---

## Zenodo DOI

(Add Zenodo DOI after upload)

---

## Download Instructions

### Option 1: Direct Download (wget)

```bash
# Set dataset DOI
DOI="10.5281/zenodo.XXXXXXX"

# Download all datasets
wget -O dataset.zip "https://zenodo.org/record/${DOI}/files/dataset.zip?download=1"
unzip dataset.zip -d data/
```

### Option 2: Zenodo Web UI

1. Visit `https://zenodo.org/record/XXXXXXX`
2. Browse files
3. Download individual files as needed

---

## Dataset Manifest

| Dataset | Size | Format | Required For |
|---------|------|--------|--------------|
| `scalogram_v3_cosmic_final.h5` | ~10 GB | HDF5 | Training (full pipeline) |
| `scalogram_v8_hard_negatives.h5` | ~7 GB | HDF5 | Hard negative mining |
| `scalogram_v8_true_negatives.h5` | ~10 GB | HDF5 | Balanced training |
| `model_checkpoints.zip` | ~1.5 GB | ZIP (.pth) | Inference & replication |
| `laws.zip` | ~236 MB | ZIP | Geomagnetic law priors |
| `RFC_V1_2026_PRE_REPLICATION.zip` | ~354 MB | ZIP | Full replication package |

---

## Expected Directory Layout

After downloading and extracting, arrange files as:

```
scalogramv3/
├── scalogram_v3_cosmic_final.h5       # Training data
├── scalogram_v8_hard_negatives.h5     # Hard negatives
├── scalogram_v8_true_negatives.h5     # True negatives
├── checkpoints/
│   ├── final.pth                      # Best final checkpoint
│   ├── best_entropy.pth               # Best entropy checkpoint
│   ├── best_val.pth                   # Best validation checkpoint
│   ├── v3_latest_checkpoint.pth       # V3 checkpoint
│   ├── v3_fusion_checkpoint.pth       # Fusion model
│   └── v3_v8_*.pth                    # V8 checkpoints
├── models/
│   ├── final.pth                      # Final production model
│   ├── best_entropy.pth               # Best entropy model
│   └── best_val.pth                   # Best validation model
├── laws/
│   ├── priors/                        # Station-specific priors (*.pt)
│   └── laws.zip                       # Full law data
└── RFC_V1_2026_PRE_REPLICATION/       # Replication package
```

---

## Dataset Generation

To regenerate these datasets from raw magnetometer data, run:

```bash
# Full data pipeline from raw IAGA-2002 files
python ulf1_run_pipeline.py          # Step 1: ULF1 feature extraction
python ulf2_feature_extractor.py     # Step 2: ULF2 features
python V3_Compile_HDF5_Final.py      # Step 3: Compile HDF5 dataset
```

---

## Related Publications

When using these datasets, please cite the associated Zenodo record and the main paper.
