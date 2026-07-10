<img width="2752" height="1536" alt="PIMES_Earthquake_Precursor_Detection_Runtime" src="https://github.com/user-attachments/assets/3dde0f9c-b3da-48dc-9682-964d47fc0bcc" />
# Operational Geomagnetic Monitoring

> A spatio-temporal deep learning framework for earthquake early warning using
> geomagnetic signal variations across the Indonesian archipelago.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

---

## Overview

This repository provides the complete source code, evaluation pipeline, and
operational deployment scripts for a **geomagnetic-based earthquake early
warning system (EEWS)**. The system uses **Convolutional Neural Networks (CNNs)**
and **Spatio-Temporal Graph Neural Networks (ST-GNN)** to detect
pre-seismic magnetic anomalies from a network of 30+ magnetometer stations
operated by **BMKG** (Indonesian Agency for Meteorology, Climatology, and
Geophysics).

### Key Contributions

1. **Scalogram-based feature extraction** — Continuous Wavelet Transform (CWT)
   scalograms from ULF (0.01–0.1 Hz) magnetometer data
2. **Cosmic noise gate** — Rejection of solar-terrestrial contamination
   (Kp/DST filtering)
3. **Multi-task learning** — Joint optimization of detection, magnitude
   regression, and uncertainty estimation
4. **13-strategy evaluation** — Systematic comparison of training strategies
   including hard negative mining, class-balanced sampling, and curriculum
   learning
5. **Operational deployment** — Containerized FastAPI inference service with
   real-time data harvesting

---

## Repository Structure

```
scalogramv3/
├── DATASET.md                    # Dataset access & Zenodo information
├── LICENSE                       # MIT License
├── README.md                     # This file
├── .gitignore                    # Git exclusion rules
├── V3_Model.py                   # Core deep learning model architecture
├── V3_Train.py                   # Training pipeline
├── V3_Train_Final.py             # Final training configuration
├── V3_Compile_HDF5_Final.py      # HDF5 dataset compilation
├── V3_Evaluate.py                # Evaluation metrics & plots
├── hdf5_adapter_v8.py            # HDF5 data loading adapter
├── ulf1_feature_extractor.py     # ULF band feature extraction (phase 1)
├── ulf1_feature_extractor_historical.py  # Historical ULF1 extraction
├── ulf1_recovered_pipeline.py    # Recovery pipeline for ULF1
├── ulf2_feature_extractor.py     # ULF band feature extraction (phase 2)
├── ulf2_feature_extractor_historical.py  # Historical ULF2 extraction
├── ulf1_window_loader.py         # Windowed data loader
├── ulf1_window_loader_historical.py
├── ulf1_station_audit.py         # Station data quality audit
├── ulf1_validator.py             # Data validation module
├── ulf1_residualizer.py          # Residual signal computation
├── ulf1_output_writer.py         # Feature output writer
├── V3_Kp_Fetcher.py              # Kp index data fetch
├── V3_Cosmic_Processor.py        # Cosmic noise gate logic
├── V3_Debug_*.py                 # Debug/validation utilities
├── checkpoints/                  # Model weights (download from Zenodo)
├── models/                       # Final production models
├── architecture/                 # Model architecture documentation
├── utils/                        # Shared utilities (loss functions, metrics)
├── tests/                        # Unit tests
├── ScalogramV3_V8_Repository/    # V8 production repository
├── visualizations/               # Result plots & figures
├── deploy/                       # Deployment configuration
├── deployv8/                     # V8 deployment scripts
├── pull_real/                    # Latest V8 training pipeline
├── Bayesian/                     # Bayesian V9.x extensions
├── Blind_Test_Evaluation/        # 2026 blind test evaluation
└── eews_operational/             # Dockerized production service
```

---

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (recommended for training)
- See `requirements.txt` (production) or environment files in `venv_cuda_310/`

Core dependencies:
- `torch`, `torchvision`, `torchaudio`
- `numpy`, `scipy`, `pandas`
- `h5py` (HDF5 data I/O)
- `pywavelets` (CWT computation)
- `scikit-learn`, `lightgbm` (baseline models)
- `matplotlib`, `seaborn`, `plotly` (visualization)

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/sumawanbmkg/OperationalGeomagneticMonitoring.git
cd OperationalGeomagneticMonitoring
```

### 2. Set up Python environment

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or
.venv\Scripts\activate     # Windows

pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r eews_operational/requirements.txt
```

### 3. Download datasets

Follow instructions in [DATASET.md](DATASET.md) to download Zenodo-hosted
datasets and model checkpoints.

---

## Usage

### Training

```bash
# Full training pipeline
python V3_Train.py --config config_2026_blindtest.json

# V8 training with 13-strategy evaluation
cd pull_real && python V8_run.py
```

### Evaluation

```bash
# Blind test evaluation
python full_blind_test_pipeline.py

# Generate publication figures
python make_publication_figures.py
```

### Inference / Operational Deployment

```bash
# Docker deployment
cd eews_operational
docker-compose up --build

# API endpoint: http://localhost:8000/predict
```

---

## Dataset Access

All training datasets (HDF5 files) and model checkpoints are archived on
Zenodo. See [DATASET.md](DATASET.md) for download instructions and expected
directory layout.

**Do not upload large files to GitHub** — use the Zenodo archive instead.

---

## Citation

If you use this code or data in your research, please cite:

```bibtex
@article{sumawan2026operational,
  title={Operational Geomagnetic Monitoring via Spatio-Temporal Deep
         Learning for Earthquake Early Warning},
  author={Sumawan and BMKG Research Team},
  journal={Earth Science Informatics},
  year={2026},
  note={Under review}
}
```

And the dataset:

```bibtex
@dataset{sumawan2026geomagnetic,
  title={Geomagnetic spatio-temporal dataset for earthquake early warning},
  author={Sumawan and BMKG Research Team},
  publisher={Zenodo},
  year={2026},
  doi={10.5281/zenodo.XXXXXXX}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE)
file for details.

---

## Contact

**Sumawan** — BMKG (Indonesian Agency for Meteorology, Climatology, and
Geophysics)

Research repository for Earth Science Informatics publication.
