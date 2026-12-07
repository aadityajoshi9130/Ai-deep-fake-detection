# DeepGuard AI — AI-Powered Deepfake Detection Platform

[![Python](https://img.shields.io/badge/Python-3.14%20%7C%203.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-ff4b4b.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-13%20Passed-brightgreen.svg)]()

> **AI-Powered Deepfake Detection Platform**
> *Developed for digital forensics, content moderation, and cybersecurity research.*

---

## 🌟 1. Core Innovation: Tri-View Evidence Fusion

Traditional deepfake detectors rely on a single analysis stream (e.g., standard CNNs or temporal models), making them vulnerable to compression, resolution changes, or novel synthesis methods.

**DeepGuard AI** introduces a unified **Tri-View Architecture** that extracts orthogonal cues across three independent domains:

```
                            INPUT MEDIA
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
 🔍 SPATIAL DOMAIN        ⏱️ TEMPORAL DOMAIN       ⚡ FREQUENCY DOMAIN
 • Boundary seams        • Optical flow flux      • 2D Fourier Transform
 • Texture irregularity  • Frame-to-frame jitter  • Azimuthal radial decay
 • Deep CNN embeddings   • Identity drift         • Periodic grid spikes
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                ▼
                   FEATURE FUSION ENGINE
                   Ws·Spatial + Wt·Temporal + Wf·Frequency
                                │
                                ▼
                     FINAL FORENSIC REPORT
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
  CALIBRATED CONFIDENCE   VISUAL EVIDENCE        PREDICTION STABILITY
  "Possibly Fake — 87%"   Heatmaps, FFT,         Original vs. Resized
                          Suspicious Frames      vs. Compressed
```

---

## 🔬 2. Key Product Principles

### Nuanced, Honest Scientific Labeling
DeepGuard AI **never** claims:
> *"This media is 100% fake / proven fake."*

Instead, following digital forensics best practices, the system outputs:
> **`Possibly Fake — 87.4% model confidence`**

accompanied by explainable visual heatmaps, frequency spectra, and stability ratings.

---

## 🚀 3. Quickstart Guide

### 3.1 One-Click Windows Launch (Recommended for Any Computer)
Simply double-click or run:
```cmd
run.bat
```
This automatically:
- Detects Python on your system (`python` or `py`).
- Creates and activates an isolated virtual environment (`venv`).
- Automatically installs missing dependencies from `requirements.txt`.
- Starts the platform and opens the Cyber-Forensics Web UI in your browser (`http://localhost:8000`).

### 3.2 Manual Setup & Installation
```bash
pip install -r requirements.txt
```

### 3.3 Run the Cyber-Forensics Streamlit Web App
Launch the interactive dashboard:
```bash
streamlit run frontend/streamlit_app.py
```
Open your browser at `http://localhost:8501`.

### 3.4 Run the FastAPI REST Server
Start the high-performance async backend:
```bash
python backend/main.py
```
API documentation and Swagger UI are available at
[http://localhost:8000/docs](http://localhost:8000/docs).

### 3.5 Experimental Generator-Isolated Image Training

The experimental image-training workflow is separate from production inference and does
not change the video detector. It requires a curated source catalog with verified labels,
license and training/evaluation permissions, generator names, identity IDs, and original
image IDs. The example catalog at `configs/demo_sources.example.csv` is a template, not
an approved or populated dataset; verify each source and its terms before use.

1. Create a completed catalog CSV based on the example, then acquire its authorized media:
   ```bash
   python scripts/download_demo_dataset.py --catalog configs/demo_sources.csv --output data/demo --samples-per-class 20
   ```
2. Select a fake generator value present in that catalog and reserve it exclusively for
   the test split:
   ```bash
   python scripts/prepare_image_generator_splits.py --data-root data/demo --held-out-generator generator-name
   ```
3. Train into a new, non-existing run directory. The original checkpoint is used as the
   baseline/initialization and is not overwritten:
   ```bash
   python training/train_backbone.py --splits-dir data/demo/metadata --checkpoint-dir checkpoints/demo_image/run-unique-name
   ```

The split builder rejects duplicate image content and keeps linked identities and original
images together. Training calibrates thresholds on validation data and reports a comparison
against the original checkpoint on the held-out generator, including per-generator metrics.
No curated image catalog or media is included in this repository, so no experimental
checkpoint or generalization result is provided by default.

---

## 📡 4. REST API Specification

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/media` | Upload image or video and initiate asynchronous forensic job |
| `GET` | `/api/v1/analysis/{job_id}` | Poll progress (0–100%) and current execution step |
| `GET` | `/api/v1/analysis/{job_id}/result` | Retrieve full Tri-View predictions, scores, and evidence |
| `GET` | `/api/v1/reports/{job_id}/download` | Export downloadable JSON forensic audit report |

---

## 🧪 5. Running the Test Suite

Run the complete automated unit and integration test suite:
```bash
python -m pytest -v
```

All 13 test suites validate:
- 2D Fast Fourier Transform and azimuthal radial decay
- Synthetic high-frequency periodic grid detection
- Facial boundary discontinuity and skin texture residuals
- Inter-frame optical flow acceleration and embedding drift
- Tri-View feature fusion and confidence calibration
- Multi-scale perturbation stability testing
- FastAPI endpoints and status polling

---

## 📂 6. Repository Layout

```text
deepguard-ai/
├── frontend/
│   └── streamlit_app.py       # Cyber-forensics Streamlit dashboard
├── backend/
│   ├── main.py                # FastAPI entrypoint
│   ├── job_store.py           # Thread-safe in-memory job registry
│   ├── api/                   # REST route handlers
│   │   ├── upload.py
│   │   ├── analysis.py
│   │   └── reports.py
│   ├── services/              # Orchestration services
│   │   ├── image_service.py
│   │   ├── video_service.py
│   │   └── stability_service.py
│   └── schemas/               # Pydantic data models
│       ├── analysis.py
│       └── prediction.py
├── ml/
│   ├── spatial/               # Spatial boundary & CNN feature engine
│   ├── temporal/              # Optical flow & sequence jitter engine
│   ├── frequency/             # 2D FFT & azimuthal integration engine
│   └── fusion/                # Calibrated Tri-View fusion engine
├── preprocessing/             # Universal face detector, video decimation
├── explainability/            # Anomaly heatmaps, timeline, suspicious frames
├── samples/                   # Authentic & synthetic test generators
├── tests/                     # Comprehensive pytest test suite
├── requirements.txt
└── README.md
```

---


## 🔎 7. Using Analysis Features

1. **Review evidence streams**: Compare spatial, temporal, and frequency analysis alongside the combined result.
2. **Inspect visual evidence**: Review heatmaps and suspicious video frames to understand which regions or timestamps contributed to the analysis.
3. **Check prediction stability**: Compare results across supported resizing and compression variants to see how input changes affect the output.
```
