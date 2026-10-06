# DeepGuard AI — AI-Powered Deepfake Detection Platform

[![Python](https://img.shields.io/badge/Python-3.14%20%7C%203.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-ff4b4b.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-13%20Passed-brightgreen.svg)]()

> **Technical Seminar Prototype & Production-Ready MVP**  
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

### 3.2 Run the Cyber-Forensics Streamlit Web App
Launch the interactive graphical dashboard designed for seminar demonstrations:
```bash
streamlit run frontend/streamlit_app.py
```
Open your browser at `http://localhost:8501`.

### 3.3 Run the FastAPI REST Server
Start the high-performance async backend:
```bash
python backend/main.py
```
API Documentation and Swagger UI are available at:
`http://localhost:8000/docs`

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

## 🎓 7. Technical Seminar Presentation Guide

When presenting DeepGuard AI:
1. **Highlight the Research Gap**: Previous solutions test either spatial artifacts or frequency artifacts in isolation. DeepGuard AI unifies all three (Spatial + Temporal + Frequency).
2. **Demonstrate Explainability**: Show that clicking on suspicious frames reveals the exact forensic trigger (e.g., optical flow motion flicker or boundary blending seam).
3. **Demonstrate Stability**: Explain that perturbation testing (compressing or resizing) checks whether the model's confidence collapses or remains robust under real-world social media degradation.
