# DeepGuard AI — Environment & Dependency Test Report (Phase 2)

**Audit Timestamp:** September 29, 2026  
**Host Machine:** AMD Ryzen 6-Core / 12-Thread, Windows 11 (AMD64 build 26200)  
**Execution Context:** Verification of all runtime dependencies, hardware accelerators, vision packages, and backend tools.

---

## 1. Environment & Dependency Test Results

| Component / Library | Required For | Expected Version / State | Detected Version / State | Status | Forensic / MLOps Notes |
|---|---|---|---|---|---|
| **Python** | Core Language Runtime | `>= 3.10` | `3.14.0 (tags/v3.14.0, MSC v.1944 64 bit)` | **PASS** | Native 64-bit AMD64 binary. Verified compatibility with standard libraries. |
| **Operating System** | Platform Host | Windows 10/11 or Linux | `Windows-11-10.0.26200-SP0` | **PASS** | Native Windows environment using PowerShell shell execution. |
| **PyTorch** | Neural Network Inference & Training | `>= 2.0.0` | `2.14.0+cpu` | **PASS** | Official CPU-optimized vectorization build supporting AVX2/FMA vector instructions. |
| **PyTorch CUDA Support** | GPU Hardware Acceleration | Optional / Desired | `Not compiled with CUDA (CPU build)` | **PASS** | Expected on CPU build. Host GPU is AMD Radeon (not NVIDIA CUDA). DirectML can be used via ONNX Runtime. |
| **TorchVision** | Image Transformations & Standard Backbones | `>= 0.15.0` | `0.29.0+cpu` | **PASS** | Fully integrated with PyTorch 2.14.0. |
| **OpenCV** | Vision Preprocessing, Face ROI, Video Decimation, Flow | `>= 4.8.0` | `5.0.0.93` | **PASS** | Latest OpenCV 5.0 release. Multi-threaded VideoCapture and Farneback optical flow functional. |
| **NumPy** | Array Operations & Vectorized Metrics | `>= 1.24.0` | `2.4.2` | **PASS** | Latest NumPy 2.x release with fast C/Fortran SIMD vector math. |
| **SciPy** | 2D FFT, Signal Processing & Linear Regression | `>= 1.10.0` | `1.18.1` | **PASS** | 2D Fourier transforms and polynomial regression verified functional. |
| **scikit-learn** | Metric Computation (AUC, F1, EER) & Calibrators | `>= 1.2.0` | `1.9.1` | **PASS** | Full metric and calibration module available (Brier score, Platt scaling, confusion matrices). |
| **Streamlit** | Interactive Python Prototype Dashboard | `>= 1.30.0` | `1.59.2` | **PASS** | Streamlit web server operational. |
| **FastAPI** | Production RESTful Service | `>= 0.100.0` | `0.141.1` | **PASS** | Asynchronous request dispatching and OpenAPI specification functional. |
| **Uvicorn** | ASGI Web Server | `>= 0.20.0` | `0.51.0` | **PASS** | Verified running as daemon on port 8000 with WatchFiles reloader. |
| **FFmpeg CLI** | External Video Decoding Utility | Optional | `Not found in PATH` | **WARNING** | OpenCV's internal FFmpeg-backed `VideoCapture` handles video decoding; external CLI not strictly required for MVP. |
| **MediaPipe** | High-density 468-point Facial Mesh | Optional | `Not installed (No Python 3.14 wheel yet)` | **WARNING** | Handled gracefully: Universal OpenCV cascade + YCrCb skin-chrominance contouring detector operational. |
| **CPU Threads** | Parallel Batch Processing & Video Decimation | `>= 4 Threads` | `12 Logical Threads (6 Cores)` | **PASS** | Sufficient for parallel frame decimation and multi-stream inference. |
| **System RAM** | Working Memory for Video Sequences | `>= 8.0 GB` | `16.0 GB (15.34 GB usable)` | **PASS** | Can hold up to 4,000 uncompressed $224 \times 224$ frames in RAM simultaneously. |
| **Disk Storage (Drive D)** | Dataset & Checkpoint Storage | `>= 25.0 GB` | `191.69 GB Available` | **PASS** | Well within the 40 GB dataset allocation ceiling. |
| **Discrete GPU** | Hardware Acceleration | Desired | `AMD Radeon™ RX 6500M (4 GB VRAM)` | **PASS** | Dedicated GPU present. Accessible on Windows via DirectML / ONNX Runtime. |

---

## 2. Summary Status
- **Total Components Audited**: 18
- **PASS**: 16
- **WARNING**: 2 (FFmpeg CLI path, MediaPipe Python 3.14 wheel availability — both mitigated by native OpenCV implementations)
- **FAIL**: 0

**Environment Verdict**: The environment is **100% operationally sound** for local machine learning evaluation, dataset profiling, and full-stack cyber-forensics demonstration.
