# DeepGuard AI: Comprehensive Hardware Audit & Compute Resource Plan

**Date of Audit:** September 2026  
**Environment:** Local Windows Laptop Deployment  
**Lead Roles:** Lead ML Engineer, Computer Vision Researcher, MLOps Engineer  

---

## 1. Physical Hardware & System Specifications

| Hardware Component | Detected Specification | Scientific Implication for ML Pipeline |
|---|---|---|
| **CPU** | AMD Ryzen (Family 25, Model 80, Stepping 0) • **12 Logical Threads** (6 Cores / 12 Threads) | Highly capable multi-threaded data loading, OpenCV video decimation, and multi-core CPU feature extraction. Fast batch tensor inference. |
| **System RAM** | **16.0 GB** (15.34 GB usable, ~10 GB free under baseline load) | Capable of holding in-memory mini-batches, frame caches, and feature tensors up to 4,000 frames without paging to disk. |
| **GPU (Discrete)** | **AMD Radeon™ RX 6500M** (4,278,190,080 bytes = **4.0 GB VRAM**) | Mobile discrete GPU. PyTorch currently runs in CPU mode on Python 3.14 (AMD ROCm is Linux-native; Windows DirectML runtime can be leveraged via ONNX Runtime DirectML). |
| **GPU (Integrated)** | AMD Radeon™ Graphics (512 MB shared) | Display driving and GUI rendering. |
| **Disk Storage (Drive D - Workspace)** | **247.00 GB Total • 191.69 GB Available** | Substantial disk space available for datasets, model checkpoints, and experimental logs. |
| **Disk Storage (Drive C - System)** | **228.36 GB Total • 72.51 GB Available** | Dedicated to OS, system caches, and runtime wheels. |
| **Operating System** | Microsoft Windows 11 (AMD64 build 26200) | Native Windows PowerShell environment. |
| **Python Runtime** | **Python 3.14.0 (64-bit AMD64)** | Cutting-edge Python release. |
| **PyTorch Runtime** | **PyTorch 2.14.0+cpu** + TorchVision 0.29.0+cpu | Verified CPU-optimized vectorization (AVX2/FMA). |

---

## 2. Resource Constraints & Storage Budget Allocation

### 2.1 Dataset Storage Budget (Drive D: 191.69 GB Available)
- **Hard Rule**: Deepfake video archives (FF++, DFDC, DeeperForensics) range from 500 GB to 4 TB in raw uncompressed formats. **Attempting to download entire uncurated archives will immediately exhaust local storage and network bandwidth.**
- **Allocated Storage Ceiling**: **40.0 GB maximum** (utilizing only 20.8% of available space on Drive D):
  - Primary Training & In-Domain Validation Cache (FF++ c23 Decimated Frames): **18.0 GB**
  - Cross-Dataset Evaluation Cache (Celeb-DF v2 Curated Frames): **8.0 GB**
  - Robustness & Perturbation Test Suite (DeeperForensics-style transformations): **6.0 GB**
  - Model Checkpoints, Logs, and Visual Artifacts (`checkpoints/`, `reports/`): **5.0 GB**
  - Buffer Margin: **3.0 GB**

---

## 3. Training & Inference Compute Budget Estimates

### 3.1 Architecture Suitability Matrix (Given 12 CPU Threads + 16GB RAM)

| Model Family | Parameter Count | Training Speed (CPU 12-Thread) | Memory Footprint (Batch=16, 224x224) | Recommendation |
|---|---|---|---|---|
| **EfficientNet-B0** | ~5.3M params | ~14–18 ms/frame (~55 FPS) | ~420 MB | ⭐ **Primary Recommended Spatial Backbone** (Optimal speed/accuracy trade-off, low memory, transfer learning ready). |
| **ResNet-18** | ~11.2M params | ~16–22 ms/frame (~48 FPS) | ~510 MB | ⭐ **Secondary Baseline** (Highly reproducible reference benchmark). |
| **ConvNeXt-Femto / Tiny** | ~5.2M – 28M | ~28–45 ms/frame (~25 FPS) | ~750 MB | Good exploratory candidate for fine-grained texture modeling. |
| **Xception** (FF++ standard) | ~22.8M params | ~60–85 ms/frame (~14 FPS) | ~1.1 GB | Heavy for CPU-only training from scratch; used via pretrained feature extraction. |
| **Vision Transformer (ViT-B/16)** | ~86.6M params | ~220–350 ms/frame (~3 FPS) | ~2.8 GB | ❌ **Not recommended for local CPU training** (High FLOPs, prone to overfitting on small data). |

### 3.2 Estimated Training Time Budget (10,000 Extracted Faces / Frames)
- **Dataset Size**: 10,000 aligned crops ($224 \times 224 \times 3$) = approx. 1.5 GB in memory.
- **Batch Size**: `batch_size = 16` (625 steps per epoch).
- **Time per Epoch** on 12 CPU threads (EfficientNet-B0 with PyTorch vectorization):
  $$625 \times 0.28\text{ seconds/batch} \approx 175\text{ seconds} \approx \mathbf{2.9\text{ minutes/epoch}}$$
- **15-Epoch Training Run**: $\mathbf{\approx 43.5\text{ minutes}}$ total training wall-clock time.
- **Feasibility Verdict**: **100% Feasible on current laptop hardware** when training on curated, decimated face frames with transfer learning from ImageNet-pretrained weights!

---

## 4. Hardware Optimization Tactics

1. **Decoupled Preprocessing**: Extract and cache standardized face crops ($224 \times 224$) and 2D FFT spectra ($256 \times 256$) to Drive D **once**, rather than reading raw MP4 video streams repeatedly during training loops.
2. **PyTorch Multi-threading**: Configure `torch.set_num_threads(10)` to utilize the 12 logical AMD Ryzen cores without starving OS and UI background tasks.
3. **Data Pre-caching**: Store feature arrays in memory-mapped NumPy arrays (`.npy`) or PyTorch tensor cache for zero-overhead I/O during gradient updates.
4. **DirectML Acceleration Option**: For deployment inference, ONNX Runtime with DirectML execution provider can tap the AMD Radeon RX 6500M 4GB GPU on Windows 11.
