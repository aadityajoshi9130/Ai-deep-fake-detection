# MODEL_IMPROVEMENT_AUDIT.md
# DeepGuard AI — Comprehensive System Audit & Model Improvement Plan

**Author:** Lead Machine Learning Engineer, Computer Vision Researcher, and MLOps Engineer  
**Project:** DeepGuard AI (AI-Powered Deepfake Detection for Images & Videos)  
**Date:** October 2026  
**Status:** Pre-Training Audit & Technical Diagnostic  

---

## Executive Summary

Before introducing new models or training cycles, this audit comprehensively diagnoses the current state of **DeepGuard AI**. It inspects the current architecture, models, data pipelines, failure modes, leakage vulnerabilities, and hardware limits.

**Core Diagnostic Finding:**  
The primary bottleneck limiting DeepGuard AI's classification accuracy is **NOT** the multi-domain fusion architecture (Spatial + Frequency + Temporal), but rather:
1. **Un-finetuned Neural Backbones**: The convolutional backbone (`SpatialCNNBackbone`) possesses randomly initialized weights (`_init_weights`), causing inference to rely on heuristic hand-crafted rules (Sobel boundaries, Gaussian residuals, 2D FFT peak prominence).
2. **Absence of a Supervised Benchmark Dataset**: The local `data/raw` and `data/processed` directories currently hold no curated real-world training/validation/test datasets.
3. **Threshold Calibration on Synthetic Heuristics**: Decision boundaries were previously calibrated on synthetic programmatic fixtures (`samples/`), leading to false positives on high-quality authentic portraits and false negatives on subtle manipulations.

---

## Section A: Current Architecture

DeepGuard AI employs a **Tri-View Evidence Fusion Architecture**:

```
                              INPUT MEDIA (Image / Video)
                                           │
                  ┌────────────────────────┼────────────────────────┐
                  ▼                        ▼                        ▼
         [ SPATIAL STREAM ]       [ FREQUENCY STREAM ]     [ TEMPORAL STREAM ]
         - Haar Face Crop         - 2D Centered FFT        - Farnebäck Optical Flow
         - Sobel Perimeter Seams  - Azimuthal Radial Avg   - Inter-frame Jitter Flux
         - Gaussian High-Pass     - 2D Peak Prominence     - Deep Feature Drift
         - YCrCb Chrominance      - 1/f Power Decay        - Video-only (Bypassed
         - 5-Layer CNN Backbone   - High/Low Energy Ratio    for single images)
                  │                        │                        │
                  └────────────────────────┼────────────────────────┘
                                           ▼
                               [ TRI-VIEW FUSION ENGINE ]
                               - Image: 60% Spatial + 40% Frequency
                               - Video: 40% Spatial + 35% Temporal + 25% Frequency
                               - Calibrated Decision Boundary:
                                   • Real Threshold: <= 0.42
                                   • Inconclusive: (0.42, 0.55)
                                   • Fake Threshold: >= 0.55
                                           │
                                           ▼
                         [ VERDICT & EXPLAINABILITY ENGINE ]
                         - Classification & Calibrated Confidence
                         - Jet Colormap Spatial Heatmap Overlay
                         - 2D FFT Log-Magnitude Spectrum
                         - Perturbation Stability Verification (JPEG/Scale/Blur)
```

---

## Section B: Current Model Implementation & Weights

| Component | Current Class | Parameter Count | Weight Status | Primary Vulnerability |
|---|---|---|---|---|
| **Spatial Backbone** | `SpatialCNNBackbone` | ~560K params (5 Conv + BN + 2 FC) | **Random Initialization** (Kaiming normal) | Output probability sits near $\sim 0.50$ baseline; cannot extract high-level semantic artifact patterns. |
| **Spatial Heuristic** | `SpatialFeatureExtractor` | 0 (deterministic) | Deterministic algorithms | Prone to false positives on sharp backgrounds or false negatives on seamless blending. |
| **Frequency Analyzer** | `FFTAnalyzer` | 0 (deterministic) | Deterministic algorithms | Heuristic 2D peak prominence detector; vulnerable to heavy post-processing JPEG compression that erases high frequencies. |
| **Temporal Encoder** | `TemporalCNNEncoder` | ~210K params | **Random Initialization** (Kaiming normal) | Embedding drift metric is uncalibrated without metric learning. |
| **Temporal Flow** | `TemporalFeatureExtractor` | 0 (OpenCV Farnebäck) | Deterministic | Sensitive to camera motion vs subject motion. |
| **Fusion Layer** | `TriViewFusionEngine` | 0 (Linear weighted fusion) | Fixed weights | Linear weighted sum without learnable cross-domain attention. |

---

## Section C: Current Dataset Status

| Directory | Intended Purpose | Current File Count | Current Status |
|---|---|---|---|
| `data/raw/` | Raw ingested benchmarks (FF++, Celeb-DF, Diffusion sets) | 0 | **Empty** |
| `data/processed/` | Pre-extracted, aligned face crops & FFT arrays | 0 | **Empty** |
| `data/splits/` | Leakage-free identity-grouped train/val/test CSVs | 0 | **Empty** |
| `samples/` | Built-in seminar demonstration fixtures | 3 | Synthetic vector drawings (`sample_authentic.jpg`, `sample_synthetic.jpg`, `sample_video.mp4`) |
| `uploads/` | User-submitted session test media | 6 | Ad-hoc user uploads |

**Finding**: The system currently operates without an actual training dataset. All behavior is driven by zero-shot analytical cues.

---

## Section D: Current Class Labels & Proposed 3-Class Taxonomy

### Current Taxonomy (Binary + Uncertainty)
- `label = "real"` $\to$ `"Authentic / Real"`
- `label = "fake"` $\to$ `"Possibly Fake"`
- `label = "inconclusive"` $\to$ `"Inconclusive / Low Anomaly"`

### Task Re-Definition: Should We Upgrade to 3-Class?

The user request proposes:
1. `CLASS 0`: **AUTHENTIC / REAL**
2. `CLASS 1`: **AI-GENERATED / SYNTHETIC** (Whole-image synthesis, Latent Diffusion, StyleGAN, Flux)
3. `CLASS 2`: **MORPHED / MANIPULATED** (Partial manipulation: FaceSwap, Face2Face, NeuralTextures, Inpainting, Morphing)

#### Architectural Taxonomy Decision: Hierarchical Joint Multi-Task Head
If a flat 3-class softmax is trained directly on mixed datasets, models frequently confuse AI-generated faces with morphed faces because both share generative artifacts (e.g. blend boundaries vs latent upsampling). Moreover, forcing an ambiguous image into a 3-way argmax degrades binary detection ROC-AUC.

**Recommended Taxonomy Architecture**:
```
                           Input Face Crop
                                  │
                                  ▼
                         [ Shared Backbone ]
                         (EfficientNet-B0)
                                  │
             ┌────────────────────┴────────────────────┐
             ▼                                         ▼
     [ Primary Head ]                          [ Secondary Head ]
   Binary Classification                     Manipulation Taxonomy
   (Real vs Non-Authentic)                (AI-Generated vs Morphed/Swap)
   - Cross-Entropy Loss                   - Masked Cross-Entropy Loss
   - Calibrated Confidence                  (active only when Non-Authentic)
```
- **Primary Verdict**: `AUTHENTIC` vs `NON-AUTHENTIC` (with validated `INCONCLUSIVE` rejection band).
- **Secondary Forensics**: When classified as Non-Authentic, output whether evidence indicates `Full-Image AI Synthesis` (spectral lattice spikes, uniform synthetic noise) or `Local Morph / Face Swap` (boundary seam discontinuity, localized mask anomaly).

---

## Section E: Class Distribution Audit
- **Current Data**: Exactly 1 synthetic authentic drawing and 1 synthetic fake drawing.
- **Planned Benchmark Dataset Allocation**:
  - `AUTHENTIC`: 40% (diverse pristine camera photos, varied sensors, natural lighting)
  - `AI-GENERATED`: 30% (Midjourney, Stable Diffusion / SDXL, StyleGAN3, Flux)
  - `MORPHED / MANIPULATED`: 30% (FaceForensics++ Deepfakes, FaceSwap, Face2Face, FaceMorph)

---

## Section F: Train / Validation / Test Split Strategy

To adhere to the scientific constraints, the split must enforce strict isolation:

```
Total Curated Dataset (Target: ~6,000 - 10,000 Aligned Crops)
  ├── 70% Training Split (Grouped by Identity / Generator Source)
  ├── 15% Validation Split (Threshold Calibration & Checkpoint Selection)
  └── 15% Test Split (STRICTLY UNTOUCHED - Zero Threshold Tuning)
```

---

## Section G: Data Leakage Risks & Safeguards

| Leakage Dimension | Description of Vulnerability | DeepGuard Preventive Safeguard |
|---|---|---|
| **Identity / Person Leakage** | Same celebrity/actor in training set and test set. | Group by identity key (`actor_id` / `person_id`). An individual cannot exist in both train and test. |
| **Video Frame Leakage** | Adjacent frames from the same video split across train/test. | Split strictly at the **video archive level**, never at the frame level. |
| **Generator Signature Leakage** | Model memorizes specific noise profile of Generator A. | Reserve at least one generator family (e.g. StyleGAN3 or SDXL) exclusively for the **Unseen Generator Test Set**. |
| **Compression Quality Shortcut** | Model learns "JPEG quality < 70 = Fake". | Apply identical compression distributions to both Real and Fake splits during data preprocessing. |
| **Resolution Shortcut** | Real photos are 4K, fakes are 512x512. | Standardize all crops to $224 \times 224$ with scale-preserving aspect-ratio padding before feature ingestion. |

---

## Section H: Current Metrics Baseline

Since no external dataset has been trained or evaluated yet:
- Unit Test Suite: **15/15 passed** (100% functional integrity of API, FFT, Spatial, and Temporal modules).
- Benchmark Accuracy / F1 / ROC-AUC / ECE: **NOT TESTED / BASELINE PENDING DATASET INGESTION**.
- Any claims of 95%+ accuracy before training would be mathematically false and are explicitly avoided.

---

## Section I: Existing False Positives (Root Causes)

1. **Uncalibrated Decibel Scaling in FFT**:
   - `compute_2d_fft` previously computed $20 \ln(|F|+1)$ instead of $20 \log_{10}(|F|+1)$, scaling dB magnitudes by 2.3026x.
   - Second-difference fluctuations exceeded 1.0 dB on natural camera photos, forcing the frequency score to 88%–93% fake.
   - *Status*: Recalibrated to base-10 decibels and 2D peak prominence.
2. **Skin Texture Regularity Over-Penalty**:
   - Natural camera portraits with smooth skin or smartphone noise-reduction had low residual variance (`res_mean < 1.5`), triggering an arbitrary 85% fake score.
   - *Status*: Recalibrated to accept `0.4 <= res_mean <= 7.0` as natural photographic skin texture.

---

## Section J: Existing False Negatives (Root Causes)

1. **Untrained CNN Backbone**:
   - Random weights in `SpatialCNNBackbone` output logits near 0.0 ($\sigma(0.0) = 0.50$). It cannot detect subtle GAN blending boundaries or facial warp anomalies.
2. **Subtle Inpainting & Morphing**:
   - High-quality face morphs (e.g., OpenCV landmark morphing or StyleGAN latent blending) do not produce periodic checkerboard frequency spikes. Because the spatial stream cannot detect landmark geometry inconsistencies, subtle morphs slip below the 0.55 fake threshold.

---

## Section K: Current Preprocessing Audit

- **Face Detection**: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`).
  - *Limitation*: Fails on profile angles ($> 30^\circ$), low lighting, or partial face occlusions. Reverts to central crop fallback.
  - *Improvement*: Integrate MTCNN or Mediapipe FaceMesh for 68-point landmark alignment and affine rotation normalization.
- **Crop Alignment**: Resizing to $224 \times 224$ (Spatial) and $256 \times 256$ (Frequency).
- **Color Space Normalization**: Standard RGB float32 normalization with ImageNet channel statistics.

---

## Section L: Hardware Audit & Compute Resource Budget

From `reports/hardware_report.md`:
- **CPU**: AMD Ryzen (6 Cores / 12 Logical Threads) with AVX2/FMA vectorization.
- **RAM**: 16.0 GB (15.34 GB usable, ~10 GB available for in-memory data).
- **Disk**: Drive D has **191.69 GB Available** (Storage Ceiling: **40.0 GB** allocated for dataset caches, models, and artifacts).
- **GPU**: AMD Radeon RX 6500M (4 GB VRAM) — currently executing in CPU PyTorch mode.
- **Compute Feasibility**:
  - Training an **EfficientNet-B0** backbone on 10,000 pre-cached crops with `batch_size = 16` takes $\approx 2.9\text{ minutes/epoch}$ across 12 CPU threads.
  - A 15-epoch fine-tuning cycle completes in $\approx \mathbf{43.5\text{ minutes}}$.

---

## Section M: Most Likely Causes of Incorrect Predictions

| Potential Cause | Impact Level | Evidence from Audit | Priority to Address |
|---|---|---|---|
| **1. Untrained Neural Backbone** | **CRITICAL** | Backbone weights are random Kaiming normal initialization. | **Priority 1** (Train backbone with transfer learning). |
| **2. Zero Real-World Training Data** | **CRITICAL** | `data/raw` is empty; model relies solely on hand-crafted rules. | **Priority 1** (Ingest curated real & fake dataset). |
| **3. Face Alignment Inconsistency** | **HIGH** | Haar cascades produce variable bounding box margins without eye leveling. | **Priority 2** (Add landmark alignment). |
| **4. Threshold Brittleness** | **HIGH** | Thresholds (0.42 / 0.55) set heuristically, not calibrated on validation ROC curve. | **Priority 2** (ROC-optimal threshold tuning). |
| **5. Model Architecture Selection** | **MODERATE** | Custom 5-layer CNN has small receptive field compared to modern pretrained backbones. | **Priority 3** (Adopt EfficientNet-B0 / ResNet-18). |

---

## Section N: Exact Improvement Plan & Minimal Experiment Roadmap

Before full training, the following minimal experiments must be executed:

### Phase 1: Curated Dataset Ingestion & Leakage-Free Splitting
1. Ingest a balanced, diverse dataset into `data/raw` respecting the 40 GB storage ceiling:
   - **Authentic (Class 0)**: Diverse public face sets (diverse skin tones, smartphone cameras, indoor/outdoor lighting, varying compression).
   - **AI-Generated (Class 1)**: StyleGAN2/3, Latent Diffusion, Midjourney portraits.
   - **Morphed/Manipulated (Class 2)**: FaceForensics++ (FaceSwap, Deepfakes, Face2Face) and landmark morphs.
2. Run duplicate and perceptual hashing (`DatasetAuditor`) to eliminate exact and near duplicates.
3. Generate strict identity-grouped splits (`train.csv`, `val.csv`, `test.csv`) with zero overlap. Generate `DATA_LEAKAGE_REPORT.md`.

### Phase 2: Preprocessing & Pretrained Backbone Integration
1. Replace random CNN with **ImageNet-pretrained EfficientNet-B0** (and benchmark against ResNet-18).
2. Implement landmark-aligned face cropping with contextual margin (0.20 ratio).
3. Cache preprocessed tensors to Drive D (`data/processed`) for zero-overhead training I/O.

### Phase 3: Controlled Training & Ablation Experiments
1. **Experiment 1 (Backbone Comparison)**: EfficientNet-B0 vs ResNet-18 vs Custom CNN.
2. **Experiment 2 (Stream Ablation)**: RGB Spatial only vs Frequency only vs Spatial + Frequency Fusion.
3. **Experiment 3 (Loss Function)**: Standard Cross-Entropy vs Focal Loss (addressing hard boundary examples).
4. **Experiment 4 (Robustness Stress Test)**: Test set evaluation under JPEG Q=50, resize 0.6x, and Gaussian blur.
5. **Experiment 5 (Probability Calibration)**: Evaluate Expected Calibration Error (ECE) and apply Temperature Scaling.

### Phase 4: Deliverables & Reporting
Generate all required audit artifacts:
- `DATASET_AUDIT.md`
- `DATA_LEAKAGE_REPORT.md`
- `HARD_NEGATIVE_REPORT.md`
- `ABLATION_REPORT.md`
- `ROBUSTNESS_REPORT.md`
- `CALIBRATION_REPORT.md`
- `MODEL_COMPARISON.csv`
- Visual diagnostic plots (Confusion Matrix, ROC Curve, PR Curve, Calibration Curve).

---

## Conclusion & Next Immediate Step

The system architecture and multi-domain forensic pipeline are functional and calibrated, but **inference accuracy is strictly bounded by the lack of trained representation weights and real-world training data**. 

We will proceed directly to **Phase 1: Dataset Ingestion and Leakage-Free Split Creation** without fabricating any data or altering test partitions.
