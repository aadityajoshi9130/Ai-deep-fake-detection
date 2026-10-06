# DeepGuard AI — Video Model Audit & Training Pipeline Specification

## 1. Executive Summary & Critical Status Report

> [!IMPORTANT]
> **Status: Training dataset is not available yet.**
> Per Sections 5 & 34 of the project requirements, fake training, synthetic labels, and simulated metrics are strictly forbidden. No labeled real/fake video collections (such as FaceForensics++, Celeb-DF v2, or DFDC subsets) currently exist in the local workspace. 
> 
> All engineering foundations for the reproducible video training pipeline have been implemented, verified, and unit-tested. As soon as the raw video dataset is populated in `data/video/raw/`, training can be launched immediately with full reproducibility.

---

## 2. Model Audit: Existing Components

### 2.1 Spatial / Visual Model
- **Architecture**: `ResNet18Detector` ([src/models/resnet18_detector.py](file:///d:/Projects/Ai%20deep%20fake%20detection/src/models/resnet18_detector.py)).
- **Weight Status**: **Trained and Calibrated Checkpoint Loaded**.
  - Weights path: `checkpoints/resnet18_calibrated.pth`.
  - Calibration: Temperature scaling ($T = 1.4098$) applied to output logits.
  - Evaluation Mode: Properly wrapped with `torch.no_grad()` and `.eval()` during inference.
  - Feature Dimensions: Conv layers downsample $224 \times 224$ images to a 512-dimensional penultimate embedding before the final linear classifier.
- **Suitability as Spatial Backbone**: **High**. This calibrated backbone serves as the frozen/fine-tuneable spatial feature extractor for video frame sequences.

### 2.2 Temporal / Movement Model
- **Legacy Architecture**: `TemporalGRUSeq` ([src/models/temporal_model.py](file:///d:/Projects/Ai%20deep%20fake%20detection/src/models/temporal_model.py)).
- **Weight Status**: **Untrained Prototype Stub**.
  - In the original prototype, `TemporalGRUSeq` was defined with a hard-coded 32-dimensional input feature size and had no saved checkpoints (`models/temporal/` was non-existent or empty).
  - It was **never instantiated or called** in the active inference pipeline ([src/inference/video_pipeline.py](file:///d:/Projects/Ai%20deep%20fake%20detection/src/inference/video_pipeline.py)); the video analyzer instead relied on a heuristic optical flow jerk calculation over decimated frames.
- **New Architecture Implemented**: `VideoDeepfakeDetector` ([src/models/video_detector.py](file:///d:/Projects/Ai%20deep%20fake%20detection/src/models/video_detector.py)).
  - Combines the pretrained ResNet-18 spatial encoder ($512$ feature dim) with a **2-layer Bidirectional GRU** (hidden dim $128$, output dim $256$), followed by **Temporal Attention Pooling** and a linear classification head.
  - Generates sequence predictions $[B, 1]$, probability scores, and frame-level temporal attention weights $[B, T]$.

---

## 3. Implemented Training Infrastructure

| Component | File Path | Status | Key Characteristics |
| :--- | :--- | :--- | :--- |
| **Training Config** | [configs/video_training.yaml](file:///d:/Projects/Ai%20deep%20fake%20detection/configs/video_training.yaml) | Complete | CPU-compatible, batch size 4, seq len 12, AdamW, early stopping |
| **Model Architecture** | [src/models/video_detector.py](file:///d:/Projects/Ai%20deep%20fake%20detection/src/models/video_detector.py) | Complete & Tested | ResNet18 + Bi-GRU + Temporal Attention, shape $[B, T, C, H, W]$ |
| **Sequence Dataset** | [src/data/video_dataset.py](file:///d:/Projects/Ai%20deep%20fake%20detection/src/data/video_dataset.py) | Complete | Configurable frame burst sampling, face sequence alignment, motion-preserving augmentations |
| **Split Generator** | [scripts/prepare_video_splits.py](file:///d:/Projects/Ai%20deep%20fake%20detection/scripts/prepare_video_splits.py) | Complete & Tested | Video & identity-level grouping, zero frame leakage, automatic exclusion of WhatsApp test videos |
| **Training Pipeline** | [training/train_video_model.py](file:///d:/Projects/Ai%20deep%20fake%20detection/training/train_video_model.py) | Complete | Loss, Accuracy, F1, ROC-AUC, checkpointing (`best_model.pt`, `last_model.pt`) |
| **Automated Tests** | [tests/test_video_training.py](file:///d:/Projects/Ai%20deep%20fake%20detection/tests/test_video_training.py) | 3/3 Passing | Architecture shapes, attention mechanics, split leakage prevention |

---

## 4. Required Dataset Directory Structure

To start training, the video dataset must be organized in the following directory structure:

```text
data/
  video/
    raw/
      real/
        real_video_001.mp4
        real_video_002.mp4
        ...
      fake/
        fake_video_001.mp4
        fake_video_002.mp4
        ...
    processed/
    metadata/
    splits/
      train.csv
      val.csv
      test.csv
```

### Supported Dataset Sources:
1. **FaceForensics++ (FF++)**: c23 (light compression) or c40 (heavy compression) Deepfakes, Face2Face, FaceSwap, NeuralTextures, and pristine Youtube sequences.
2. **Celeb-DF (v2)**: High-quality deepfakes and corresponding real celebrity interviews.
3. **Deepfake Detection Challenge (DFDC) Preview/Full**: Diverse real and altered sequences.

---

## 5. Splitting & Zero-Leakage Protocol

1. **Split Strategy**:
   - `scripts/prepare_video_splits.py` extracts identity groups from filenames (e.g., `id01_...` or video base IDs) and assigns the entire identity cluster to exactly one set:
     - **Train**: 70% of identities
     - **Validation**: 15% of identities
     - **Test**: 15% of identities (unseen during all training and tuning)
2. **User Real Videos Exclusion**:
   - The user's supplied authentic videos (`WhatsApp Video 2026-10-03 at 3.17.57 PM.mp4` and `WhatsApp Video 2026-10-03 at 3.17.57 PM (1).mp4`) are explicitly filtered out by regex and cannot enter the training, validation, or test CSVs.
   - They are reserved strictly for external held-out regression verification.

---

## 6. How to Run Training Once Dataset is Populated

### Step 1: Generate Split Manifests
```powershell
python scripts/prepare_video_splits.py
```
This scans `data/video/raw/real/` and `data/video/raw/fake/`, checks identities, prevents leakage, and writes `data/video/splits/train.csv`, `val.csv`, and `test.csv`.

### Step 2: Execute Video Model Training
```powershell
python training/train_video_model.py
```
This runs the PyTorch training loop on CPU/GPU, tracks video-level metrics, and saves the final artifacts:
- `models/video/best_model.pt`
- `models/video/last_model.pt`
- `models/video/config.json`
- `models/video/training_history.json`
- `reports/video_training_report.md`
