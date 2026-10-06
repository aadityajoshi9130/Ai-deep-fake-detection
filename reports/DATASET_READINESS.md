# DeepGuard AI — Dataset Readiness & Training Protocol

**Date:** 2026-10-02  
**Role:** MLOps & Data Pipeline Engineer  
**Status:** DATA PIPELINE & LEAKAGE CONTROLS VERIFIED  

---

## 1. Overview & Constraints

In compliance with local development constraints (no large external downloads, no Google Colab dependencies), this module establishes the dataset loaders, splitting rules, and augmentation pipelines ready for deployment as soon as benchmark datasets (e.g., FaceForensics++, Celeb-DF, DFDC) are mounted.

---

## 2. Leakage-Free Dataset Splitting (70 / 15 / 15)

Data leakage is the leading cause of artificially inflated benchmark scores in published deepfake literature. DeepGuard AI enforces three levels of strict partitioning via `src/training/dataset.py`:

```
                       Full Dataset Pool
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
       Identities Pool                   Generators Pool
 (Group by Subject Identity)        (ProGAN, StyleGAN, Diff)
               │                               │
    ┌──────────┼──────────┐                    │
    ▼          ▼          ▼                    ▼
Train (70%)  Val (15%)  Test (15%)       Unseen Test Split
 (ID Set A)  (ID Set B)  (ID Set C)   (Zero-Shot Evaluation)
```

1. **Identity Isolation:**
   - Samples from subject $S_k$ are assigned exclusively to either Train, Validation, or Test.
   - Prevents the network from memorizing facial identity features instead of manipulation artifacts.
2. **Video Sequence Isolation:**
   - All extracted frames from video $V_i$ belong to exactly one split.
   - Prevents consecutive video frame correlation leakage.
3. **Generator Isolation (Zero-Shot Generalization):**
   - At least 2 generative architectures (e.g., Latent Diffusion or Midjourney) are withheld entirely from the training split.
   - Evaluates true cross-model transferability and out-of-distribution robustness.

---

## 3. Augmentation Protocol (Defense Against Overfitting)

To ensure robustness against post-processing and social media compression:

| Augmentation Type | Parameters | Justification |
|---|---|---|
| **JPEG Compression** | Quality factor: $[35, 90]$ | Simulates messaging app re-compression artifacts. |
| **Gaussian Blur** | Kernel size $3 \times 3$ to $5 \times 5$, $\sigma \in [0.5, 1.5]$ | Simulates optical softness and sensor noise. |
| **Random Scaling** | Downscale $[0.6, 1.0]$ with bilinear/bicubic | Prevents fixed-resolution artifact reliance. |
| **Color Jitter** | Brightness $\pm 0.1$, Contrast $\pm 0.1$, Saturation $\pm 0.1$ | Invariance to lighting variations. |
| **Horizontal Flip** | Probability: $0.5$ | Symmetrical invariant feature learning. |

---

## 4. Manifest & Data Schema

The dataset pipeline consumes standard manifest structures:

```json
[
  {
    "file_path": "data/processed/id0042_fake_001.png",
    "primary_label": "fake",
    "sub_label": "synthetic",
    "identity_id": "subject_0042",
    "source_video_id": null,
    "generator": "StyleGAN3",
    "split": "train"
  }
]
```

---

## 5. Experiment Configurations

Ready-to-run YAML experiment configurations are prepared in `experiments/`:
- `experiments/exp1_backbones.yaml`: Evaluates Custom CNN vs EfficientNet-B0 vs ResNet-18.
- `experiments/exp2_streams.yaml`: Ablation study of Spatial-only, Frequency-only, and Tri-View.
- `experiments/exp3_losses.yaml`: Binary Cross-Entropy vs Focal Loss ($\gamma = 2.0, \alpha = 0.25$).
- `experiments/exp4_robustness.yaml`: Perturbation stress testing under compression and blurring.
- `experiments/exp5_calibration.yaml`: Post-hoc Temperature Scaling and ECE validation.
