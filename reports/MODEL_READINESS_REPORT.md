# DeepGuard AI — Model Readiness & Architecture Report

**Date:** 2026-10-02  
**Role:** Lead ML Engineer, Computer Vision Researcher, MLOps Engineer  
**Status:** ARCHITECTURE & PIPELINE READY FOR TRAINING  

---

## 1. Architectural Overview

DeepGuard AI implements a **Tri-View Evidence Fusion** paradigm designed to detect and localize deepfake manipulations across images and video media:

```
                          ┌────────────────────────┐
                          │   Input Media (RGB)    │
                          └───────────┬────────────┘
                                      │
                         [Face Detection & Align]
                                      │
             ┌────────────────────────┼────────────────────────┐
             ▼                        ▼                        ▼
    ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
    │  Spatial Stream │      │ Frequency Stream│      │ Temporal Stream │
    │  (Textures/Seams│      │   (2D FFT /     │      │ (Farneback Flow │
    │  Neural Feature)│      │ Azimuthal Decay)│      │ & Motion Jitter)│
    └────────┬────────┘      └────────┬────────┘      └────────┬────────┘
             │                        │                        │
             └────────────────────────┼────────────────────────┘
                                      │
                         [Tri-View Evidence Fusion]
                                      │
                         ┌────────────┴────────────┐
                         ▼                         ▼
                  [Stage 1 Classifier]      [Explainability Engine]
                 Authentic vs Non-Auth     Grad-CAM + Radial Spectrum
                         │                         │
                         ▼                         ▼
                  [Stage 2 Sub-Class]      [Stability Engine]
                 Synthetic vs Morphed     Multi-Perturbation Check
```

---

## 2. Spatial Backbones & Model Factory

The neural backbone architecture has been decoupled into modular detectors inside `src/models/`:

| Backbone | Parameter Count | Receptive Field / Resolution | Status | Checkpoint Readiness |
|---|---|---|---|---|
| **Custom Spatial CNN** | 709,377 | $224 \times 224 \times 3$ | Ready | `ModelFactory.save_checkpoint()` / `load_checkpoint()` |
| **EfficientNet-B0** | 4,181,993 | $224 \times 224 \times 3$ | Ready | Torchvision compatible, pre-trained weights loadable |
| **ResNet-18** | 11,254,402 | $224 \times 224 \times 3$ | Ready | Torchvision compatible, pre-trained weights loadable |

All backbones produce a 512-dimensional normalized feature embedding and a scalar anomaly logit with Grad-CAM class activation mapping capability.

---

## 3. 3-Class Classification Strategy

### The Decision: Hierarchical Joint Multi-Task Architecture
Direct 3-class softmax training on heterogeneous datasets (e.g. Real vs GAN vs Morph) frequently causes class competition where subtle morphs are misclassified as authentic due to dominant GAN artifacts, degrading binary detection ROC-AUC.

DeepGuard AI adopts a **Hierarchical Decision Flow**:
1. **Primary Decision (Stage 1):**
   - Classes: `AUTHENTIC` vs `NON-AUTHENTIC` (with an explicit `INCONCLUSIVE` uncertainty threshold).
   - Priority: Maximizes binary ROC-AUC, minimizes false positives on clean authentic media.
2. **Fine-Grained Attribution (Stage 2):**
   - Activated only when primary decision is `NON-AUTHENTIC`.
   - Sub-classes:
     - `AI-GENERATED / SYNTHETIC`: Triggered by global periodic spectral peaks, high frequency decay anomalies, and GAN generative fingerprinting.
     - `MORPHED / MANIPULATED`: Triggered by localized boundary seam gradients, localized spatial texture disruption, and inter-frame temporal motion jitter.

---

## 4. Calibration & Confidence Separation

A critical failure mode of forensic AI systems is conflating raw model logits ($0.0 - 1.0$) with true posterior probabilities. DeepGuard AI enforces strict architectural separation:

- **Raw Model Score (`raw_score`):** Represents the mathematical anomaly score produced by heuristic filters and uncalibrated neural sigmoid logits.
- **Calibrated Confidence (`calibrated_confidence`):** Represents the empirical reliability calibrated via Temperature Scaling ($z / T$) and Platt scaling.
- **Current Status:** `UNAVAILABLE — MODEL UNCALIBRATED (RAW MODEL SCORE DISPLAYED)` until post-hoc calibration is fitted on the validation set.
- **Expected Calibration Error (ECE):** Ready via `src/evaluation/calibration.py` with 10-bin reliability diagram calculation.

---

## 5. Formal Benchmark Summary

| Metric | Measured Value | Standard / Benchmark Target |
|---|---|---|
| Binary Accuracy | `NOT RUN` | $\ge 90.0\%$ |
| ROC-AUC | `NOT RUN` | $\ge 0.950$ |
| F1-Score | `NOT RUN` | $\ge 0.880$ |
| ECE (Expected Calibration Error) | `NOT RUN` | $\le 0.050$ |
| Perturbation Score Variance | $< 0.04$ (Observed on fixtures) | $\le 0.050$ |
| Test Suite Coverage | **30/30 PASSED (100%)** | All core unit & integration tests passing |
