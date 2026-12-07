# DeepGuard AI Prototype Upgrade

## Phase 1 — Repository and Architecture Report

The project already has a FastAPI backend (`backend/main.py`), asynchronous upload and
analysis routes (`backend/api/`), SQLite-backed analysis history, a static HTML/CSS/JS
dashboard (`frontend/`), and an alternate Streamlit UI. Image and video orchestration is
implemented in `backend/services/`; spatial, temporal, frequency, and fusion code lives in
`ml/`, with shared PyTorch models in `src/models/`.

The repository contains compatible ResNet-18 and ResNet-18 + bidirectional-GRU checkpoints.
Strict state-dictionary loads were verified against the current image and video model
architectures. Image and video training entry points and split manifests already exist.
Image inference combines a learned spatial score with handcrafted spatial/frequency
features; video inference also includes optical-flow and frame-drift analysis. The UI
already presents the existing analysis and stability results.

The following are outstanding blockers or gaps:

- A provenance-preserving downloader and grouped split builder now exist, but no
  authorized source catalog has been populated and no demo media has been acquired.
- The existing image split has 192 samples, including generated/manipulated derivatives;
  it is not the requested 20-real/20-fake internet-acquired demo dataset.
- The current video train/validation manifests reference missing local files, and the
  test split is empty. The worktree records user deletions of local video and upload files;
  those files must not be restored or overwritten.
- Both demo trainers now require complete splits, save runs to separate directories,
  evaluate held-out test splits, and write history, metrics, and report artifacts. These
  paths have not been run because the authorized demo dataset is not configured.
- Spatial inference silently falls back to a newly initialized model on checkpoint-load
  failure. Temporal inference silently continues without its learned checkpoint.
- Stability testing currently transforms images only and omits the required brightness
  variant; video stability is applied to a representative still frame rather than the
  video sequence.
- Read-only dataset, checkpoint-presence, and training-report status routes are available
  at `/api/v1/status/{dataset,models,training}`; latest held-out reports are available at
  `/api/v1/evaluation/{image,video}`. The status summaries are shown in the frontend
  dashboard. Acquisition and training are CLI workflows, not remote API controls.
- PyYAML is declared as a dependency for configuration loading and video training.
- Latest isolated unit validation: 40 passed and 1 skipped. Network-dependent and
  integration tests were not included in that run.

Source constraints need to be enforced rather than guessed. Deepfake-Eval-2024 is gated
and its terms limit use to evaluation, so it must not be used by a training workflow.
Sources requiring acceptance or credentials must not be bypassed. The downloader must
use source-provided labels and metadata, honor a source's license/terms, and report a
shortfall instead of fabricating data.

## Implementation Plan

1. **Dataset acquisition:** add a bounded, resumable downloader that accepts verified
   source manifests, records provenance, validates media, avoids duplicates, and reports
   unmet class quotas. Do not silently use sources without an explicit compatible license.
2. **Dataset validation:** create the requested `data/demo/` layout and manifests, verify
   media integrity and labels, and make source/identity-grouped splits without leakage.
3. **Training and evaluation:** retain the existing model architectures/checkpoints;
   make training deterministic and CPU-capable, evaluate on held-out splits, and save
   history, metrics, confusion matrices, and plots without claiming unsupported accuracy.
4. **Inference and fusion:** load trained checkpoints explicitly, fail clearly on
   incompatibility, and expose component scores and actual fusion weights without
   misrepresenting heuristic scores as calibrated probabilities.
5. **Evidence:** retain measured spatial/frequency evidence, expose unavailable
   explanations honestly, and include video frame timestamps/scores and learned temporal
   attention only when the model actually supplies it.
6. **Stability:** add resize, compression, and brightness tests for images and videos;
   report score spread and label consistency as robustness information, not correctness.
7. **Backend and UI:** add validated local-only dataset/training/evaluation controls and
   status/results while preserving existing upload, analysis, history, and report flows.
8. **Verification and documentation:** add focused tests, run the existing suite without
   network-dependent scratch scripts, update startup/training instructions, and document
   source/licensing limitations and actual measured results.

No existing checkpoint or user media is to be deleted, overwritten, or reconstructed as
part of this plan.

## Current Implementation Status

The acquisition workflow requires a populated source catalog that explicitly records
source labels, group IDs, provenance URLs, and verified permission for both training and
evaluation. `configs/demo_sources.example.csv` is only a template. Until a suitable
source is selected and verified, the dataset status endpoint correctly reports that
training data is unavailable; no dataset download or retraining has been performed.

Training outputs are isolated under timestamped run directories. The video trainer now
uses the run-specific configuration and checkpoints, restores the best validation
checkpoint, and reports held-out test metrics. Status responses distinguish checkpoint
file presence from model compatibility, and the interface labels fusion scores as
uncalibrated. None of these status checks implies forensic correctness or generalization.

The experimental image workflow now requires explicit license/provenance attestations,
identity and original-image grouping, and a caller-selected fake generator reserved for
testing. `scripts/prepare_image_generator_splits.py` creates the grouped train, validation,
and test manifests plus a generator-distribution report. The image trainer consumes those
manifests, initializes from the preserved ResNet18 checkpoint, writes to a separate
experimental checkpoint path, calibrates score bands from validation data only, and
reports baseline comparisons and per-generator metrics. The splitter and training
workflow have focused synthetic-fixture tests, but no source catalog or verified media
has been configured; no model training, checkpoint creation, or performance comparison
has occurred. Curator-entered license fields remain attestations and require independent
verification before media is used.
