# Deepfake dataset pair split files

## Files
- `train_pairs.csv` — normalized training pair list
- `val_pairs.csv` — normalized validation pair list
- `test_pairs.csv` — normalized test pair list
- `split_overlap_audit.csv` — cross-split identical-pair audit

## Format
Each normalized CSV has two columns:
- `video_id_1`
- `video_id_2`

Video IDs are stored as strings so leading zeros are preserved.

## Validation results
- train: 361 pairs; 720 unique video IDs; 0 duplicate rows within split; 0 self-pairs.
- val: 71 pairs; 142 unique video IDs; 0 duplicate rows within split; 0 self-pairs.
- test: 71 pairs; 142 unique video IDs; 0 duplicate rows within split; 0 self-pairs.

## Important overlap finding
The pair `001,002` occurs in train, validation, and test. This is an identical-pair overlap across all three files. It has been preserved in the normalized outputs and flagged in `split_overlap_audit.csv`; it was not silently removed because the intended split assignment cannot be inferred from these CSVs alone.

Before training or reporting evaluation metrics, verify this pair against the original source split JSON files and confirm whether the overlap is intentional. If it is not intentional, correct the source split assignment first.

## What these files do NOT contain
These are pair-ID split lists only. They do not contain:
- real/fake labels
- manipulation-method labels
- video file paths
- evidence that the corresponding video files exist or can be decoded

Therefore, these CSVs alone are not a complete labeled video manifest and cannot be used to calculate model accuracy. To build a usable manifest, map each ID/pair to the actual dataset files and obtain labels from the dataset's documented pair convention and split definition. Do not infer labels or paths from IDs alone.

## Example Python loading
```python
import pandas as pd

train_pairs = pd.read_csv("train_pairs.csv", dtype=str)
val_pairs = pd.read_csv("val_pairs.csv", dtype=str)
test_pairs = pd.read_csv("test_pairs.csv", dtype=str)
```
