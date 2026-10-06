"""Script to generate leakage-free video dataset splits.

Guarantees:
- Split at VIDEO / IDENTITY / SOURCE level (all frames of a video stay in same split)
- Strict train / val / test partitioning
- Excludes test regression videos (e.g. user-supplied WhatsApp real videos)
- Outputs train.csv, val.csv, test.csv with columns: [video_path, label, source, manipulation_type, identity_id]
"""

import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_FILENAMES = {
    "WhatsApp Video 2026-10-03 at 3.17.57 PM.mp4",
    "WhatsApp Video 2026-10-03 at 3.17.57 PM (1).mp4",
    "VID-20250526-WA0002.mp4",
}


def prepare_video_splits(
    real_dir: str = "data/video/raw/real",
    fake_dir: str = "data/video/raw/fake",
    output_dir: str = "data/video/splits",
    train_ratio: float = 0.50,
    val_ratio: float = 0.50,
    test_ratio: float = 0.0,
    dataset_name: str = "",
    include_user_videos: bool = False,
    seed: int = 42,
) -> Dict[str, int]:
    """Scan raw video directories and produce leakage-free splits."""
    random.seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    real_records = []
    fake_records = []

    # 1. Collect Real Videos
    if os.path.exists(real_dir):
        for f in os.listdir(real_dir):
            if any(f.endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]):
                if not include_user_videos and any(ex in f for ex in EXCLUDED_FILENAMES):
                    print(f"[SKIP] Excluding user test video from dataset: {f}")
                    continue
                v_path = os.path.join(real_dir, f)
                ident = f.split("_")[0] if "_" in f else f
                real_records.append({
                    "video_path": v_path,
                    "label": 0,
                    "source": "authentic_recording",
                    "identity_id": ident,
                    "manipulation_type": "none",
                    "dataset_name": dataset_name or "local_video_dataset",
                    "split": "",
                })

    # 2. Collect Fake Videos
    if os.path.exists(fake_dir):
        for f in os.listdir(fake_dir):
            if any(f.endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]):
                v_path = os.path.join(fake_dir, f)
                ident = f.split("_")[0] if "_" in f else f
                fake_records.append({
                    "video_path": v_path,
                    "label": 1,
                    "source": "manipulated_video",
                    "identity_id": ident,
                    "manipulation_type": "deepfake",
                    "dataset_name": dataset_name or "local_video_dataset",
                    "split": "",
                })

    records = real_records + fake_records
    if not records:
        print("[WARN] No videos found in data/video/raw/real or data/video/raw/fake.")
        return {"total_videos": 0, "train_count": 0, "val_count": 0, "test_count": 0}

    def split_by_identity(items, tr_r, vl_r):
        if not items:
            return [], [], []
        # Group by identity
        groups = {}
        for r in items:
            ident = r["identity_id"]
            if ident not in groups:
                groups[ident] = []
            groups[ident].append(r)

        group_keys = list(groups.keys())
        random.shuffle(group_keys)

        target_tr = max(1, int(round(len(items) * tr_r)))
        tr_items = []
        vl_items = []

        for k in group_keys:
            if len(tr_items) + len(groups[k]) <= target_tr or len(tr_items) == 0:
                tr_items.extend(groups[k])
            else:
                vl_items.extend(groups[k])

        # If all ended up in one set due to group size, ensure at least one group in val
        if not vl_items and len(group_keys) > 1:
            moved_key = group_keys[-1]
            tr_items = [r for r in tr_items if r["identity_id"] != moved_key]
            vl_items = groups[moved_key]

        return tr_items, vl_items, []

    real_tr, real_vl, real_ts = split_by_identity(real_records, train_ratio, val_ratio)
    fake_tr, fake_vl, fake_ts = split_by_identity(fake_records, train_ratio, val_ratio)

    train_records = real_tr + fake_tr
    val_records = real_vl + fake_vl
    test_records = real_ts + fake_ts

    for r in train_records:
        r["split"] = "train"
    for r in val_records:
        r["split"] = "val"
    for r in test_records:
        r["split"] = "test"

    # Save CSV files with full metadata format
    fieldnames = ["video_path", "label", "source", "identity_id", "manipulation_type", "dataset_name", "split"]

    for name, data in [("train.csv", train_records), ("val.csv", val_records), ("test.csv", test_records)]:
        csv_file = out_path / name
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

    # Save full dataset manifest
    meta_dir = Path("data/video/metadata")
    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "dataset_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "total_videos": len(records),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "test_count": len(test_records),
        "real_count": len(real_records),
        "fake_count": len(fake_records),
    }

    with open(meta_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Generated splits in {output_dir}: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)}")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate video splits")
    parser.add_argument("--include-all", action="store_true", help="Include all videos without excluding test videos")
    args = parser.parse_args()
    prepare_video_splits(include_user_videos=args.include_all)
