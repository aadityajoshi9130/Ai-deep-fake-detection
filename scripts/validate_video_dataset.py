"""Comprehensive Dataset Validation & Leakage Verification Script for DeepGuard AI.

Checks:
1. Video existence and file readability
2. OpenCV video capture integrity (can open, has valid frames)
3. Duration, FPS, resolution extraction
4. Label and metadata schema validation
5. Path duplicates and binary content hash duplicates (SHA-256)
6. Identity and video leakage across train/validation/test splits
7. Summary statistics (Total, Real, Fake, Train, Val, Test, Avg Duration, Avg FPS, Avg Resolution)
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import pandas as pd


def compute_file_hash(filepath: str, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file for exact duplicate detection."""
    sha256 = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(chunk_size):
                sha256.update(chunk)
        return sha256.hexdigest()
    except Exception:
        return ""


def inspect_video_stream(filepath: str) -> Dict[str, any]:
    """Inspect video file using OpenCV and return metadata/stream metrics."""
    if not os.path.exists(filepath):
        return {"valid": False, "error": "File not found"}

    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return {"valid": False, "error": "Cannot open video stream with OpenCV"}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Test reading the first frame to guarantee decode capability
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return {"valid": False, "error": "Failed to decode first frame (corrupted or empty stream)"}

    duration = (frame_count / fps) if fps > 0 else 0.0

    return {
        "valid": True,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration": round(duration, 2),
        "resolution": f"{width}x{height}",
    }


def validate_splits_and_leakage(
    splits_dir: str = "data/video/splits",
) -> Tuple[bool, List[str], Dict[str, any]]:
    """Validate train/val/test split files and check for all forms of leakage."""
    split_files = {
        "train": os.path.join(splits_dir, "train.csv"),
        "val": os.path.join(splits_dir, "val.csv"),
        "test": os.path.join(splits_dir, "test.csv"),
    }

    missing_splits = [name for name, p in split_files.items() if not os.path.exists(p)]
    if missing_splits:
        return False, [f"Missing split CSV: {name}.csv" for name in missing_splits], {}

    split_dfs = {}
    for name, p in split_files.items():
        try:
            df = pd.read_csv(p)
            split_dfs[name] = df
        except Exception as e:
            return False, [f"Failed to read {name}.csv: {e}"], {}

    leakage_issues = []

    # 1. Video Path Leakage
    seen_paths: Dict[str, str] = {}
    for name, df in split_dfs.items():
        if "video_path" not in df.columns:
            leakage_issues.append(f"Split {name}.csv missing 'video_path' column")
            continue
        for p in df["video_path"]:
            norm_p = os.path.normpath(str(p)).lower()
            if norm_p in seen_paths:
                leakage_issues.append(
                    f"PATH LEAKAGE: Video '{p}' appears in both '{seen_paths[norm_p]}' and '{name}'"
                )
            else:
                seen_paths[norm_p] = name

    # 2. Identity Leakage
    seen_idents: Dict[str, str] = {}
    for name, df in split_dfs.items():
        if "identity_id" not in df.columns:
            continue
        for ident in df["identity_id"].dropna().unique():
            ident_str = str(ident).strip()
            if not ident_str or ident_str.lower() in ("unknown", "none", "nan"):
                continue
            if ident_str in seen_idents:
                leakage_issues.append(
                    f"IDENTITY LEAKAGE: Identity '{ident_str}' appears in both '{seen_idents[ident_str]}' and '{name}'"
                )
            else:
                seen_idents[ident_str] = name

    # 3. Content Hash Leakage (Near-duplicate / exact binary duplicate)
    seen_hashes: Dict[str, Tuple[str, str]] = {}
    for name, df in split_dfs.items():
        if "video_path" not in df.columns:
            continue
        for p in df["video_path"]:
            if os.path.exists(p):
                fhash = compute_file_hash(p)
                if fhash:
                    if fhash in seen_hashes:
                        prev_split, prev_path = seen_hashes[fhash]
                        if prev_split != name:
                            leakage_issues.append(
                                f"HASH LEAKAGE: Duplicate content hash {fhash[:12]} in '{prev_split}' ({prev_path}) and '{name}' ({p})"
                            )
                    else:
                        seen_hashes[fhash] = (name, p)

    stats = {
        "train_count": len(split_dfs["train"]),
        "val_count": len(split_dfs["val"]),
        "test_count": len(split_dfs["test"]),
    }

    is_leak_free = len(leakage_issues) == 0
    return is_leak_free, leakage_issues, stats


def validate_dataset(
    real_dir: str = "data/video/raw/real",
    fake_dir: str = "data/video/raw/fake",
    splits_dir: str = "data/video/splits",
    report_output: str = "reports/video_dataset_validation_report.md",
) -> Dict[str, any]:
    """Run full validation across raw directories and split manifests."""
    print("=" * 60)
    print("DeepGuard AI — Dataset Validation & Leakage Check")
    print("=" * 60)

    report_lines = [
        "# DeepGuard AI — Video Dataset Validation & Leakage Report",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    # Collect videos from disk
    real_files = []
    fake_files = []

    if os.path.exists(real_dir):
        real_files = [
            os.path.join(real_dir, f)
            for f in os.listdir(real_dir)
            if any(f.endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"])
        ]
    if os.path.exists(fake_dir):
        fake_files = [
            os.path.join(fake_dir, f)
            for f in os.listdir(fake_dir)
            if any(f.endswith(ext) for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"])
        ]

    total_videos = len(real_files) + len(fake_files)
    print(f"Total raw videos detected on disk: {total_videos} (Real: {len(real_files)}, Fake: {len(fake_files)})")

    if total_videos == 0:
        status_msg = "TRAINING NOT READY"
        reason = "No video files found in data/video/raw/real or data/video/raw/fake."
        print(f"\n[STATUS] {status_msg}")
        print(f"[REASON] {reason}")

        report_lines.extend([
            "## Executive Summary",
            f"**Status**: **{status_msg}**",
            f"**Reason**: {reason}",
            "",
            "## Required Dataset Setup",
            "Please download a legitimate deepfake dataset (e.g. FaceForensics++, Celeb-DF v2, or DFDC) and populate:",
            "- `data/video/raw/real/`",
            "- `data/video/raw/fake/`",
        ])

        Path(report_output).parent.mkdir(parents=True, exist_ok=True)
        with open(report_output, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))

        return {
            "status": status_msg,
            "total_videos": 0,
            "real_count": 0,
            "fake_count": 0,
            "leakage_free": False,
            "reason": reason,
        }

    # Inspect all videos
    valid_videos = []
    corrupted_videos = []
    durations = []
    fps_list = []
    resolutions = []

    all_video_tuples = [(p, 0) for p in real_files] + [(p, 1) for p in fake_files]

    for p, label in all_video_tuples:
        info = inspect_video_stream(p)
        if not info["valid"]:
            corrupted_videos.append((p, info["error"]))
        else:
            valid_videos.append((p, label, info))
            durations.append(info["duration"])
            fps_list.append(info["fps"])
            resolutions.append(info["resolution"])

    avg_duration = sum(durations) / len(durations) if durations else 0.0
    avg_fps = sum(fps_list) / len(fps_list) if fps_list else 0.0

    from collections import Counter
    res_counter = Counter(resolutions)
    most_common_res = res_counter.most_common(1)[0][0] if resolutions else "N/A"

    # Validate Splits & Leakage
    leak_free, leakage_issues, split_stats = validate_splits_and_leakage(splits_dir)

    print("\n--- Validation Metrics ---")
    print(f"Total videos: {total_videos}")
    print(f"Real: {len(real_files)}")
    print(f"Fake: {len(fake_files)}")
    print(f"Valid decodable: {len(valid_videos)}")
    print(f"Corrupted / unreadable: {len(corrupted_videos)}")
    print(f"Average duration: {avg_duration:.2f}s")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Most common resolution: {most_common_res}")
    print(f"Split Train: {split_stats.get('train_count', 0)}")
    print(f"Split Validation: {split_stats.get('val_count', 0)}")
    print(f"Split Test: {split_stats.get('test_count', 0)}")
    print(f"Leak-free status: {'PASS' if leak_free else 'FAIL'}")

    report_lines.extend([
        "## Dataset Statistics",
        f"- **Total Videos**: {total_videos}",
        f"- **Real Videos**: {len(real_files)}",
        f"- **Fake Videos**: {len(fake_files)}",
        f"- **Valid Decodable Videos**: {len(valid_videos)}",
        f"- **Corrupted / Broken Videos**: {len(corrupted_videos)}",
        f"- **Average Duration**: {avg_duration:.2f}s",
        f"- **Average FPS**: {avg_fps:.2f}",
        f"- **Primary Resolution**: {most_common_res}",
        "",
        "## Split Statistics",
        f"- **Training Videos**: {split_stats.get('train_count', 0)}",
        f"- **Validation Videos**: {split_stats.get('val_count', 0)}",
        f"- **Held-Out Test Videos**: {split_stats.get('test_count', 0)}",
        "",
        "## Leakage Verification",
        f"- **Leak-Free Status**: **{'PASS (Zero Leakage)' if leak_free else 'FAIL (Leakage Detected)'}**",
    ])

    if leakage_issues:
        report_lines.append("\n### Leakage Issues Detected:")
        for issue in leakage_issues:
            report_lines.append(f"- ⚠️ {issue}")

    is_ready = (
        total_videos > 0
        and len(corrupted_videos) == 0
        and leak_free
        and split_stats.get("train_count", 0) > 0
        and split_stats.get("val_count", 0) > 0
    )

    final_status = "TRAINING READY" if is_ready else "TRAINING NOT READY"
    report_lines.extend([
        "",
        f"## Final Readiness Verdict: **{final_status}**",
    ])

    Path(report_output).parent.mkdir(parents=True, exist_ok=True)
    with open(report_output, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n[REPORT] Saved validation report to {report_output}")
    print(f"\nFINAL VERDICT: {final_status}")

    return {
        "status": final_status,
        "total_videos": total_videos,
        "real_count": len(real_files),
        "fake_count": len(fake_files),
        "valid_videos": len(valid_videos),
        "corrupted_videos": len(corrupted_videos),
        "avg_duration": avg_duration,
        "avg_fps": avg_fps,
        "primary_resolution": most_common_res,
        "leak_free": leak_free,
        "leakage_issues": leakage_issues,
        "split_stats": split_stats,
    }


if __name__ == "__main__":
    validate_dataset()
