"""Validation and group-isolated splits for the downloaded demo dataset."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from src.data.dataset_downloader import (
    SAMPLES_PER_CLASS,
    _MANIFEST_COLUMNS,
    _sha256,
    _validate_media,
)


_STRATA = ("image_real", "image_fake", "video_real", "video_fake")
_SPLIT_NAMES = ("train", "val", "test")
_SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _read_manifest(root: Path, media_type: str) -> List[Dict[str, str]]:
    manifest_name = "image_manifest.csv" if media_type == "image" else "video_manifest.csv"
    manifest_path = root / "metadata" / manifest_name
    if not manifest_path.is_file():
        return []
    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["media_type"] = media_type
    return rows


def _assignment_cost(
    counts: Dict[Tuple[str, str], int],
    targets: Dict[Tuple[str, str], float],
    strata: Tuple[str, ...],
) -> float:
    return sum(
        ((counts[(stratum, split)] - targets[(stratum, split)]) / max(1.0, targets[(stratum, split)])) ** 2
        for stratum in strata
        for split in _SPLIT_NAMES
    )


def _assign_groups(
    records: List[Dict[str, str]],
    samples_per_class: int,
    seed: int,
) -> Dict[str, str]:
    group_counts: Dict[str, Counter] = defaultdict(Counter)
    class_groups: Dict[str, set] = defaultdict(set)
    for row in records:
        stratum = f"{row['media_type']}_{row['label']}"
        group_counts[row["group_id"]][stratum] += 1
        class_groups[stratum].add(row["group_id"])

    for stratum in _STRATA:
        if len(class_groups[stratum]) < len(_SPLIT_NAMES):
            raise ValueError(f"{stratum} needs at least three independent groups for leakage-free evaluation")

    targets = {
        (stratum, split): samples_per_class * _SPLIT_RATIOS[split]
        for stratum in _STRATA
        for split in _SPLIT_NAMES
    }

    rng = random.Random(seed)
    group_ids = list(group_counts)
    best_assignment = None
    best_cost = float("inf")

    for _ in range(256):
        rng.shuffle(group_ids)
        ordered = sorted(
            group_ids,
            key=lambda group_id: sum(group_counts[group_id].values()),
            reverse=True,
        )
        counts = Counter()
        assignment: Dict[str, str] = {}
        for group_id in ordered:
            choices = []
            for split in _SPLIT_NAMES:
                updated = counts.copy()
                for stratum, count in group_counts[group_id].items():
                    updated[(stratum, split)] += count
                choices.append((_assignment_cost(updated, targets, _STRATA), rng.random(), split, updated))
            _, _, chosen_split, counts = min(choices, key=lambda item: (item[0], item[1]))
            assignment[group_id] = chosen_split

        valid = all(counts[(stratum, split)] > 0 for stratum in _STRATA for split in _SPLIT_NAMES)
        cost = _assignment_cost(counts, targets, _STRATA)
        if valid and cost < best_cost:
            best_assignment = assignment.copy()
            best_cost = cost

    if best_assignment is None:
        raise ValueError("Could not produce non-empty train/validation/test splits for all four classes")
    return best_assignment


def prepare_demo_splits(
    data_root: Path,
    samples_per_class: int = SAMPLES_PER_CLASS,
    seed: int = 42,
) -> Dict[str, object]:
    """Validate all 80 samples and write source-group-isolated train/val/test CSV files."""
    records = _read_manifest(data_root, "image") + _read_manifest(data_root, "video")
    expected = {stratum: samples_per_class for stratum in _STRATA}
    actual = Counter(f"{row.get('media_type')}_{row.get('label')}" for row in records)
    shortfalls = {
        stratum: expected[stratum] - actual[stratum]
        for stratum in _STRATA
        if actual[stratum] < expected[stratum]
    }
    excesses = {
        stratum: actual[stratum] - expected[stratum]
        for stratum in _STRATA
        if actual[stratum] > expected[stratum]
    }
    if shortfalls or excesses:
        raise ValueError(f"Expected exactly {samples_per_class} samples per class; shortfalls={shortfalls}, excesses={excesses}")

    seen_sample_ids = set()
    seen_hashes = set()
    for row in records:
        sample_id = row.get("sample_id", "")
        if not sample_id or sample_id in seen_sample_ids:
            raise ValueError(f"Missing or duplicate sample ID in {row.get('path')}")
        seen_sample_ids.add(sample_id)
        if row.get("label") not in {"real", "fake"} or not row.get("group_id"):
            raise ValueError(f"Missing source label or group ID for sample {sample_id}")

        relative_path = Path(row["path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Manifest path is not a safe relative path: {row['path']}")
        full_path = (data_root / relative_path).resolve()
        if not full_path.is_relative_to(data_root.resolve()) or not full_path.is_file():
            raise ValueError(f"Manifest media is missing or outside the dataset root: {row['path']}")
        _validate_media(full_path, row["media_type"])
        digest = _sha256(full_path)
        if digest != row.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for sample {sample_id}")
        if digest in seen_hashes:
            raise ValueError(f"Duplicate media content in the demo dataset: {sample_id}")
        seen_hashes.add(digest)

    assignment = _assign_groups(records, samples_per_class, seed)
    out_records: Dict[str, List[Dict[str, str]]] = {
        media_type: [] for media_type in ("image", "video")
    }
    split_counts = {split: Counter() for split in _SPLIT_NAMES}
    for row in records:
        split = assignment[row["group_id"]]
        label_id = "0" if row["label"] == "real" else "1"
        rel_path_from_repo = (Path("data") / "demo" / row["path"]).as_posix()
        out_row = {
            **row,
            "identity_id": row["group_id"],
            "label_name": row["label"],
            "label": label_id,
            "split": split,
        }
        out_row["filepath" if row["media_type"] == "image" else "video_path"] = rel_path_from_repo
        out_records[row["media_type"]].append(out_row)
        split_counts[split][f"{row['media_type']}_{row['label']}"] += 1

    metadata_dir = data_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for media_type, rows in out_records.items():
        fields = list(dict.fromkeys(_MANIFEST_COLUMNS + ["identity_id", "label_name", "split", "filepath", "video_path"]))
        for split in _SPLIT_NAMES:
            split_path = metadata_dir / f"{media_type}_{split}.csv"
            with split_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(row for row in rows if row["split"] == split)

    summary = {
        "sample_count": len(records),
        "seed": seed,
        "split_group_counts": {
            split: dict(split_counts[split]) for split in _SPLIT_NAMES
        },
        "group_overlap": False,
    }
    with (metadata_dir / "dataset_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return summary
