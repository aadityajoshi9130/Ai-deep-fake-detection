"""Build identity-, source-, and generator-isolated image benchmark splits."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from urllib.parse import urlparse

from src.data.dataset_downloader import _sha256, _validate_media


_SPLITS = ("train", "val", "test")
_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
_REQUIRED_COLUMNS = {
    "sample_id",
    "path",
    "label",
    "dataset_name",
    "license",
    "license_url",
    "license_verified",
    "permitted_use",
    "source_url",
    "label_source_url",
    "group_id",
    "generator",
    "identity_id",
    "original_id",
    "sha256",
}


class _DisjointSet:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, first: int, second: int) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return
        if self.rank[first_root] < self.rank[second_root]:
            first_root, second_root = second_root, first_root
        self.parent[second_root] = first_root
        if self.rank[first_root] == self.rank[second_root]:
            self.rank[first_root] += 1


def _read_image_manifest(data_root: Path) -> List[Dict[str, str]]:
    manifest_path = data_root / "metadata" / "image_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Image source manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Image manifest is missing required provenance fields: {sorted(missing)}")
        records = list(reader)
    if not records:
        raise ValueError("Image source manifest contains no samples")

    seen_samples = set()
    seen_hashes = set()
    for row in records:
        sample_id = row["sample_id"].strip()
        if not sample_id or sample_id in seen_samples:
            raise ValueError(f"Missing or duplicate image sample_id: {sample_id!r}")
        seen_samples.add(sample_id)
        if row["label"] not in {"real", "fake"}:
            raise ValueError(f"Invalid source label for image sample {sample_id}")
        if row["license_verified"].strip().lower() not in {"true", "yes", "1"}:
            raise ValueError(f"Unverified license for image sample {sample_id}")
        if row["permitted_use"].strip().lower() != "training_and_evaluation":
            raise ValueError(f"Training/evaluation permission is missing for image sample {sample_id}")
        for column in ("dataset_name", "license", "license_url", "source_url", "label_source_url",
                       "group_id", "generator", "identity_id", "original_id", "sha256"):
            if not row[column].strip():
                raise ValueError(f"Missing {column} for image sample {sample_id}")
        for column in ("license_url", "source_url", "label_source_url"):
            parsed = urlparse(row[column].strip())
            if parsed.scheme != "https" or not parsed.netloc:
                raise ValueError(f"{column} must be a public HTTPS URL for image sample {sample_id}")
        if row["label"] == "fake" and row["generator"].strip().lower() in {
            "real", "photograph", "unknown", "n/a",
        }:
            raise ValueError(f"Fake sample {sample_id} has no verified generator label")

        relative_path = Path(row["path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Image manifest path is not a safe relative path: {row['path']}")
        media_path = (data_root / relative_path).resolve()
        if not media_path.is_relative_to(data_root.resolve()) or not media_path.is_file():
            raise ValueError(f"Image media is missing or outside the dataset root: {row['path']}")
        _validate_media(media_path, "image")
        digest = _sha256(media_path)
        if digest != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for image sample {sample_id}")
        if digest in seen_hashes:
            raise ValueError(f"Duplicate image content in source manifest: {sample_id}")
        seen_hashes.add(digest)
        row["sample_id"] = sample_id
        row["path"] = str(media_path)
    return records


def _group_records(records: List[Dict[str, str]]) -> List[List[int]]:
    groups = _DisjointSet(len(records))
    owner_by_token: Dict[Tuple[str, str], int] = {}
    for index, row in enumerate(records):
        for field in ("identity_id", "original_id", "group_id"):
            token = (field, row[field].strip())
            previous = owner_by_token.setdefault(token, index)
            groups.union(index, previous)

    components: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(records)):
        components[groups.find(index)].append(index)
    return list(components.values())


def _component_counts(
    component: Iterable[int],
    records: List[Dict[str, str]],
) -> Counter:
    counts = Counter()
    for index in component:
        row = records[index]
        counts[("label", row["label"])] += 1
        if row["label"] == "fake":
            counts[("generator", row["generator"])] += 1
    return counts


def _assignment_cost(
    counts: Counter,
    targets: Dict[Tuple[str, str, str], float],
    generators: Iterable[str],
) -> float:
    strata = [("label", label) for label in ("real", "fake")]
    strata.extend(("generator", generator) for generator in generators)
    return sum(
        ((counts[(kind, value, split)] - targets[(kind, value, split)])
         / max(1.0, targets[(kind, value, split)])) ** 2
        for kind, value in strata
        for split in _SPLITS
    )


def prepare_image_generator_splits(
    data_root: Path,
    held_out_generator: str,
    seed: int = 42,
) -> Dict[str, object]:
    """Write image splits that keep one generator, identities, and originals isolated."""
    data_root = data_root.resolve()
    held_out_generator = held_out_generator.strip()
    if not held_out_generator:
        raise ValueError("held_out_generator must be specified")
    records = _read_image_manifest(data_root)
    fake_generators = sorted({row["generator"] for row in records if row["label"] == "fake"})
    if held_out_generator not in fake_generators:
        raise ValueError(f"Held-out generator is absent from the source manifest: {held_out_generator}")
    if len(fake_generators) < 3:
        raise ValueError("At least three fake generators are required: two for training and one held out")

    components = _group_records(records)
    component_counts = [_component_counts(component, records) for component in components]
    split_by_component: Dict[int, str] = {}
    total_counts = Counter()
    for component_count in component_counts:
        total_counts.update(component_count)

    held_out_indices = [
        index for index, row in enumerate(records)
        if row["label"] == "fake" and row["generator"] == held_out_generator
    ]
    held_out_index_set = set(held_out_indices)
    held_out_components = {
        component_index
        for component_index, component in enumerate(components)
        if any(index in held_out_index_set for index in component)
    }
    counts_by_split = {split: Counter() for split in _SPLITS}
    for component_index in held_out_components:
        split_by_component[component_index] = "test"
        counts_by_split["test"].update(component_counts[component_index])

    targets = {
        (kind, value, split): total_counts[(kind, value)] * _RATIOS[split]
        for kind, values in (("label", ("real", "fake")), ("generator", fake_generators))
        for value in values
        for split in _SPLITS
    }
    for split in _SPLITS:
        targets[("generator", held_out_generator, split)] = (
            total_counts[("generator", held_out_generator)] if split == "test" else 0.0
        )

    remaining = [index for index in range(len(components)) if index not in held_out_components]
    rng = random.Random(seed)
    rng.shuffle(remaining)
    remaining.sort(key=lambda index: -len(components[index]))
    for component_index in remaining:
        component_count = component_counts[component_index]
        candidates = []
        for split in _SPLITS:
            updated_counts = {name: counts.copy() for name, counts in counts_by_split.items()}
            updated_counts[split].update(component_count)
            flattened = Counter({
                (kind, value, name): value_count
                for name, split_counts in updated_counts.items()
                for (kind, value), value_count in split_counts.items()
            })
            cost = _assignment_cost(flattened, targets, fake_generators)
            candidates.append((cost, rng.random(), split, updated_counts))
        _, _, selected_split, counts_by_split = min(candidates, key=lambda item: (item[0], item[1]))
        split_by_component[component_index] = selected_split

    rows_by_split: Dict[str, List[Dict[str, str]]] = {split: [] for split in _SPLITS}
    output_root = data_root.parent
    for component_index, component in enumerate(components):
        split = split_by_component[component_index]
        for index in component:
            row = dict(records[index])
            row["label_name"] = row["label"]
            row["label"] = "0" if row["label"] == "real" else "1"
            row["split"] = split
            try:
                row["filepath"] = Path(row["path"]).relative_to(output_root.parent).as_posix()
            except ValueError:
                row["filepath"] = row["path"]
            rows_by_split[split].append(row)

    for split, rows in rows_by_split.items():
        if not rows or {row["label"] for row in rows} != {"0", "1"}:
            raise ValueError(f"{split} split must contain both authentic and manipulated samples")
    train_generators = {
        row["generator"] for row in rows_by_split["train"] if row["label"] == "1"
    }
    validation_generators = {
        row["generator"] for row in rows_by_split["val"] if row["label"] == "1"
    }
    test_generators = {
        row["generator"] for row in rows_by_split["test"] if row["label"] == "1"
    }
    if len(train_generators) < 2:
        raise ValueError("Training split must contain at least two fake generators")
    if held_out_generator in train_generators | validation_generators:
        raise ValueError("Held-out generator leaked into training or validation")
    if held_out_generator not in test_generators:
        raise ValueError("Held-out generator is missing from the test split")

    metadata_dir = data_root / "metadata"
    fields = list(records[0])
    fields.extend(field for field in ("label_name", "split", "filepath") if field not in fields)
    for split, rows in rows_by_split.items():
        with (metadata_dir / f"image_{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "sample_count": len(records),
        "seed": seed,
        "held_out_generator": held_out_generator,
        "generator_distribution": {
            split: dict(sorted(Counter(
                row["generator"] for row in rows if row["label"] == "1"
            ).items()))
            for split, rows in rows_by_split.items()
        },
        "split_counts": {
            split: dict(Counter(row["label_name"] for row in rows))
            for split, rows in rows_by_split.items()
        },
        "group_overlap": {"identity": False, "original": False, "sha256": False},
        "held_out_generator_exclusive_to_test": True,
    }
    with (metadata_dir / "image_split_report.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return summary
