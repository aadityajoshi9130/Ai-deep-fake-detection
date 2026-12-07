import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.dataset_downloader import _sha256
from src.data.image_generator_splits import prepare_image_generator_splits


def _write_catalog(
    root: Path,
    duplicate_last: bool = False,
    shared_original: bool = False,
) -> None:
    metadata = root / "metadata"
    metadata.mkdir(parents=True)
    fields = [
        "sample_id", "path", "media_type", "label", "dataset_name", "license",
        "license_url", "license_verified", "permitted_use", "source_url",
        "download_url", "label_source_url", "group_id", "generator",
        "identity_id", "original_id", "sha256", "downloaded_at",
    ]
    rows = []
    image_index = 0
    for label, generator, count in (
        ("real", "photograph", 9),
        ("fake", "generator-a", 9),
        ("fake", "generator-b", 9),
        ("fake", "generator-heldout", 9),
    ):
        for index in range(count):
            sample_id = f"{generator}-{index}"
            relative_path = Path("images") / label / f"{sample_id}.jpg"
            destination = root / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            if duplicate_last and sample_id == "generator-heldout-8":
                previous = root / "images" / "fake" / "generator-heldout-7.jpg"
                destination.write_bytes(previous.read_bytes())
            else:
                pixels = np.full((80, 80, 3), image_index, dtype=np.uint8)
                pixels[10:20, 10:20] = (image_index + 40) % 255
                assert cv2.imwrite(str(destination), pixels)
            rows.append({
                "sample_id": sample_id,
                "path": relative_path.as_posix(),
                "media_type": "image",
                "label": label,
                "dataset_name": "curated-fixture",
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_verified": "true",
                "permitted_use": "training_and_evaluation",
                "source_url": "https://example.org/source",
                "download_url": f"https://example.org/{sample_id}.jpg",
                "label_source_url": "https://example.org/labels.csv",
                "group_id": sample_id,
                "generator": generator,
                "identity_id": f"identity-{sample_id}",
                "original_id": (
                    "shared-original"
                    if shared_original and sample_id in {"photograph-0", "generator-a-0"}
                    else f"original-{sample_id}"
                ),
                "sha256": _sha256(destination),
                "downloaded_at": "2026-01-01T00:00:00Z",
            })
            image_index += 1
    with (metadata / "image_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_split(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_image_splits_hold_out_generator_and_keep_identity_and_original_groups(tmp_path):
    root = tmp_path / "demo"
    _write_catalog(root, shared_original=True)

    report = prepare_image_generator_splits(root, "generator-heldout", seed=7)
    splits = {
        split: _read_split(root / "metadata" / f"image_{split}.csv")
        for split in ("train", "val", "test")
    }

    assert report["held_out_generator_exclusive_to_test"]
    assert report["generator_distribution"]["test"]["generator-heldout"] == 9
    for split in ("train", "val"):
        assert "generator-heldout" not in report["generator_distribution"][split]
    for field in ("identity_id", "original_id", "sha256"):
        owners = [
            {row[field] for row in rows}
            for rows in splits.values()
        ]
        assert all(owners[first].isdisjoint(owners[second])
                   for first in range(3) for second in range(first + 1, 3))
    assert all({row["label"] for row in rows} == {"0", "1"} for rows in splits.values())
    shared_original_owners = [
        split
        for split, rows in splits.items()
        if any(row["original_id"] == "shared-original" for row in rows)
    ]
    assert len(shared_original_owners) == 1
    stored_report = json.loads((root / "metadata" / "image_split_report.json").read_text())
    assert stored_report["held_out_generator"] == "generator-heldout"


def test_image_split_refuses_duplicate_media_hashes(tmp_path):
    root = tmp_path / "demo"
    _write_catalog(root, duplicate_last=True)

    with pytest.raises(ValueError, match="Duplicate image content"):
        prepare_image_generator_splits(root, "generator-heldout")
