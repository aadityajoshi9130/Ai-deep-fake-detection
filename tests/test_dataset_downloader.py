import csv
from pathlib import Path

import numpy as np
import pytest

from src.data.dataset_downloader import (
    acquire_demo_dataset,
    load_source_catalog,
)
from src.data.demo_dataset import prepare_demo_splits


def _catalog(path: Path, *, permitted_use="training_and_evaluation", verified="true"):
    fields = [
        "sample_id", "media_type", "label", "dataset_name", "license", "license_url",
        "license_verified", "permitted_use", "download_url", "source_url",
        "label_source_url", "filename", "group_id", "generator", "identity_id", "original_id",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "sample_id": "sample-1",
            "media_type": "image",
            "label": "real",
            "dataset_name": "Licensed Demo Set",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "license_verified": verified,
            "permitted_use": permitted_use,
            "download_url": "https://example.org/media.jpg",
            "source_url": "https://example.org/dataset",
            "label_source_url": "https://example.org/manifest.csv",
            "filename": "media.jpg",
            "group_id": "identity-1",
            "generator": "photograph",
            "identity_id": "identity-1",
            "original_id": "original-1",
        })


def test_catalog_requires_source_license_and_training_permission(tmp_path):
    catalog_path = tmp_path / "sources.csv"
    _catalog(catalog_path, permitted_use="evaluation")
    with pytest.raises(ValueError, match="training and evaluation"):
        load_source_catalog(catalog_path)

    _catalog(catalog_path, verified="false")
    with pytest.raises(ValueError, match="license and intended use"):
        load_source_catalog(catalog_path)


def test_acquisition_reports_shortfall_without_fabricating_media(tmp_path, monkeypatch):
    catalog_path = tmp_path / "sources.csv"
    _catalog(catalog_path)

    def fail_download(url, destination):
        raise OSError("source unavailable")

    monkeypatch.setattr("src.data.dataset_downloader._download_to_path", fail_download)
    report = acquire_demo_dataset(catalog_path, tmp_path / "data", samples_per_class=1)

    assert not report.complete
    assert report.downloaded["image_real"] == 0
    assert report.shortfalls["image_real"] == 1
    assert report.shortfalls["video_fake"] == 1
    assert report.errors[0]["error"] == "source unavailable"
    assert (tmp_path / "data" / "metadata" / "download_report.json").is_file()
    assert not list((tmp_path / "data").rglob("*.jpg"))


def test_demo_splits_are_complete_and_group_isolated(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    metadata = root / "metadata"
    metadata.mkdir(parents=True)
    monkeypatch.setattr("src.data.demo_dataset._validate_media", lambda path, media_type: None)

    fields = [
        "sample_id", "path", "media_type", "label", "dataset_name", "license", "license_url",
        "license_verified", "permitted_use", "source_url", "download_url", "label_source_url",
        "group_id", "generator", "identity_id", "original_id", "sha256", "downloaded_at",
    ]
    for media_type in ("image", "video"):
        manifest_path = metadata / ("image_manifest.csv" if media_type == "image" else "video_manifest.csv")
        with manifest_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            extension = ".jpg" if media_type == "image" else ".mp4"
            for label in ("real", "fake"):
                for index in range(20):
                    sample_id = f"{media_type}-{label}-{index}"
                    relative = Path("images" if media_type == "image" else "videos") / label / f"{sample_id}{extension}"
                    destination = root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(sample_id.encode("utf-8"))
                    from src.data.dataset_downloader import _sha256
                    writer.writerow({
                        "sample_id": sample_id,
                        "path": relative.as_posix(),
                        "media_type": media_type,
                        "label": label,
                        "dataset_name": "test fixture",
                        "license": "test",
                        "license_url": "https://example.org/license",
                        "license_verified": "true",
                        "permitted_use": "training_and_evaluation",
                        "source_url": "https://example.org/dataset",
                        "download_url": f"https://example.org/{sample_id}{extension}",
                        "label_source_url": "https://example.org/manifest",
                        "group_id": f"group-{media_type}-{label}-{index}",
                        "generator": "fixture",
                        "identity_id": f"identity-{media_type}-{label}-{index}",
                        "original_id": f"original-{media_type}-{label}-{index}",
                        "sha256": _sha256(destination),
                        "downloaded_at": "2026-01-01T00:00:00Z",
                    })

    summary = prepare_demo_splits(root, samples_per_class=20, seed=7)
    assert summary["sample_count"] == 80
    group_sets = []
    for split in ("train", "val", "test"):
        for media_type in ("image", "video"):
            manifest = metadata / f"{media_type}_{split}.csv"
            with manifest.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            assert rows
            group_sets.append({row["group_id"] for row in rows})
    for index, first in enumerate(group_sets):
        assert all(first.isdisjoint(second) for second in group_sets[index + 1:])
