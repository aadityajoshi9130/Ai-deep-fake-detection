"""Download a small demo dataset from explicitly authorized source manifests."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
from PIL import Image, UnidentifiedImageError


SAMPLES_PER_CLASS = 20
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 30
_REQUIRED_COLUMNS = {
    "sample_id",
    "media_type",
    "label",
    "dataset_name",
    "license",
    "license_url",
    "license_verified",
    "permitted_use",
    "download_url",
    "source_url",
    "label_source_url",
    "filename",
    "group_id",
    "generator",
    "identity_id",
    "original_id",
}
_MANIFEST_COLUMNS = [
    "sample_id",
    "path",
    "media_type",
    "label",
    "dataset_name",
    "license",
    "license_url",
    "license_verified",
    "permitted_use",
    "source_url",
    "download_url",
    "label_source_url",
    "group_id",
    "generator",
    "identity_id",
    "original_id",
    "sha256",
    "downloaded_at",
]


@dataclass(frozen=True)
class SourceSample:
    sample_id: str
    media_type: str
    label: str
    dataset_name: str
    license: str
    license_verified: bool
    permitted_use: str
    download_url: str
    source_url: str
    label_source_url: str
    filename: str
    group_id: str
    license_url: str
    generator: str
    identity_id: str
    original_id: str


@dataclass
class AcquisitionReport:
    requested_per_class: int
    downloaded: Dict[str, int]
    shortfalls: Dict[str, int]
    errors: List[Dict[str, str]]
    complete: bool


def _is_https_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def _safe_filename(value: str, media_type: str) -> str:
    name = Path(value).name
    if not name or name in {".", ".."} or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError(f"Invalid source filename: {value!r}")
    expected_extensions = (
        {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        if media_type == "image"
        else {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    )
    if Path(name).suffix.lower() not in expected_extensions:
        raise ValueError(f"Unsupported {media_type} extension in source filename: {name}")
    return name


def _validate_sample_id(value: str, line_number: int) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", value) or value in {".", ".."}:
        raise ValueError(f"Invalid sample_id on catalog line {line_number}")
    return value


def load_source_catalog(catalog_path: Path) -> List[SourceSample]:
    """Load rows whose labels come from a cited source manifest, never filenames."""
    with catalog_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Source catalog is missing required columns: {sorted(missing)}")

        samples: List[SourceSample] = []
        seen_ids = set()
        for line_number, row in enumerate(reader, start=2):
            sample_id = _validate_sample_id((row["sample_id"] or "").strip(), line_number)
            if not sample_id or sample_id in seen_ids:
                raise ValueError(f"Missing or duplicate sample_id on catalog line {line_number}")
            seen_ids.add(sample_id)

            media_type = (row["media_type"] or "").strip().lower()
            label = (row["label"] or "").strip().lower()
            if media_type not in {"image", "video"} or label not in {"real", "fake"}:
                raise ValueError(f"Invalid media_type or source label on catalog line {line_number}")
            if (row["license_verified"] or "").strip().lower() not in {"true", "yes", "1"}:
                raise ValueError(
                    f"Catalog line {line_number} must attest that its license and intended use were verified"
                )
            permitted_use = (row["permitted_use"] or "").strip().lower()
            if permitted_use != "training_and_evaluation":
                raise ValueError(
                    f"Catalog line {line_number} is not authorized for both training and evaluation"
                )
            for url_column in ("download_url", "source_url", "label_source_url", "license_url"):
                if not _is_https_url((row[url_column] or "").strip()):
                    raise ValueError(f"{url_column} must be a public HTTPS URL on line {line_number}")

            license_name = (row["license"] or "").strip()
            dataset_name = (row["dataset_name"] or "").strip()
            group_id = (row["group_id"] or "").strip()
            generator = (row["generator"] or "").strip()
            identity_id = (row["identity_id"] or "").strip()
            original_id = (row["original_id"] or "").strip()
            if not all((license_name, dataset_name, group_id, generator, identity_id, original_id)):
                raise ValueError(
                    f"License, dataset_name, group_id, generator, identity_id, and original_id "
                    f"are required on line {line_number}"
                )
            if label == "fake" and generator.lower() in {"real", "photograph", "unknown", "n/a"}:
                raise ValueError(f"Fake samples require a source-provided generator on line {line_number}")

            samples.append(
                SourceSample(
                    sample_id=sample_id,
                    media_type=media_type,
                    label=label,
                    dataset_name=dataset_name,
                    license=license_name,
                    license_verified=True,
                    permitted_use=permitted_use,
                    download_url=row["download_url"].strip(),
                    source_url=row["source_url"].strip(),
                    label_source_url=row["label_source_url"].strip(),
                    filename=_safe_filename(row["filename"].strip(), media_type),
                    group_id=group_id,
                    license_url=row["license_url"].strip(),
                    generator=generator,
                    identity_id=identity_id,
                    original_id=original_id,
                )
            )
    return samples


def _download_to_path(url: str, destination: Path) -> int:
    request = urllib.request.Request(url, headers={"User-Agent": "DeepGuardAI-DemoDataset/1.0"})
    total = 0
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        final_url = response.geturl()
        if not _is_https_url(final_url):
            raise ValueError("Download redirected away from HTTPS")
        with destination.open("wb") as target:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"File exceeds the {MAX_DOWNLOAD_BYTES}-byte download limit")
                target.write(chunk)
    if total == 0:
        raise ValueError("Downloaded file is empty")
    return total


def _validate_media(path: Path, media_type: str) -> None:
    if media_type == "image":
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.convert("RGB").load()
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Invalid or corrupted image: {exc}") from exc
        return

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Video decoder could not open the downloaded file")
        success, frame = capture.read()
        if not success or frame is None or frame.size == 0:
            raise ValueError("Video has no decodable frames")
    finally:
        capture.release()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(root: Path, media_type: str) -> Path:
    name = "image_manifest.csv" if media_type == "image" else "video_manifest.csv"
    return root / "metadata" / name


def _read_existing_records(root: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    for media_type in ("image", "video"):
        manifest_path = _manifest_path(root, media_type)
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8", newline="") as stream:
                records.extend(csv.DictReader(stream))
    return records


def _write_manifests(root: Path, records: List[Dict[str, str]]) -> None:
    metadata_dir = root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for media_type in ("image", "video"):
        manifest_path = _manifest_path(root, media_type)
        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=_MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(record for record in records if record["media_type"] == media_type)

    sources: Dict[Tuple[str, str], Dict[str, str]] = {}
    for record in records:
        key = (record["dataset_name"], record["license"])
        sources[key] = {
            "dataset_name": record["dataset_name"],
            "license": record["license"],
            "license_url": record["license_url"],
            "source_url": record["source_url"],
            "label_source_url": record["label_source_url"],
        }
    with (metadata_dir / "sources.json").open("w", encoding="utf-8") as stream:
        json.dump({"sources": list(sources.values())}, stream, indent=2)


def acquire_demo_dataset(
    catalog_path: Path,
    output_root: Path,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    samples_per_class: int = SAMPLES_PER_CLASS,
) -> AcquisitionReport:
    """Download at most the configured class quota and preserve per-file provenance."""
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be at least one")
    catalog = load_source_catalog(catalog_path)
    output_root.mkdir(parents=True, exist_ok=True)
    for media_type in ("image", "video"):
        for label in ("real", "fake"):
            (output_root / ("images" if media_type == "image" else "videos") / label).mkdir(
                parents=True, exist_ok=True
            )

    records = _read_existing_records(output_root)
    counts = {
        f"{media_type}_{label}": sum(
            1 for record in records if record["media_type"] == media_type and record["label"] == label
        )
        for media_type in ("image", "video")
        for label in ("real", "fake")
    }
    errors: List[Dict[str, str]] = []
    seen_urls = {record["download_url"] for record in records}
    seen_hashes = {record["sha256"] for record in records}
    existing_by_id = {record["sample_id"]: record for record in records}
    eligible = [
        sample
        for sample in catalog
        if sample.permitted_use == "training_and_evaluation"
    ]

    for index, sample in enumerate(eligible, start=1):
        key = f"{sample.media_type}_{sample.label}"
        if counts[key] >= samples_per_class:
            continue
        if sample.download_url in seen_urls:
            errors.append({"sample_id": sample.sample_id, "error": "Duplicate source URL"})
            continue

        old_record = existing_by_id.get(sample.sample_id)
        if old_record:
            existing_path = output_root / old_record["path"]
            if (
                existing_path.is_file()
                and old_record["download_url"] == sample.download_url
                and old_record["label_source_url"] == sample.label_source_url
                and _sha256(existing_path) == old_record["sha256"]
            ):
                counts[key] += 1
                seen_urls.add(sample.download_url)
                seen_hashes.add(old_record["sha256"])
                continue
            errors.append({"sample_id": sample.sample_id, "error": "Existing manifest entry conflicts with source"})
            continue

        directory = "images" if sample.media_type == "image" else "videos"
        destination = output_root / directory / sample.label / f"{sample.sample_id}{Path(sample.filename).suffix.lower()}"
        if destination.exists():
            errors.append({"sample_id": sample.sample_id, "error": "Refusing to overwrite an existing file"})
            continue

        try:
            with tempfile.NamedTemporaryFile(
                prefix="deepguard-", suffix=Path(sample.filename).suffix.lower(),
                dir=str(destination.parent), delete=False
            ) as temp_file:
                temp_path = Path(temp_file.name)
            try:
                _download_to_path(sample.download_url, temp_path)
                _validate_media(temp_path, sample.media_type)
                digest = _sha256(temp_path)
                if digest in seen_hashes:
                    raise ValueError("Duplicate media content (SHA-256)")
                os.rename(temp_path, destination)
            finally:
                if temp_path.exists():
                    temp_path.unlink()

            record = {
                "sample_id": sample.sample_id,
                "path": destination.relative_to(output_root).as_posix(),
                "media_type": sample.media_type,
                "label": sample.label,
                "dataset_name": sample.dataset_name,
                "license": sample.license,
                "license_url": sample.license_url,
                "license_verified": "true",
                "permitted_use": sample.permitted_use,
                "source_url": sample.source_url,
                "download_url": sample.download_url,
                "label_source_url": sample.label_source_url,
                "group_id": sample.group_id,
                "generator": sample.generator,
                "identity_id": sample.identity_id,
                "original_id": sample.original_id,
                "sha256": digest,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            }
            records.append(record)
            existing_by_id[sample.sample_id] = record
            seen_urls.add(sample.download_url)
            seen_hashes.add(digest)
            counts[key] += 1
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append({"sample_id": sample.sample_id, "error": str(exc)})

        if progress_callback:
            progress_callback(
                int(index * 100 / max(1, len(eligible))),
                f"Processed {index} of {len(eligible)} authorized source entries",
            )

    _write_manifests(output_root, records)
    shortfalls = {
        key: max(0, samples_per_class - count)
        for key, count in counts.items()
        if count < samples_per_class
    }
    report = AcquisitionReport(
        requested_per_class=samples_per_class,
        downloaded=counts,
        shortfalls=shortfalls,
        errors=errors,
        complete=not shortfalls,
    )
    report_path = output_root / "metadata" / "download_report.json"
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(asdict(report), stream, indent=2)
    return report
