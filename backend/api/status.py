"""Read-only dataset, model, and training status endpoints."""

import csv
import json
from pathlib import Path
from typing import Dict, List, Literal

from fastapi import APIRouter, HTTPException


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = PROJECT_ROOT / "data" / "demo"
EXPECTED_PER_CLASS = 20
router = APIRouter()


def _read_manifest(path: Path) -> Dict[str, int]:
    counts = {"real": 0, "fake": 0}
    if not path.is_file():
        return counts
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            label = (row.get("label") or "").strip().lower()
            if label in counts:
                counts[label] += 1
    return counts


def _dataset_status() -> dict:
    metadata_dir = DEMO_ROOT / "metadata"
    image_counts = _read_manifest(metadata_dir / "image_manifest.csv")
    video_counts = _read_manifest(metadata_dir / "video_manifest.csv")
    sources_path = metadata_dir / "sources.json"
    sources: List[dict] = []
    if sources_path.is_file():
        with sources_path.open("r", encoding="utf-8") as stream:
            sources = json.load(stream).get("sources", [])

    counts = {
        "image_real": image_counts["real"],
        "image_fake": image_counts["fake"],
        "video_real": video_counts["real"],
        "video_fake": video_counts["fake"],
    }
    splits_present = all(
        (metadata_dir / f"{media_type}_{split}.csv").is_file()
        for media_type in ("image", "video")
        for split in ("train", "val", "test")
    )
    split_sample_counts = {}
    split_classes_complete = splits_present
    group_assignments = {}
    media_files_present = splits_present
    if splits_present:
        for media_type in ("image", "video"):
            path_column = "filepath" if media_type == "image" else "video_path"
            for split in ("train", "val", "test"):
                split_name = f"{media_type}_{split}"
                with (metadata_dir / f"{split_name}.csv").open(
                    "r", encoding="utf-8", newline=""
                ) as stream:
                    rows = list(csv.DictReader(stream))
                split_sample_counts[split_name] = len(rows)
                labels = {
                    (row.get("label") or "").strip().lower()
                    for row in rows
                }
                if not rows or not labels.intersection({"0", "real"}) or not labels.intersection({"1", "fake"}):
                    split_classes_complete = False
                for row in rows:
                    group_id = (row.get("identity_id") or row.get("group_id") or "").strip()
                    if not group_id:
                        split_classes_complete = False
                    elif group_id in group_assignments and group_assignments[group_id] != split:
                        group_assignments[group_id] = "overlap"
                    else:
                        group_assignments[group_id] = split
                    media_value = (row.get(path_column) or "").strip()
                    media_path = (PROJECT_ROOT / media_value).resolve() if media_value else PROJECT_ROOT
                    if (
                        not media_value
                        or not media_path.is_relative_to(PROJECT_ROOT)
                        or not media_path.is_file()
                    ):
                        media_files_present = False
    group_isolated = all(value != "overlap" for value in group_assignments.values())
    summary_path = metadata_dir / "dataset_summary.json"
    summary_valid = False
    if summary_path.is_file():
        with summary_path.open("r", encoding="utf-8") as stream:
            summary = json.load(stream)
        summary_valid = (
            summary.get("sample_count") == EXPECTED_PER_CLASS * 4
            and summary.get("group_overlap") is False
        )
    ready = (
        all(count == EXPECTED_PER_CLASS for count in counts.values())
        and splits_present
        and split_classes_complete
        and group_isolated
        and media_files_present
        and len(sources) > 0
        and summary_valid
    )
    return {
        "ready_for_training": ready,
        "expected_per_class": EXPECTED_PER_CLASS,
        "sample_counts": counts,
        "splits_present": splits_present,
        "split_sample_counts": split_sample_counts,
        "media_files_present": media_files_present,
        "group_isolated": group_isolated,
        "authorized_source_count": len(sources),
        "sources": [
            {
                "dataset_name": source.get("dataset_name", ""),
                "license": source.get("license", ""),
                "source_url": source.get("source_url", ""),
            }
            for source in sources
        ],
        "message": (
            "Dataset quota, source provenance, media, and group-isolated splits are present."
            if ready
            else "No complete authorized demo dataset is configured; training requires verified sources, 20 samples per class, readable media, and group-isolated splits."
        ),
    }


def _checkpoint_status(relative_path: str) -> dict:
    checkpoint = PROJECT_ROOT / relative_path
    present = checkpoint.is_file()
    return {
        "checkpoint": relative_path,
        "present": present,
        "size_bytes": checkpoint.stat().st_size if present else None,
        "verification": "File presence only; compatibility is checked when inference loads the checkpoint.",
    }


def _latest_training_report(report_root: Path) -> dict:
    if not report_root.is_dir():
        return {"available": False}
    reports = sorted(
        report_root.glob("run_*/evaluation_report.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not reports:
        return {"available": False}
    report_path = reports[0]
    with report_path.open("r", encoding="utf-8") as stream:
        report = json.load(stream)
    return {
        "available": True,
        "report": report_path.relative_to(PROJECT_ROOT).as_posix(),
        "modified_at": report_path.stat().st_mtime,
        "model": report.get("model"),
        "split_counts": report.get("split_counts", {}),
        "test_metrics": report.get("test_metrics", {}),
        "limitations": report.get("limitations"),
    }


@router.get("/status/dataset")
async def dataset_status():
    return _dataset_status()


@router.get("/status/models")
async def model_status():
    return {
        "spatial": _checkpoint_status("checkpoints/resnet18_calibrated.pth"),
        "temporal": _checkpoint_status("models/video/best_model.pt"),
        "frequency": {
            "available": True,
            "type": "deterministic signal analysis; no trained checkpoint",
        },
    }


@router.get("/status/training")
async def training_status():
    return {
        "image": _latest_training_report(PROJECT_ROOT / "checkpoints" / "demo_image"),
        "video": _latest_training_report(PROJECT_ROOT / "models" / "video" / "demo"),
    }


@router.get("/evaluation/{media_type}")
async def evaluation_report(media_type: Literal["image", "video"]):
    report_root = (
        PROJECT_ROOT / "checkpoints" / "demo_image"
        if media_type == "image"
        else PROJECT_ROOT / "models" / "video" / "demo"
    )
    report = _latest_training_report(report_root)
    if not report["available"]:
        raise HTTPException(status_code=404, detail=f"No {media_type} evaluation report is available.")
    return report
