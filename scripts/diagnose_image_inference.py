"""Compare image inference diagnostics across labeled local samples."""

import argparse
import csv
import hashlib
import json
import logging
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.image_service import ImageAnalysisService
from preprocessing.image import ImagePreprocessor


def _label_group(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"0", "real", "authentic"}:
        return "real"
    if normalized in {"1", "fake", "manipulated", "non-authentic"}:
        return "fake"
    return ""


def _resolve_sample_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    if not resolved.is_relative_to(PROJECT_ROOT) or not resolved.is_file():
        raise ValueError("Manifest image is missing or outside the workspace.")
    return resolved


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_samples(manifest_path: Path, split: str, per_class: int) -> List[Tuple[Dict[str, str], Path]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "filepath" not in rows[0] or "label" not in rows[0]:
        raise ValueError("The manifest must include filepath and label columns.")

    selected: List[Tuple[Dict[str, str], Path]] = []
    for label in ("real", "fake"):
        candidates = [
            row for row in rows
            if _label_group(row.get("label", "")) == label
            and (not row.get("split") or row["split"].strip().lower() == split.lower())
        ]
        if len(candidates) < per_class:
            raise ValueError(
                f"Manifest split '{split}' has {len(candidates)} {label} samples; "
                f"{per_class} are required."
            )
        selected.extend(
            (row, _resolve_sample_path(row["filepath"]))
            for row in candidates[:per_class]
        )
    return selected


def _run_edge_probes(service: ImageAnalysisService, authentic_image: np.ndarray) -> None:
    height, width = 256, 256
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    gradient = np.stack((x, y, (x + y) // 2), axis=-1).astype(np.uint8)
    checker = ((x // 16 + y // 16) % 2 * 255).astype(np.uint8)
    checkerboard = np.stack((checker, 255 - checker, checker), axis=-1)
    noise = np.random.default_rng(27).integers(0, 256, (height, width, 3), dtype=np.uint8)
    non_face_images = (gradient, checkerboard, noise)
    low_quality_images = tuple(
        cv2.resize(authentic_image, (size, size), interpolation=cv2.INTER_AREA)
        for size in (16, 24)
    )

    for category, images in (
        ("non-face", non_face_images),
        ("low-quality", low_quality_images),
    ):
        for index, image in enumerate(images, start=1):
            probe_id = uuid.uuid4().hex
            result = service.analyze_image(
                image,
                job_id=f"diag-{category}-{index}",
                media_name=f"{category}-{index}.png",
                diagnostic_context={
                    "request_id": probe_id,
                    "filename": "<redacted>.png",
                    "image_format": "generated diagnostic probe",
                    "image_width": image.shape[1],
                    "image_height": image.shape[0],
                },
            )
            if result["label"] != "inconclusive" or result["raw_score"] is not None:
                raise RuntimeError(f"The {category} probe {index} unexpectedly produced a forensic score.")
        print(f"{category}_probes={len(images)}/{len(images)} inconclusive", file=sys.stderr)


def _run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    samples = _select_samples(manifest_path.resolve(), args.split, args.per_class)
    service = ImageAnalysisService()
    file_hashes = set()
    tensor_hashes = set()
    tensor_sample_count = 0
    outcome_counts = {
        "TP": 0,
        "FP": 0,
        "TN": 0,
        "FN": 0,
        "abstain_fake": 0,
        "abstain_real": 0,
    }
    generator_outcomes = defaultdict(lambda: {key: 0 for key in outcome_counts})
    first_result = None
    first_image = None
    first_context = None

    writer = csv.writer(sys.stdout)
    writer.writerow([
        "sample",
        "ground_truth",
        "generator",
        "input_sha256",
        "tensor_sha256",
        "format",
        "width",
        "height",
        "file_bytes",
        "face_count",
        "face_confidence",
        "face_bounding_box",
        "face_crop_shape",
        "tensor_shape",
        "tensor_min",
        "tensor_max",
        "tensor_mean",
        "tensor_std",
        "raw_logits",
        "raw_probability",
        "temperature_scaled_probability",
        "spatial",
        "boundary",
        "texture",
        "chroma",
        "frequency",
        "high_freq_ratio",
        "grid_artifact",
        "spectral_slope",
        "radial_profile",
        "final_score",
        "weights_used",
        "real_threshold",
        "fake_threshold",
        "final_prediction",
        "final_label",
    ])

    for index, (row, path) in enumerate(samples):
        request_id = uuid.uuid4().hex
        image_sha256 = _file_sha256(path)
        file_hashes.add(image_sha256)
        with Image.open(path) as image_info:
            width, height = image_info.size
            image_format = image_info.format or "unknown"
        image_rgb = ImagePreprocessor.load_image_rgb(str(path))
        filename = "same-name.jpg" if args.same_filename else f"sample-{index + 1:02d}{path.suffix.lower()}"
        context = {
            "request_id": request_id,
            "filename": filename,
            "file_size_bytes": path.stat().st_size,
            "file_sha256": image_sha256,
            "image_width": width,
            "image_height": height,
            "image_format": image_format,
        }
        result = service.analyze_image(
            image_rgb,
            job_id=f"diag-{index:04d}",
            media_name=filename,
            diagnostic_context=context,
        )
        details = result.get("technical_details", {})
        model_diagnostics = details.get("spatial_model_diagnostics", {})
        tensor_sha256 = model_diagnostics.get("tensor_sha256") or ""
        if tensor_sha256:
            tensor_hashes.add(tensor_sha256)
            tensor_sample_count += 1

        truth = _label_group(row["label"])
        prediction = result["label"]
        outcome = (
            "TP" if truth == "fake" else "FP"
        ) if prediction == "fake" else (
            "TN" if truth == "real" else "FN"
        ) if prediction == "real" else (
            "abstain_fake" if truth == "fake" else "abstain_real"
        )
        outcome_counts[outcome] += 1
        generator = row.get("generator", "").strip() or "unknown"
        generator_outcomes[generator][outcome] += 1

        writer.writerow([
            f"sample-{index + 1:02d}",
            truth,
            generator,
            image_sha256,
            tensor_sha256,
            image_format,
            width,
            height,
            path.stat().st_size,
            details.get("face_detection_count", 0),
            details.get("face_detection_confidence"),
            json.dumps(details.get("face_bounding_box")),
            json.dumps(details.get("face_crop_dimensions")),
            json.dumps(model_diagnostics.get("tensor_shape")),
            model_diagnostics.get("tensor_min"),
            model_diagnostics.get("tensor_max"),
            model_diagnostics.get("tensor_mean"),
            model_diagnostics.get("tensor_std"),
            json.dumps(model_diagnostics.get("raw_logits")),
            model_diagnostics.get("raw_probability"),
            model_diagnostics.get("temperature_scaled_probability"),
            result["analysis"]["spatial"],
            details.get("spatial_boundary_score"),
            details.get("spatial_texture_score"),
            details.get("spatial_chroma_score"),
            result["analysis"]["frequency"],
            details.get("frequency_high_freq_ratio"),
            details.get("frequency_grid_score"),
            details.get("frequency_slope"),
            json.dumps(result.get("vis_assets", {}).get("radial_profile")),
            result["raw_score"],
            json.dumps(details.get("weights_used", {}), sort_keys=True),
            details.get("decision_thresholds", {}).get("authentic"),
            details.get("decision_thresholds", {}).get("fake"),
            result["prediction"],
            prediction,
        ])

        if index == 0:
            first_result = result
            first_image = image_rgb
            first_context = context

    if args.repeat_first and first_result is not None and first_image is not None and first_context is not None:
        repeated_context = {**first_context, "request_id": uuid.uuid4().hex}
        repeated = service.analyze_image(
            first_image,
            job_id="diag-repeat",
            media_name=first_context["filename"],
            diagnostic_context=repeated_context,
        )
        stable_fields = ("raw_score", "prediction")
        if any(repeated[field] != first_result[field] for field in stable_fields):
            raise RuntimeError("Repeated deterministic inference produced a different score or prediction.")
        if repeated["analysis"] != first_result["analysis"]:
            raise RuntimeError("Repeated deterministic inference produced different component scores.")
        print("repeat_same_image=PASS", file=sys.stderr)

    if first_image is not None:
        _run_edge_probes(service, first_image)

    print(
        f"ground_truth_outcomes={json.dumps({'counts': outcome_counts, 'by_generator': dict(generator_outcomes)}, sort_keys=True)}",
        file=sys.stderr,
    )
    print(
        f"distinct_files={len(file_hashes)}/{len(samples)} "
        f"distinct_model_tensors={len(tensor_hashes)}/{tensor_sample_count} "
        f"same_filename_mode={args.same_filename}",
        file=sys.stderr,
    )
    if len(file_hashes) != len(samples):
        raise RuntimeError("The selected manifest rows contain duplicate file content.")
    if len(tensor_hashes) != tensor_sample_count:
        print(
            "warning: at least two selected samples produced the same model input tensor",
            file=sys.stderr,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/splits/test.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--same-filename", action="store_true")
    parser.add_argument("--repeat-first", action="store_true")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be at least 1")
    try:
        return _run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"diagnostic failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
