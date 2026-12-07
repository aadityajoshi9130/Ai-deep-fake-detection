"""Small dependency-free training and evaluation artifact writers."""

import csv
import json
from pathlib import Path
from typing import List, Mapping

import cv2
import numpy as np


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write training report image: {path}")


def _plot_losses(history: List[Mapping[str, object]], path: Path) -> None:
    series = {
        "Train loss": [float(item["train_loss"]) for item in history],
        "Validation loss": [float(item["val_loss"]) for item in history],
    }
    width, height = 760, 460
    left, top, right, bottom = 78, 70, 720, 390
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    values = [value for points in series.values() for value in points]
    minimum, maximum = min(values), max(values)
    span = maximum - minimum or 1.0
    low = max(0.0, minimum - span * 0.08)
    high = maximum + span * 0.08

    for tick in range(6):
        y = bottom - round(tick * (bottom - top) / 5)
        value = low + tick * (high - low) / 5
        cv2.line(canvas, (left, y), (right, y), (225, 225, 225), 1)
        cv2.putText(canvas, f"{value:.3f}", (8, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 70, 70), 1)
    cv2.line(canvas, (left, top), (left, bottom), (50, 50, 50), 1)
    cv2.line(canvas, (left, bottom), (right, bottom), (50, 50, 50), 1)
    cv2.putText(canvas, "Training and validation loss", (left, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)

    colors = {"Train loss": (210, 105, 30), "Validation loss": (45, 70, 210)}
    for label, points in series.items():
        coordinates = []
        for index, value in enumerate(points):
            x = left if len(points) == 1 else left + round(index * (right - left) / (len(points) - 1))
            y = bottom - round((value - low) * (bottom - top) / max(high - low, 1e-9))
            coordinates.append((x, y))
        if len(coordinates) > 1:
            cv2.polylines(canvas, [np.asarray(coordinates, dtype=np.int32)], False, colors[label], 2, cv2.LINE_AA)
        for point in coordinates:
            cv2.circle(canvas, point, 3, colors[label], -1, cv2.LINE_AA)
    cv2.putText(canvas, "Train loss", (left, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colors["Train loss"], 2)
    cv2.putText(canvas, "Validation loss", (left + 130, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colors["Validation loss"], 2)
    _write_image(path, canvas)


def _plot_confusion_matrix(matrix: Mapping[str, int], path: Path) -> None:
    labels = (("TN", "FP"), ("FN", "TP"))
    values = ((int(matrix["TN"]), int(matrix["FP"])), (int(matrix["FN"]), int(matrix["TP"])))
    canvas = np.full((380, 520, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Held-out test confusion matrix", (70, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    for row in range(2):
        for column in range(2):
            x, y = 110 + column * 190, 80 + row * 125
            cv2.rectangle(canvas, (x, y), (x + 170, y + 105), (235, 240, 245), -1)
            cv2.rectangle(canvas, (x, y), (x + 170, y + 105), (120, 130, 140), 1)
            cv2.putText(canvas, f"{labels[row][column]}: {values[row][column]}", (x + 24, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 35, 45), 2)
    cv2.putText(canvas, "Predicted: Real / Fake", (165, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1)
    _write_image(path, canvas)


def save_training_artifacts(
    output_dir: Path,
    model_name: str,
    checkpoint_path: Path,
    history: List[Mapping[str, object]],
    split_counts: Mapping[str, int],
    test_metrics: Mapping[str, object],
    baseline_metrics: Mapping[str, object] | None = None,
    fusion_metrics: Mapping[str, object] | None = None,
    per_generator_metrics: Mapping[str, object] | None = None,
    calibration: Mapping[str, object] | None = None,
    generator_distribution: Mapping[str, object] | None = None,
) -> Path:
    """Write observed history, test metrics, a loss plot, and a confusion-matrix plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "training_history.json"
    with history_path.open("w", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2)

    if history:
        with (output_dir / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        _plot_losses(history, output_dir / "training_loss.png")

    confusion = test_metrics.get("confusion_matrix")
    if isinstance(confusion, dict) and {"TN", "FP", "FN", "TP"}.issubset(confusion):
        with (output_dir / "confusion_matrix.json").open("w", encoding="utf-8") as stream:
            json.dump(confusion, stream, indent=2)
        _plot_confusion_matrix(confusion, output_dir / "confusion_matrix.png")

    report = {
        "model": model_name,
        "dataset_size": int(sum(split_counts.values())),
        "split_counts": dict(split_counts),
        "test_metrics": dict(test_metrics),
        "checkpoint": str(checkpoint_path),
        "limitations": "Small demonstration dataset; metrics do not establish real-world generalization.",
    }
    if baseline_metrics is not None:
        report["baseline_metrics"] = dict(baseline_metrics)
    if fusion_metrics is not None:
        report["fusion_metrics"] = dict(fusion_metrics)
    if per_generator_metrics is not None:
        report["per_generator_metrics"] = dict(per_generator_metrics)
    if calibration is not None:
        report["validation_calibration"] = dict(calibration)
    if generator_distribution is not None:
        report["generator_distribution"] = dict(generator_distribution)
    report_path = output_dir / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return report_path
