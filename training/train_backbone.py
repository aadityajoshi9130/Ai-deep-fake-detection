"""Reproducible Training and Fine-Tuning Pipeline for DeepGuard AI Vision Backbone.

Loads pretrained ResNet-18 ImageNet weights, trains forensic classification head and fine-tunes
upper feature layers on balanced, leakage-free splits, with early stopping,
checkpoint saving, and validation tracking.
"""

import argparse
from datetime import datetime
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet_detector import ResNet18Detector
from src.training.dataset import DeepfakeDataset
from src.training.losses import FocalLoss
from src.evaluation.metrics import ForensicMetrics
from src.evaluation.calibration import TemperatureScaler
from backend.config import settings
from training.reporting import save_training_artifacts


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _label_ids(frame: pd.DataFrame) -> np.ndarray:
    labels = frame["label"].astype(str).str.strip().str.lower()
    mapping = {
        "0": 0, "real": 0, "authentic": 0,
        "1": 1, "fake": 1, "manipulated": 1, "non-authentic": 1,
    }
    unknown = sorted(set(labels) - set(mapping))
    if unknown:
        raise ValueError(f"Unsupported image labels in split manifest: {unknown}")
    return labels.map(mapping).to_numpy(dtype=np.int64)


def _collect_logits(model, loader, device):
    logits_out, labels_out, generators_out = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits, _, _ = model(batch["image"].to(device))
            logits_out.extend(logits.view(-1).cpu().numpy().tolist())
            labels_out.extend(batch["label"].cpu().numpy().tolist())
            generators_out.extend(batch["generator"])
    return (
        np.asarray(logits_out, dtype=np.float64),
        np.asarray(labels_out, dtype=np.int64),
        np.asarray(generators_out, dtype=str),
    )


def _validation_thresholds(labels: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if len(labels) != len(scores) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Threshold calibration requires aligned validation scores for both classes")
    if not np.all(np.isfinite(scores)) or np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("Validation scores must be finite probabilities between zero and one")

    candidates = np.unique(np.concatenate(([0.0, 1.0], scores)))
    measured = [
        ForensicMetrics.calculate_metrics(labels, scores, threshold=float(candidate))
        for candidate in candidates
    ]
    best_index = max(
        range(len(candidates)),
        key=lambda index: (
            measured[index]["balanced_accuracy"],
            -abs(float(candidates[index]) - 0.5),
        ),
    )
    authentic_limit = float(np.quantile(scores[labels == 0], 0.95))
    fake_limit = float(np.quantile(scores[labels == 1], 0.05))
    if authentic_limit < fake_limit:
        real_threshold, fake_threshold = authentic_limit, fake_limit
        inconclusive_reason = None
    else:
        real_threshold, fake_threshold = 0.0, 1.0
        inconclusive_reason = (
            "Validation class score ranges overlap at the 95%/5% confidence limits; "
            "the fusion band abstains rather than inventing separated cutoffs."
        )
    return {
        "binary_threshold": float(candidates[best_index]),
        "real_threshold": real_threshold,
        "fake_threshold": fake_threshold,
        "validation_balanced_accuracy": measured[best_index]["balanced_accuracy"],
        "inconclusive_reason": inconclusive_reason,
    }


def _per_generator_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    generators: np.ndarray,
    threshold: float,
) -> Dict[str, Dict[str, Any]]:
    results = {}
    fake_generators = sorted(set(generators[labels == 1]))
    for generator in fake_generators:
        selected = (labels == 0) | ((labels == 1) & (generators == generator))
        if len(np.unique(labels[selected])) < 2:
            continue
        results[generator] = ForensicMetrics.calculate_metrics(
            labels[selected],
            scores[selected],
            threshold=threshold,
        )
    return results


def _three_way_counts(
    labels: np.ndarray,
    scores: np.ndarray,
    real_threshold: float,
    fake_threshold: float,
) -> Dict[str, int]:
    counts = {
        "true_positive": 0,
        "false_positive": 0,
        "true_negative": 0,
        "false_negative": 0,
        "inconclusive_real": 0,
        "inconclusive_fake": 0,
    }
    for label, score in zip(labels, scores):
        if score <= real_threshold:
            key = "true_negative" if label == 0 else "false_negative"
        elif score >= fake_threshold:
            key = "false_positive" if label == 0 else "true_positive"
        else:
            key = "inconclusive_real" if label == 0 else "inconclusive_fake"
        counts[key] += 1
    return counts


def _collect_fusion_scores(frame: pd.DataFrame, model, temperature: float, device):
    from ml.frequency.inference import FrequencyDetector
    from ml.fusion.fusion import TriViewFusionEngine
    from ml.spatial.inference import SpatialDetector
    from preprocessing.face import FaceDetector
    from preprocessing.image import ImagePreprocessor

    face_detector = FaceDetector(target_size=(224, 224))
    spatial_detector = SpatialDetector(device=str(device))
    spatial_detector.backbone = model.to(spatial_detector.device)
    spatial_detector.temperature = temperature
    spatial_detector.backbone.eval()
    frequency_detector = FrequencyDetector()
    fusion_engine = TriViewFusionEngine(
        image_weights={
            "spatial": settings.IMAGE_SPATIAL_WEIGHT,
            "frequency": settings.IMAGE_FREQUENCY_WEIGHT,
        },
        fake_threshold=settings.IMAGE_FAKE_THRESHOLD,
        real_threshold=settings.IMAGE_AUTHENTIC_THRESHOLD,
    )
    scores = []
    for filepath in frame["filepath"].astype(str):
        image_rgb = ImagePreprocessor.load_image_rgb(str(PROJECT_ROOT / filepath))
        faces = face_detector.detect_faces(image_rgb)
        if not faces:
            scores.append(None)
            continue
        face_crop = faces[0].aligned_crop
        spatial = spatial_detector.analyze_crop(face_crop, model_input=image_rgb)
        frequency = frequency_detector.analyze_crop(face_crop, full_frame=image_rgb)
        fused = fusion_engine.fuse(
            spatial_score=spatial.spatial_score,
            frequency_score=frequency.frequency_score,
            is_video=False,
        )
        scores.append(fused.composite_score)
    return scores


def _evaluate_fusion(
    labels: np.ndarray,
    generators: np.ndarray,
    scores: list,
    calibration: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    available = np.asarray([score is not None for score in scores], dtype=bool)
    if not np.any(available):
        raise ValueError("Fusion evaluation found no usable face scores")
    score_array = np.asarray([score for score in scores if score is not None], dtype=np.float64)
    label_array = labels[available]
    generator_array = generators[available]
    thresholds = calibration or _validation_thresholds(label_array, score_array)
    binary_metrics = ForensicMetrics.calculate_metrics(
        label_array,
        score_array,
        threshold=thresholds["binary_threshold"],
    )
    return {
        "metrics": binary_metrics,
        "per_generator_metrics": _per_generator_metrics(
            label_array,
            score_array,
            generator_array,
            thresholds["binary_threshold"],
        ),
        "three_way_counts": _three_way_counts(
            label_array,
            score_array,
            thresholds["real_threshold"],
            thresholds["fake_threshold"],
        ),
        "coverage": int(np.sum(available)),
        "unavailable": int(len(available) - np.sum(available)),
        "thresholds": thresholds,
    }


def train_model(
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    device_str: str = "cpu",
    checkpoint_dir: Optional[str] = None,
    split_dir: Optional[str] = None,
    seed: int = 42,
    baseline_checkpoint: Optional[str] = "checkpoints/resnet18_calibrated.pth",
    init_checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    set_seed(seed)
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if checkpoint_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = PROJECT_ROOT / "checkpoints" / "demo_image" / f"run_{timestamp}"
    else:
        checkpoint_path = Path(checkpoint_dir)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
    if checkpoint_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing checkpoint directory: {checkpoint_path}")

    # 1. Load splits
    splits_dir = Path(split_dir) if split_dir else PROJECT_ROOT / "data" / "demo" / "metadata"
    if not splits_dir.is_absolute():
        splits_dir = PROJECT_ROOT / splits_dir
    split_names = {
        "train": "image_train.csv",
        "val": "image_val.csv",
        "test": "image_test.csv",
    }
    if not all((splits_dir / name).is_file() for name in split_names.values()):
        raise FileNotFoundError(
            f"Demo image splits are incomplete in {splits_dir}. "
            "Run scripts/prepare_image_generator_splits.py after acquiring authorized data."
        )
    df_train = pd.read_csv(splits_dir / split_names["train"])
    df_val = pd.read_csv(splits_dir / split_names["val"])
    df_test = pd.read_csv(splits_dir / split_names["test"])
    if any(frame.empty for frame in (df_train, df_val, df_test)):
        raise ValueError("Image train, validation, and test splits must all contain samples")
    required_split_columns = {
        "filepath", "label", "generator", "identity_id", "original_id", "sha256",
        "license", "license_url", "license_verified", "permitted_use",
    }
    for frame in (df_train, df_val, df_test):
        missing_columns = required_split_columns - set(frame.columns)
        if missing_columns:
            raise ValueError(f"Image split is missing required provenance fields: {sorted(missing_columns)}")
        labels = _label_ids(frame)
        if set(labels) != {0, 1}:
            raise ValueError("Each image split must contain authentic and manipulated samples")
        if not frame["license_verified"].astype(str).str.lower().isin({"true", "yes", "1"}).all():
            raise ValueError("Training splits cannot include samples with unverified licenses")
        if not frame["permitted_use"].astype(str).str.lower().eq("training_and_evaluation").all():
            raise ValueError("Training splits require explicit training and evaluation permission")
        missing = [
            path for path in frame["filepath"].astype(str)
            if not (PROJECT_ROOT / path).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Image split references missing media: {missing[0]}")
    frames = (df_train, df_val, df_test)
    for column, description in (
        ("identity_id", "identity"),
        ("original_id", "original image"),
        ("sha256", "duplicate media"),
    ):
        grouped_values = [set(frame[column].astype(str)) for frame in frames]
        if any(
            grouped_values[first] & grouped_values[second]
            for first in range(3)
            for second in range(first + 1, 3)
        ):
            raise ValueError(f"{description.title()} leakage detected across image splits")

    labels_by_split = [_label_ids(frame) for frame in frames]
    fake_generators = [
        set(frame.loc[labels == 1, "generator"].astype(str))
        for frame, labels in zip(frames, labels_by_split)
    ]
    held_out_generators = fake_generators[2] - fake_generators[0] - fake_generators[1]
    if not held_out_generators:
        raise ValueError("Test split must contain at least one generator absent from train and validation")
    if len(fake_generators[0]) < 2:
        raise ValueError("Training split must contain samples from at least two fake generators")
    split_report_path = splits_dir / "image_split_report.json"
    if not split_report_path.is_file():
        raise FileNotFoundError(
            f"Generator-isolated split report not found: {split_report_path}. "
            "Use scripts/prepare_image_generator_splits.py."
        )
    split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    reported_holdout = split_report.get("held_out_generator")
    if reported_holdout not in held_out_generators:
        raise ValueError("Split report does not match the held-out test generator in the manifests")

    # Data augmentations for training
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.06, hue=0.01),
    ])

    train_ds = DeepfakeDataset(df_train, image_dir=str(PROJECT_ROOT), transform=train_transform, is_training=True)
    val_ds = DeepfakeDataset(df_val, image_dir=str(PROJECT_ROOT), is_training=False)
    test_ds = DeepfakeDataset(df_test, image_dir=str(PROJECT_ROOT), is_training=False)

    train_labels = labels_by_split[0]
    class_counts = np.bincount(train_labels, minlength=2)
    if np.any(class_counts == 0):
        raise ValueError("Training split must contain both classes for balanced sampling")
    sample_weights = torch.as_tensor(
        [1.0 / class_counts[label] for label in train_labels],
        dtype=torch.double,
    )
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    baseline_path = Path(baseline_checkpoint) if baseline_checkpoint else None
    if baseline_path is not None and not baseline_path.is_absolute():
        baseline_path = PROJECT_ROOT / baseline_path
    if baseline_path is None or not baseline_path.is_file():
        raise FileNotFoundError(f"Original checkpoint not found: {baseline_path}")
    baseline_data = torch.load(str(baseline_path), map_location=device, weights_only=False)
    baseline_state = baseline_data.get("model_state_dict", baseline_data)
    if not isinstance(baseline_state, dict):
        raise ValueError(f"Original checkpoint has no model state dictionary: {baseline_path}")

    init_path = Path(init_checkpoint) if init_checkpoint else baseline_path
    if not init_path.is_absolute():
        init_path = PROJECT_ROOT / init_path
    if not init_path.is_file():
        raise FileNotFoundError(f"Transfer-learning checkpoint not found: {init_path}")
    init_data = baseline_data if init_path == baseline_path else torch.load(
        str(init_path), map_location=device, weights_only=False
    )
    init_state = init_data.get("model_state_dict", init_data)

    # 2. Continue fine-tuning from the preserved detector into a separate run directory.
    model = ResNet18Detector(pretrained=False, embedding_dim=128, num_classes=1, dropout_rate=0.3)
    model.load_state_dict(init_state, strict=True)
    model = model.to(device)

    # Freeze lower conv layers (conv1, layer1, layer2) to retain universal edge/texture filters,
    # fine-tune layer3, layer4 and train head
    for name, param in model.named_parameters():
        if "layer3" in name or "layer4" in name or "fc_embed" in name or "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    criterion = FocalLoss(alpha=0.5, gamma=2.0)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    checkpoint_path.mkdir(parents=True, exist_ok=False)

    best_val_loss = float("inf")
    best_epoch = 0
    patience = 5
    patience_counter = 0
    history = []

    print(f"Beginning training across {epochs} epochs on {device}...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits, _, _ = model(images)
            loss = criterion(logits.view(-1), labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss /= len(train_ds)

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)

                logits, _, _ = model(images)
                loss = criterion(logits.view(-1), labels)
                val_loss += loss.item() * images.size(0)

                probs = torch.sigmoid(logits.view(-1)).cpu().numpy()
                val_preds.extend(probs)
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_ds)
        val_metrics = ForensicMetrics.calculate_metrics(np.array(val_targets), np.array(val_preds), threshold=0.5)
        history.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 6),
            "val_loss": round(float(val_loss), 6),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
        })

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f} | "
            f"Val AUC: {val_metrics['roc_auc']}"
        )

        # Save checkpoint if best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_file = checkpoint_path / "best_model.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_metrics": val_metrics,
            }, str(best_model_file))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}. Best epoch was {best_epoch}.")
                break

    # 3. Restore the best validation checkpoint before calibration or test evaluation.
    print(f"\nLoading best checkpoint from epoch {best_epoch}...")
    checkpoint = torch.load(
        str(checkpoint_path / "best_model.pth"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    # Calibration and decision bands are fitted only on the validation split.
    val_logits, val_targets, val_generators = _collect_logits(model, val_loader, device)
    scaler = TemperatureScaler()
    optimal_t = scaler.calibrate(
        torch.from_numpy(val_logits).float(),
        torch.from_numpy(val_targets).float(),
    )
    val_probabilities = torch.sigmoid(torch.from_numpy(val_logits).float() / optimal_t).numpy()
    classifier_calibration = _validation_thresholds(val_targets, val_probabilities)
    val_fusion_scores = _collect_fusion_scores(df_val, model, optimal_t, device)
    fusion_calibration = _evaluate_fusion(
        val_targets,
        val_generators,
        val_fusion_scores,
    )["thresholds"]
    fusion_weights = {
        "spatial": settings.IMAGE_SPATIAL_WEIGHT,
        "frequency": settings.IMAGE_FREQUENCY_WEIGHT,
    }

    # Evaluate the experimental checkpoint on test only after all choices are frozen.
    test_logits, test_targets, test_generators = _collect_logits(model, test_loader, device)
    test_probabilities = torch.sigmoid(torch.from_numpy(test_logits).float() / optimal_t).numpy()
    test_metrics = ForensicMetrics.calculate_metrics(
        test_targets,
        test_probabilities,
        threshold=classifier_calibration["binary_threshold"],
    )
    test_fusion_scores = _collect_fusion_scores(df_test, model, optimal_t, device)
    test_fusion = _evaluate_fusion(
        test_targets,
        test_generators,
        test_fusion_scores,
        calibration=fusion_calibration,
    )
    per_generator_metrics = _per_generator_metrics(
        test_targets,
        test_probabilities,
        test_generators,
        classifier_calibration["binary_threshold"],
    )
    for generator, metrics in per_generator_metrics.items():
        metrics["fusion"] = test_fusion["per_generator_metrics"].get(generator)

    # The original checkpoint is evaluated on the same held-out split with its own
    # temperature and decision thresholds fitted from validation only.
    baseline_model = ResNet18Detector(
        pretrained=False,
        embedding_dim=128,
        num_classes=1,
        dropout_rate=0.3,
    ).to(device)
    baseline_model.load_state_dict(baseline_state, strict=True)
    baseline_val_logits, baseline_val_targets, baseline_val_generators = _collect_logits(
        baseline_model, val_loader, device
    )
    if not np.array_equal(baseline_val_targets, val_targets):
        raise ValueError("Baseline and experimental validation labels are misaligned")
    baseline_scaler = TemperatureScaler()
    baseline_temperature = baseline_scaler.calibrate(
        torch.from_numpy(baseline_val_logits).float(),
        torch.from_numpy(baseline_val_targets).float(),
    )
    baseline_val_probabilities = torch.sigmoid(
        torch.from_numpy(baseline_val_logits).float() / baseline_temperature
    ).numpy()
    baseline_classifier_calibration = _validation_thresholds(
        baseline_val_targets,
        baseline_val_probabilities,
    )
    baseline_val_fusion_scores = _collect_fusion_scores(
        df_val, baseline_model, baseline_temperature, device
    )
    baseline_fusion_calibration = _evaluate_fusion(
        baseline_val_targets,
        baseline_val_generators,
        baseline_val_fusion_scores,
    )["thresholds"]

    baseline_test_logits, baseline_test_targets, baseline_test_generators = _collect_logits(
        baseline_model, test_loader, device
    )
    if not np.array_equal(baseline_test_targets, test_targets):
        raise ValueError("Baseline and experimental test labels are misaligned")
    baseline_test_probabilities = torch.sigmoid(
        torch.from_numpy(baseline_test_logits).float() / baseline_temperature
    ).numpy()
    baseline_test_metrics = ForensicMetrics.calculate_metrics(
        baseline_test_targets,
        baseline_test_probabilities,
        threshold=baseline_classifier_calibration["binary_threshold"],
    )
    baseline_test_fusion_scores = _collect_fusion_scores(
        df_test, baseline_model, baseline_temperature, device
    )
    baseline_test_fusion = _evaluate_fusion(
        baseline_test_targets,
        baseline_test_generators,
        baseline_test_fusion_scores,
        calibration=baseline_fusion_calibration,
    )
    for generator, metrics in per_generator_metrics.items():
        metrics["original_checkpoint"] = _per_generator_metrics(
            baseline_test_targets,
            baseline_test_probabilities,
            baseline_test_generators,
            baseline_classifier_calibration["binary_threshold"],
        ).get(generator)
        metrics["original_fusion"] = baseline_test_fusion["per_generator_metrics"].get(generator)

    calibration_metadata = {
        "experimental_classifier": {
            "temperature": optimal_t,
            **classifier_calibration,
        },
        "experimental_fusion": {
            **fusion_calibration,
            "weights": fusion_weights,
            "validation_coverage": int(sum(score is not None for score in val_fusion_scores)),
            "validation_unavailable": int(sum(score is None for score in val_fusion_scores)),
        },
        "original_classifier": {
            "temperature": baseline_temperature,
            **baseline_classifier_calibration,
        },
        "original_fusion": {
            **baseline_fusion_calibration,
            "weights": fusion_weights,
            "validation_coverage": int(sum(score is not None for score in baseline_val_fusion_scores)),
            "validation_unavailable": int(sum(score is None for score in baseline_val_fusion_scores)),
        },
        "selection_split": "validation",
    }

    experimental_checkpoint_file = checkpoint_path / "experimental_resnet18.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "temperature": optimal_t,
        "best_epoch": best_epoch,
        "validation_calibration": calibration_metadata["experimental_classifier"],
        "fusion_calibration": calibration_metadata["experimental_fusion"],
        "held_out_generator": reported_holdout,
        "source_checkpoint": str(baseline_path),
        "test_metrics": test_metrics,
        "test_fusion_metrics": test_fusion,
    }, str(experimental_checkpoint_file))

    print("\nHeld-out generator test metrics (experimental classifier):")
    print(json.dumps(test_metrics, indent=2))
    print("\nHeld-out generator test metrics (experimental fusion):")
    print(json.dumps(test_fusion, indent=2))
    split_counts = {
        "train": len(df_train),
        "validation": len(df_val),
        "test": len(df_test),
    }
    report_file = save_training_artifacts(
        output_dir=checkpoint_path,
        model_name="Experimental ResNet18Detector",
        checkpoint_path=experimental_checkpoint_file,
        history=history,
        split_counts=split_counts,
        test_metrics=test_metrics,
        baseline_metrics={
            "classifier": baseline_test_metrics,
            "fusion": baseline_test_fusion,
        },
        fusion_metrics=test_fusion,
        per_generator_metrics=per_generator_metrics,
        calibration=calibration_metadata,
        generator_distribution=split_report["generator_distribution"],
    )
    print(f"Evaluation report saved to {report_file}")

    return {
        "model": model,
        "optimal_temperature": optimal_t,
        "test_metrics": test_metrics,
        "fusion_test_metrics": test_fusion,
        "baseline_test_metrics": baseline_test_metrics,
        "per_generator_metrics": per_generator_metrics,
        "evaluation_report": str(report_file),
        "checkpoint": str(experimental_checkpoint_file),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the DeepGuard image detector on demo splits.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--baseline-checkpoint", default="checkpoints/resnet18_calibrated.pth")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        device_str=args.device,
        split_dir=args.splits_dir,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        baseline_checkpoint=args.baseline_checkpoint,
        init_checkpoint=args.init_checkpoint,
    )
