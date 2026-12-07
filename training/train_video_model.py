"""DeepGuard AI - Video Deepfake Detection Model Training Pipeline.

Provides reproducible end-to-end training for video deepfake detection with:
- Video/Identity-level splitting to prevent leakage
- Trainable spatial-temporal architecture (Pretrained ResNet-18 + Bidirectional GRU + Attention)
- Video-level metric tracking (Loss, Accuracy, Precision, Recall, F1, ROC-AUC)
- Checkpoint persistence and training history recording
"""

import argparse
import json
import os
import random
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.video_detector import VideoDeepfakeDetector
from src.data.video_dataset import build_video_dataloaders
from training.reporting import save_training_artifacts


def set_seed(seed: int = 42):
    """Ensure fully reproducible training execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str = "configs/video_training.yaml") -> dict:
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = PROJECT_ROOT / config_file
    with config_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    criterion,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for one epoch and return average loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        sequences = batch["sequence"].to(device)  # [B, T, C, H, W]
        labels = batch["label"].to(device).unsqueeze(1)  # [B, 1]

        optimizer.zero_grad()
        logits, probs, _ = model(sequences)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        preds = (probs >= 0.5).float()
        correct += int((preds == labels).sum().item())
        total += len(labels)

    return total_loss / max(1, total), correct / max(1, total)


def evaluate(
    model: nn.Module,
    dataloader,
    criterion,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate model and calculate video-level performance metrics."""
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            sequences = batch["sequence"].to(device)
            labels = batch["label"].to(device).unsqueeze(1)

            logits, probs, _ = model(sequences)
            loss = criterion(logits, labels)

            total_loss += loss.item() * len(labels)
            all_targets.extend(labels.cpu().numpy().flatten())
            all_probs.extend(probs.cpu().numpy().flatten())

    targets = np.array(all_targets)
    probs = np.array(all_probs)
    if not len(targets):
        raise ValueError("Evaluation split contains no videos")
    preds = (probs >= 0.5).astype(int)

    acc = float(accuracy_score(targets, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="binary", zero_division=0)

    auc = float(roc_auc_score(targets, probs)) if len(np.unique(targets)) > 1 else None
    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()

    return {
        "loss": float(total_loss / max(1, len(targets))),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": auc,
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
    }


def _binary_labels(frame: pd.DataFrame) -> List[int]:
    mapping = {
        "0": 0, "real": 0, "authentic": 0,
        "1": 1, "fake": 1, "manipulated": 1, "synthetic": 1,
    }
    labels = []
    for value in frame["label"].tolist():
        normalized = str(value).strip().lower()
        if normalized not in mapping:
            raise ValueError(f"Unsupported source label in video split: {value!r}")
        labels.append(mapping[normalized])
    return labels


def run_training(
    config_path: str = "configs/video_training.yaml",
    split_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Main training orchestration."""
    config = load_config(config_path)
    if config["training"]["epochs"] < 1:
        raise ValueError("Video training epochs must be at least 1")
    if config["training"]["batch_size"] < 1:
        raise ValueError("Video training batch_size must be at least 1")
    set_seed(config["training"]["random_seed"])

    configured_device = config["training"]["device"]
    if configured_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(configured_device)
    print(f"[INFO] Initializing video training on device: {device}")

    splits_root = Path(split_dir) if split_dir else PROJECT_ROOT / "data" / "demo" / "metadata"
    if not splits_root.is_absolute():
        splits_root = PROJECT_ROOT / splits_root
    runtime_config = deepcopy(config)
    split_paths = {
        "train_split": splits_root / "video_train.csv",
        "val_split": splits_root / "video_val.csv",
        "test_split": splits_root / "video_test.csv",
    }
    missing = [str(path) for path in split_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Demo video splits are incomplete: {missing}. "
            "Run scripts/prepare_demo_splits.py after acquiring the licensed demo data."
        )

    frames = {name: pd.read_csv(path) for name, path in split_paths.items()}
    for name, frame in frames.items():
        if frame.empty or not {"video_path", "label"}.issubset(frame.columns):
            raise ValueError(f"Video {name} split must contain video_path and label rows")
        labels = _binary_labels(frame)
        if set(labels) != {0, 1}:
            raise ValueError(f"Video {name} split must contain both source-provided classes")
        group_column = "identity_id" if "identity_id" in frame.columns else "group_id"
        if group_column not in frame.columns:
            raise ValueError(f"Video {name} split must include identity_id or group_id")
        frames[name]["_group_id"] = frame[group_column].astype(str)
        for media_path_value in frame["video_path"].astype(str):
            media_path = Path(media_path_value)
            if not media_path.is_absolute():
                media_path = PROJECT_ROOT / media_path
            if not media_path.is_file():
                raise FileNotFoundError(f"Video split references missing media: {media_path}")
    groups = [set(frame["_group_id"]) for frame in frames.values()]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Identity/source leakage detected across video train, validation, and test splits")

    for key, path in split_paths.items():
        runtime_config["dataset"][key] = str(path)
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = PROJECT_ROOT / "models" / "video" / "demo" / f"run_{timestamp}"
    else:
        run_dir = Path(output_dir)
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing video training run: {run_dir}")
    best_checkpoint = run_dir / "best_model.pt"
    last_checkpoint = run_dir / "last_model.pt"
    runtime_config["checkpoints"]["output_dir"] = str(run_dir)
    runtime_config["checkpoints"]["best_checkpoint"] = str(best_checkpoint)
    runtime_config["checkpoints"]["last_checkpoint"] = str(last_checkpoint)
    runtime_config["checkpoints"]["history_file"] = str(run_dir / "training_history.json")
    runtime_config["checkpoints"]["config_file"] = str(run_dir / "config.json")

    train_loader, val_loader, test_loader, pos_weight_val = build_video_dataloaders(runtime_config)
    if not train_loader or not val_loader or not test_loader:
        raise ValueError("Video train, validation, and test data loaders must all be available")
    if not len(train_loader.dataset) or not len(val_loader.dataset) or not len(test_loader.dataset):
        raise ValueError("Video train, validation, and test splits must all be non-empty")
    print(f"[INFO] Dataset loaded: {len(train_loader.dataset)} train, {len(val_loader.dataset)} validation, {len(test_loader.dataset)} test videos")

    # Initialize model
    model = VideoDeepfakeDetector(
        pretrained_backbone_path=str(PROJECT_ROOT / config["model"]["pretrained_spatial_weights"]),
        feature_dim=runtime_config["model"]["feature_dim"],
        hidden_dim=runtime_config["model"]["hidden_dim"],
        num_temporal_layers=runtime_config["model"]["num_temporal_layers"],
        dropout=runtime_config["model"]["dropout"],
        freeze_backbone_layers=runtime_config["model"]["freeze_backbone_layers"],
    ).to(device)

    # Loss function with optional positive class weighting
    if runtime_config["training"]["class_weighting"] and pos_weight_val != 1.0:
        pos_weight = torch.tensor([pos_weight_val], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=runtime_config["training"]["learning_rate"],
        weight_decay=runtime_config["training"]["weight_decay"],
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=runtime_config["training"]["epochs"])

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    history = []
    patience = int(runtime_config["training"].get("early_stopping_patience", 4))
    min_delta = float(runtime_config["training"].get("min_delta", 0.0))
    if patience < 1 or not 0 <= min_delta <= 1:
        raise ValueError("Early-stopping patience must be positive and min_delta must be between 0 and 1")
    epochs_without_improvement = 0
    run_dir.mkdir(parents=True, exist_ok=False)

    print("\nStarting Training Loop...")
    for epoch in range(1, runtime_config["training"]["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        val_metrics = evaluate(model, val_loader, criterion, device)

        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["accuracy"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "val_auc": round(val_metrics["roc_auc"], 4) if val_metrics["roc_auc"] is not None else None,
        }
        history.append(entry)

        print(f"Epoch {epoch:02d}/{runtime_config['training']['epochs']} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1']:.4f}")

        improved = (
            val_metrics["f1"] > best_val_f1 + min_delta
            or (
                abs(val_metrics["f1"] - best_val_f1) <= min_delta
                and val_metrics["loss"] < best_val_loss
            )
        )
        if improved:
            best_val_f1 = val_metrics["f1"]
            best_val_loss = val_metrics["loss"]
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "config": runtime_config,
            }, best_checkpoint)
            print(f"  -> Saved best model checkpoint (Val F1: {best_val_f1:.4f})")
        else:
            epochs_without_improvement += 1

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": runtime_config,
        }, last_checkpoint)

        if epochs_without_improvement >= patience:
            print(f"[INFO] Early stopping after {patience} epochs without validation improvement")
            break

    if not best_checkpoint.is_file():
        raise RuntimeError("Training completed without producing a best checkpoint")
    checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    test_metrics = evaluate(model, test_loader, criterion, device)

    with open(runtime_config["checkpoints"]["history_file"], "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(runtime_config["checkpoints"]["config_file"], "w", encoding="utf-8") as f:
        json.dump(runtime_config, f, indent=2)
    report_file = save_training_artifacts(
        output_dir=run_dir,
        model_name="ResNet18_TemporalGRU",
        checkpoint_path=best_checkpoint,
        history=history,
        split_counts={
            "train": len(train_loader.dataset),
            "validation": len(val_loader.dataset),
            "test": len(test_loader.dataset),
        },
        test_metrics=test_metrics,
    )

    print(f"\n[OK] Training completed. Best validation F1: {best_val_f1:.4f}")
    return {
        "best_checkpoint": str(best_checkpoint),
        "evaluation_report": str(report_file),
        "test_metrics": test_metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the DeepGuard video detector on demo splits.")
    parser.add_argument("--config", default="configs/video_training.yaml")
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    result = run_training(
        config_path=args.config,
        split_dir=args.splits_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))
