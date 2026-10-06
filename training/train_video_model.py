"""DeepGuard AI - Video Deepfake Detection Model Training Pipeline.

Provides reproducible end-to-end training for video deepfake detection with:
- Video/Identity-level splitting to prevent leakage
- Trainable spatial-temporal architecture (Pretrained ResNet-18 + Bidirectional GRU + Attention)
- Video-level metric tracking (Loss, Accuracy, Precision, Recall, F1, ROC-AUC)
- Checkpoint persistence and training history recording
"""

import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import yaml
import numpy as np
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


def set_seed(seed: int = 42):
    """Ensure fully reproducible training execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str = "configs/video_training.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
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
) -> Dict[str, float]:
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
    preds = (probs >= 0.5).astype(int)

    acc = float(accuracy_score(targets, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="binary", zero_division=0)

    try:
        auc = float(roc_auc_score(targets, probs))
    except Exception:
        auc = 0.50

    return {
        "loss": float(total_loss / max(1, len(targets))),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
    }


def run_training(config_path: str = "configs/video_training.yaml"):
    """Main training orchestration."""
    config = load_config(config_path)
    set_seed(config["training"]["random_seed"])

    device = torch.device(config["training"]["device"] if torch.cuda.is_available() and config["training"]["device"] == "cuda" else "cpu")
    print(f"[INFO] Initializing video training on device: {device}")

    # Check for split files
    train_split = config["dataset"]["train_split"]
    val_split = config["dataset"]["val_split"]

    if not os.path.exists(train_split) or not os.path.exists(val_split):
        print(f"\n[ERROR] Training dataset is not available yet.")
        print(f"Required split file missing: {train_split} or {val_split}")
        print("Please place the video dataset in data/video/raw/ and generate splits.")
        return False

    train_loader, val_loader, test_loader, pos_weight_val = build_video_dataloaders(config)

    if not train_loader or len(train_loader) == 0:
        print("[ERROR] Training DataLoader is empty. Please verify data/video/splits/train.csv")
        return False

    print(f"[INFO] Dataset loaded: {len(train_loader.dataset)} train sequences, {len(val_loader.dataset) if val_loader else 0} val sequences")

    # Initialize model
    model = VideoDeepfakeDetector(
        pretrained_backbone_path=config["model"]["pretrained_spatial_weights"],
        feature_dim=config["model"]["feature_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        num_temporal_layers=config["model"]["num_temporal_layers"],
        dropout=config["model"]["dropout"],
        freeze_backbone_layers=config["model"]["freeze_backbone_layers"],
    ).to(device)

    # Loss function with optional positive class weighting
    if config["training"]["class_weighting"] and pos_weight_val != 1.0:
        pos_weight = torch.tensor([pos_weight_val], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=config["training"]["epochs"])

    best_val_f1 = -1.0
    history = []
    output_dir = Path(config["checkpoints"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nStarting Training Loop...")
    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        val_metrics = evaluate(model, val_loader, criterion, device) if val_loader else {"loss": 0.0, "accuracy": 0.0, "f1": 0.0}

        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["accuracy"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "val_auc": round(val_metrics.get("roc_auc", 0.0), 4),
        }
        history.append(entry)

        print(f"Epoch {epoch:02d}/{config['training']['epochs']} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1']:.4f}")

        # Checkpoint saving
        if val_metrics["f1"] >= best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "config": config,
            }, config["checkpoints"]["best_checkpoint"])
            print(f"  -> Saved best model checkpoint (Val F1: {best_val_f1:.4f})")

        # Save last checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": config,
        }, config["checkpoints"]["last_checkpoint"])

    # Save training history
    with open(config["checkpoints"]["history_file"], "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    with open(config["checkpoints"]["config_file"], "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\n[OK] Training completed. Best validation F1: {best_val_f1:.4f}")
    return True


if __name__ == "__main__":
    run_training()
