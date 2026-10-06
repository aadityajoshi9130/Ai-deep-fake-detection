"""Reproducible Training and Fine-Tuning Pipeline for DeepGuard AI Vision Backbone.

Loads pretrained ResNet-18 ImageNet weights, trains forensic classification head and fine-tunes
upper feature layers on balanced, leakage-free splits, with early stopping,
checkpoint saving, and validation tracking.
"""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet_detector import ResNet18Detector
from src.training.dataset import DeepfakeDataset
from src.training.losses import FocalLoss
from src.evaluation.metrics import ForensicMetrics
from src.evaluation.calibration import TemperatureScaler


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    device_str: str = "cpu",
    checkpoint_dir: str = "checkpoints",
) -> Dict[str, any]:
    set_seed(42)
    device = torch.device(device_str)
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    # 1. Load splits
    splits_dir = PROJECT_ROOT / "data" / "splits"
    df_train = pd.read_csv(splits_dir / "train.csv")
    df_val = pd.read_csv(splits_dir / "val.csv")
    df_test = pd.read_csv(splits_dir / "test.csv")

    # Data augmentations for training
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
    ])

    train_ds = DeepfakeDataset(df_train, image_dir=str(PROJECT_ROOT), transform=train_transform, is_training=True)
    val_ds = DeepfakeDataset(df_val, image_dir=str(PROJECT_ROOT), is_training=False)
    test_ds = DeepfakeDataset(df_test, image_dir=str(PROJECT_ROOT), is_training=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 2. Instantiate pretrained ResNet-18 detector
    print("Loading pretrained ResNet-18 Vision Backbone...")
    model = ResNet18Detector(pretrained=True, embedding_dim=128, num_classes=1, dropout_rate=0.3)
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

    best_val_loss = float("inf")
    best_val_f1 = 0.0
    best_epoch = 0
    patience = 5
    patience_counter = 0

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
            best_val_f1 = val_metrics["f1"]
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

    # 3. Load best model checkpoint for evaluation and calibration
    print(f"\nLoading best checkpoint from epoch {best_epoch} for test evaluation...")
    checkpoint = torch.load(str(checkpoint_path / "best_model.pth"), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 4. Temperature scaling calibration on Validation Split
    print("Fitting Temperature Scaling calibration on validation split...")
    val_logits_list, val_labels_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            logits, _, _ = model(images)
            val_logits_list.append(logits.view(-1).cpu())
            val_labels_list.append(labels.cpu())

    val_logits_tensor = torch.cat(val_logits_list)
    val_labels_tensor = torch.cat(val_labels_list)

    scaler = TemperatureScaler()
    optimal_t = scaler.calibrate(val_logits_tensor, val_labels_tensor)
    print(f"Optimal Temperature Parameter T = {optimal_t:.4f}")

    # Save calibrated temperature with checkpoint
    calibrated_checkpoint_file = checkpoint_path / "resnet18_calibrated.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "temperature": optimal_t,
        "best_epoch": best_epoch,
    }, str(calibrated_checkpoint_file))

    # 5. Final Evaluation on Held-Out Test Split
    print("\n==================================================")
    print("HELD-OUT TEST SET EVALUATION (Strictly Unseen Data)")
    print("==================================================")
    test_preds, test_calibrated_preds, test_targets = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            logits, _, _ = model(images)
            raw_probs = torch.sigmoid(logits.view(-1)).cpu().numpy()
            calibrated_logits = logits.view(-1) / optimal_t
            cal_probs = torch.sigmoid(calibrated_logits).cpu().numpy()

            test_preds.extend(raw_probs)
            test_calibrated_preds.extend(cal_probs)
            test_targets.extend(labels.cpu().numpy())

    test_targets_arr = np.array(test_targets)
    test_preds_arr = np.array(test_preds)
    test_cal_preds_arr = np.array(test_calibrated_preds)

    test_metrics = ForensicMetrics.calculate_metrics(test_targets_arr, test_cal_preds_arr, threshold=0.5)

    print(f"Test Accuracy:           {test_metrics['accuracy']:.4f}")
    print(f"Test Balanced Accuracy:  {test_metrics['balanced_accuracy']:.4f}")
    print(f"Test Precision:          {test_metrics['precision']:.4f}")
    print(f"Test Recall:             {test_metrics['recall']:.4f}")
    print(f"Test F1 Score:           {test_metrics['f1']:.4f}")
    print(f"Test ROC-AUC:            {test_metrics['roc_auc']}")
    print(f"Test ECE:                {test_metrics['expected_calibration_error']:.4f}")
    print(f"Confusion Matrix:        {test_metrics['confusion_matrix']}")
    print(f"False Positive Rate:     {test_metrics['false_positive_rate']:.4f}")
    print(f"False Negative Rate:     {test_metrics['false_negative_rate']:.4f}")

    # Save metrics report JSON
    report_file = checkpoint_path / "evaluation_report.json"
    import json
    with open(report_file, "w") as f:
        json.dump({
            "model": "ResNet18Detector",
            "weights": "Pretrained ImageNet + Fine-tuned Forensic Head",
            "temperature_T": optimal_t,
            "best_epoch": best_epoch,
            "test_metrics": test_metrics,
        }, f, indent=2)
    print(f"Evaluation report saved to {report_file}")

    return {
        "model": model,
        "optimal_temperature": optimal_t,
        "test_metrics": test_metrics,
    }


if __name__ == "__main__":
    train_model(epochs=12, batch_size=16)
