"""PyTorch Dataset and DataLoader for Video Deepfake Detection.

Features:
- Video/Identity-level splitting to prevent frame leakage
- Temporal sequence extraction: [B, T, C, H, W]
- Consistent sequence-level augmentation that preserves inter-frame motion
- Face alignment and tracking across frames
- Class imbalance weighting
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from preprocessing.video import VideoPreprocessor
from preprocessing.face import FaceDetector
from preprocessing.frames import FrameUtils


class VideoSequenceDataset(Dataset):
    """PyTorch Dataset extracting face sequences [T, C, H, W] from videos."""

    def __init__(
        self,
        csv_path: str,
        sequence_length: int = 12,
        frame_size: Tuple[int, int] = (224, 224),
        augment: bool = False,
        target_fps: float = 15.0,
    ):
        self.csv_path = csv_path
        self.sequence_length = sequence_length
        self.frame_size = frame_size
        self.augment = augment
        self.target_fps = target_fps

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Split CSV not found: {csv_path}")

        self.df = pd.read_csv(csv_path)
        required_cols = {"video_path", "label"}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(f"CSV must contain columns {required_cols}. Found: {list(self.df.columns)}")

        self.face_detector = FaceDetector(target_size=frame_size)

    def __len__(self) -> int:
        return len(self.df)

    def _augment_sequence(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """Apply consistent spatial transforms across the temporal sequence to preserve motion."""
        # 1. Consistent horizontal flip
        flip = (np.random.rand() > 0.5)
        # 2. Consistent mild brightness/contrast jitter
        alpha = float(np.random.uniform(0.85, 1.15))
        beta = float(np.random.uniform(-15, 15))

        augmented = []
        for f in frames:
            img = f.copy()
            if flip:
                img = cv2.flip(img, 1)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
            augmented.append(img)
        return augmented

    def _extract_face_sequence(self, video_path: str) -> np.ndarray:
        """Extract a sequence of T face crops from video."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video referenced by split manifest is missing: {video_path}")

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Video has no decodable frames: {video_path}")

        # Sample a consecutive block of frames from the middle 50% of the video
        max_start = max(0, total_frames - self.sequence_length)
        start_idx = int(max_start * 0.3) if not self.augment else int(np.random.randint(0, max_start + 1))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        raw_frames = []
        for _ in range(self.sequence_length):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            raw_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if not raw_frames:
            raise ValueError(f"Video has no decodable frames: {video_path}")

        # Handle short videos by repeating last frame
        while len(raw_frames) < self.sequence_length:
            raw_frames.append(raw_frames[-1])

        # Extract aligned face crops
        face_crops = []
        for f in raw_frames:
            face_res = self.face_detector.get_primary_face(f)
            face_crops.append(face_res.aligned_crop)

        # Apply sequence-consistent augmentation
        if self.augment:
            face_crops = self._augment_sequence(face_crops)

        # Convert to normalized float tensors [T, C, H, W]
        tensors = [FrameUtils.to_normalized_tensor(crop, target_size=self.frame_size).squeeze(0) for crop in face_crops]
        return torch.stack(tensors, dim=0)  # Shape: [T, 3, H, W]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        video_path = str(row["video_path"])
        label_value = row["label"]
        if isinstance(label_value, str):
            normalized = label_value.strip().lower()
            if normalized in {"real", "authentic", "0"}:
                label = 0.0
            elif normalized in {"fake", "manipulated", "synthetic", "1"}:
                label = 1.0
            else:
                raise ValueError(f"Unsupported source label {label_value!r} in {self.csv_path}")
        else:
            label = float(label_value)
        if label not in {0.0, 1.0}:
            raise ValueError(f"Video label must be binary, got {label!r} in {self.csv_path}")

        seq_tensor = self._extract_face_sequence(video_path)
        return {
            "sequence": seq_tensor,  # [T, 3, H, W]
            "label": torch.tensor(label, dtype=torch.float32),
            "video_path": video_path,
        }


def build_video_dataloaders(
    config: dict,
) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader], float]:
    """Create train, val, and test DataLoaders from split files if available."""
    train_csv = config["dataset"]["train_split"]
    val_csv = config["dataset"]["val_split"]
    test_csv = config["dataset"]["test_split"]

    seq_len = config["preprocessing"]["sequence_length"]
    frame_size = tuple(config["preprocessing"]["frame_size"])
    batch_size = config["training"]["batch_size"]

    train_loader = None
    val_loader = None
    test_loader = None
    pos_weight = 1.0

    if os.path.exists(train_csv):
        train_ds = VideoSequenceDataset(
            csv_path=train_csv,
            sequence_length=seq_len,
            frame_size=frame_size,
            augment=config["augmentation"]["enabled"],
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

        # Calculate class weights for loss
        labels = train_ds.df["label"].values
        n_pos = float(np.sum(labels == 1))
        n_neg = float(np.sum(labels == 0))
        if n_pos > 0 and n_neg > 0:
            pos_weight = n_neg / n_pos

    if os.path.exists(val_csv):
        val_ds = VideoSequenceDataset(
            csv_path=val_csv,
            sequence_length=seq_len,
            frame_size=frame_size,
            augment=False,
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if os.path.exists(test_csv):
        test_ds = VideoSequenceDataset(
            csv_path=test_csv,
            sequence_length=seq_len,
            frame_size=frame_size,
            augment=False,
        )
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, pos_weight
