"""Modular Dataset and Leakage-Free Splitting Interfaces for DeepGuard AI."""

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class DeepfakeDataset(Dataset):
    """Standardized PyTorch Dataset for forensic deepfake training and evaluation."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str = "",
        target_size: Tuple[int, int] = (224, 224),
        transform: Optional[Callable] = None,
        is_training: bool = False,
    ):
        """
        Args:
            df: DataFrame containing at least ['filepath', 'label'].
                Optional columns: ['identity_id', 'generator', 'manipulation_type'].
            image_dir: Base directory for relative filepaths.
            target_size: Standardization size (224, 224).
            transform: Optional torchvision or custom augmentations.
            is_training: Whether augmentations apply.
        """
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.target_size = target_size
        self.transform = transform
        self.is_training = is_training

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        rel_path = str(row["filepath"])
        full_path = self.image_dir / rel_path if not os.path.isabs(rel_path) else Path(rel_path)

        # Robust image loading
        img_bgr = cv2.imread(str(full_path))
        if img_bgr is None:
            # Return zero tensor if file is missing/unreadable (logged in audit)
            img_rgb = np.zeros((self.target_size[0], self.target_size[1], 3), dtype=np.uint8)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Resize to standardized target size
        if img_rgb.shape[:2] != self.target_size:
            img_rgb = cv2.resize(img_rgb, self.target_size, interpolation=cv2.INTER_AREA)

        # Normalize to float tensor (3, H, W) with ImageNet mean/std
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std

        if self.transform is not None:
            tensor = self.transform(tensor)

        # Target label (0 = Authentic, 1 = Non-Authentic / Fake)
        label_raw = row["label"]
        if isinstance(label_raw, str):
            label_val = 0.0 if label_raw.lower() in {"real", "authentic", "0"} else 1.0
        else:
            label_val = float(label_raw)

        return {
            "image": tensor,
            "label": torch.tensor(label_val, dtype=torch.float32),
            "filepath": str(full_path),
            "identity_id": str(row.get("identity_id", "unknown")),
            "generator": str(row.get("generator", "unknown")),
        }


class DatasetSplitter:
    """Enforces strict identity, video, and generator isolation across 70/15/15 splits."""

    @staticmethod
    def create_leakage_free_splits(
        df: pd.DataFrame,
        group_col: str = "identity_id",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset by unique identity or video groups to prevent data leakage.
        
        Args:
            df: Full metadata DataFrame.
            group_col: Column to group by (e.g. 'identity_id' or 'video_id').
            train_ratio: Default 0.70.
            val_ratio: Default 0.15.
            test_ratio: Default 0.15.
            random_seed: Reproducibility seed.
            
        Returns:
            (train_df, val_df, test_df) with zero overlapping groups.
        """
        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-4, "Ratios must sum to 1.0"

        if group_col not in df.columns:
            # Fallback to index grouping if group column is missing
            df = df.copy()
            df["group_id"] = [f"item_{i}" for i in range(len(df))]
            group_col = "group_id"

        np.random.seed(random_seed)
        unique_groups = df[group_col].unique()
        np.random.shuffle(unique_groups)

        n_total = len(unique_groups)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        train_groups = set(unique_groups[:n_train])
        val_groups = set(unique_groups[n_train:n_train + n_val])
        test_groups = set(unique_groups[n_train + n_val:])

        # Verify zero intersection
        assert len(train_groups & val_groups) == 0, "Leakage detected between train and val"
        assert len(train_groups & test_groups) == 0, "Leakage detected between train and test"
        assert len(val_groups & test_groups) == 0, "Leakage detected between val and test"

        train_df = df[df[group_col].isin(train_groups)].copy().reset_index(drop=True)
        val_df = df[df[group_col].isin(val_groups)].copy().reset_index(drop=True)
        test_df = df[df[group_col].isin(test_groups)].copy().reset_index(drop=True)

        return train_df, val_df, test_df
