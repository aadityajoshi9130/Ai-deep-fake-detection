"""Trainable End-to-End Video Deepfake Detection Model.

Architecture:
1. Pretrained Frame Backbone (ResNet-18)
2. Temporal Sequence Encoder (Bidirectional GRU)
3. Temporal Attention Pooling
4. Calibrated Binary Classifier Head
"""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.resnet_detector import ResNet18Detector


class TemporalAttention(nn.Module):
    """Computes learned attention weights across frames in a temporal sequence."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.Tanh(),
            nn.Linear(feature_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args: x: [B, T, D]
        Returns: pooled: [B, D], weights: [B, T]
        """
        scores = self.attn(x).squeeze(-1)  # [B, T]
        weights = F.softmax(scores, dim=-1)  # [B, T]
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # [B, D]
        return pooled, weights


class VideoDeepfakeDetector(nn.Module):
    """End-to-end Video Deepfake Detection Network."""

    def __init__(
        self,
        pretrained_backbone_path: Optional[str] = "checkpoints/resnet18_calibrated.pth",
        feature_dim: int = 128,
        hidden_dim: int = 64,
        num_temporal_layers: int = 2,
        dropout: float = 0.35,
        freeze_backbone_layers: int = 6,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim

        # 1. Pretrained Spatial Feature Extractor
        has_ckpt = pretrained_backbone_path and os.path.exists(pretrained_backbone_path)
        self.spatial_backbone = ResNet18Detector(
            pretrained=(not has_ckpt),
            embedding_dim=feature_dim,
            num_classes=1,
        )

        if has_ckpt:
            ckpt = torch.load(pretrained_backbone_path, map_location="cpu")
            state_dict = ckpt.get("model_state_dict", ckpt)
            self.spatial_backbone.load_state_dict(state_dict, strict=False)

        # Freeze early conv layers to retain robust low-level features
        if freeze_backbone_layers > 0:
            early_stages = [
                self.spatial_backbone.conv1,
                self.spatial_backbone.bn1,
                self.spatial_backbone.layer1,
                self.spatial_backbone.layer2,
            ]
            for stage in early_stages:
                for param in stage.parameters():
                    param.requires_grad = False

        # 2. Bidirectional Temporal GRU
        self.temporal_gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_temporal_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_temporal_layers > 1 else 0.0,
        )

        temporal_out_dim = hidden_dim * 2  # Bidirectional

        # 3. Temporal Attention Pooling
        self.attention = TemporalAttention(feature_dim=temporal_out_dim)

        # 4. Binary Classifier Head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(temporal_out_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(32, 1),
        )

    def extract_frame_features(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Extract spatial embeddings for all frames in the batch.
        
        Args:
            x_seq: [B, T, C, H, W]
        Returns:
            features: [B, T, feature_dim]
        """
        B, T, C, H, W = x_seq.shape
        # Flatten B and T to pass through spatial backbone
        x_flat = x_seq.view(B * T, C, H, W)
        _, embeddings, _ = self.spatial_backbone(x_flat)
        # Reshape back to [B, T, feature_dim]
        return embeddings.view(B, T, self.feature_dim)

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Args:
            x_seq: [B, T, C, H, W] input video face sequence tensor.
        Returns:
            logits: [B, 1] raw binary classification logits
            probs: [B, 1] sigmoid probability of manipulation
            attn_weights: [B, T] frame importance weights
        """
        # 1. Spatial feature extraction per frame
        frame_feats = self.extract_frame_features(x_seq)  # [B, T, feature_dim]

        # 2. Temporal modeling across sequence
        gru_out, _ = self.temporal_gru(frame_feats)  # [B, T, hidden_dim * 2]

        # 3. Attention pooling
        pooled, attn_weights = self.attention(gru_out)  # [B, hidden_dim * 2], [B, T]

        # 4. Classification
        logits = self.classifier(pooled)  # [B, 1]
        probs = torch.sigmoid(logits)

        return logits, probs, attn_weights
