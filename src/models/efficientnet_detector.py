"""EfficientNet-B0 Detector Backbone for DeepGuard AI."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class EfficientNetB0Detector(nn.Module):
    """EfficientNet-B0 transfer learning backbone with feature map tap for explainability."""

    def __init__(
        self,
        pretrained: bool = False,
        embedding_dim: int = 128,
        num_classes: int = 1,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # Load backbone architecture
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        try:
            base_model = models.efficientnet_b0(weights=weights)
        except Exception:
            # Fallback to unweighted architecture if offline/no cached weights
            base_model = models.efficientnet_b0(weights=None)

        # Retain feature extractor (convolutional stages output: B, 1280, 7, 7)
        self.features = base_model.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Forensic embedding projection & classification head
        self.fc_embed = nn.Sequential(
            nn.Linear(1280, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Input batch tensor (B, 3, 224, 224).
            
        Returns:
            logits: (B, num_classes) prediction logits.
            embedding: (B, embedding_dim) forensic embedding vector.
            feat_map: (B, 1280, 7, 7) high-level spatial feature map for heatmaps.
        """
        feat_map = self.features(x)
        pooled = self.gap(feat_map).view(feat_map.size(0), -1)
        embedding = self.fc_embed(pooled)
        logits = self.classifier(embedding)

        return logits, embedding, feat_map
