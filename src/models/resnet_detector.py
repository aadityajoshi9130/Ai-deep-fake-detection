"""ResNet-18 Detector Backbone for DeepGuard AI."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ResNet18Detector(nn.Module):
    """ResNet-18 benchmark backbone with intermediate feature map tap for explainability."""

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
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            base_model = models.resnet18(weights=weights)
        except Exception:
            # Fallback to unweighted architecture if offline/no cached weights
            base_model = models.resnet18(weights=None)

        # Retain conv stages up to layer4 (outputs: B, 512, 7, 7)
        self.conv1 = base_model.conv1
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Forensic embedding projection & classification head
        self.fc_embed = nn.Sequential(
            nn.Linear(512, embedding_dim),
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
            feat_map: (B, 512, 7, 7) high-level spatial feature map for heatmaps.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat_map = self.layer4(x)

        pooled = self.gap(feat_map).view(feat_map.size(0), -1)
        embedding = self.fc_embed(pooled)
        logits = self.classifier(embedding)

        return logits, embedding, feat_map
