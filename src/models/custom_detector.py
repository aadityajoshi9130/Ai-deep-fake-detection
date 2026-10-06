"""Custom CNN Detector Backbone for DeepGuard AI."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomCNNDetector(nn.Module):
    """Lightweight 5-layer CNN architecture for spatial manipulation artifact detection."""

    def __init__(self, embedding_dim: int = 128, num_classes: int = 1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 112x112
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)  # 56x56
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)  # 28x28
        self.bn4 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 128, kernel_size=3, stride=2, padding=1)  # 14x14
        self.bn5 = nn.BatchNorm2d(128)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_embed = nn.Linear(128, embedding_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Input batch tensor (B, 3, 224, 224).
            
        Returns:
            logits: (B, num_classes) raw prediction logits.
            embedding: (B, embedding_dim) dense representation vector.
            feat_map: (B, 128, 14, 14) feature activation map for visual heatmaps.
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        feat_map = F.relu(self.bn5(self.conv5(x)))

        pooled = self.gap(feat_map).view(feat_map.size(0), -1)
        embedding = F.relu(self.fc_embed(pooled))
        logits = self.classifier(embedding)

        return logits, embedding, feat_map
