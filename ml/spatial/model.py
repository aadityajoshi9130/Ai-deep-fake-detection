"""Spatial artifact extraction and neural feature backbone for DeepGuard AI."""

from typing import Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialCNNBackbone(nn.Module):
    """Lightweight CNN architecture for spatial manipulation artifact detection."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        # Initial receptive field capturing boundary & micro-texture patterns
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
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Returns:
            logits: (B, 1) raw classification score
            embedding: (B, embedding_dim) representation vector
            feature_map: (B, 128, 14, 14) feature map for heatmap activation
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


class SpatialFeatureExtractor:
    """Extracts forensic spatial cues: boundary seams, texture smoothness, and chrominance consistency."""

    @staticmethod
    def compute_boundary_discontinuity(face_crop: np.ndarray, margin_ratio: float = 0.20) -> float:
        """Measure gradient inconsistency along the outer perimeter (blending seam artifacts)."""
        h, w = face_crop.shape[:2]
        if h < 20 or w < 20:
            return 0.10

        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(sobel_x**2 + sobel_y**2)

        # Outer perimeter mask (band of margin_ratio width)
        mask_outer = np.zeros((h, w), dtype=bool)
        m_h = int(h * margin_ratio)
        m_w = int(w * margin_ratio)

        mask_outer[:m_h, :] = True
        mask_outer[-m_h:, :] = True
        mask_outer[:, :m_w] = True
        mask_outer[:, -m_w:] = True

        mask_inner = ~mask_outer

        outer_grad_std = float(np.std(grad_mag[mask_outer])) if np.any(mask_outer) else 1.0
        inner_grad_std = float(np.std(grad_mag[mask_inner])) if np.any(mask_inner) else 1.0

        # Discontinuity ratio
        discontinuity = abs(outer_grad_std - inner_grad_std) / max(inner_grad_std, 1e-4)
        score = float(np.clip(discontinuity / 1.8, 0.05, 0.95))
        return score

    @staticmethod
    def compute_texture_irregularity(face_crop: np.ndarray) -> float:
        """Measure skin texture variance and unnatural plastic smoothing or synthetic noise."""
        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        # High-pass residual: captures micro-texture / pores
        residual = cv2.absdiff(gray, blurred)

        res_mean = np.mean(residual)

        # Real camera portraits typically exhibit residual means between 0.5 and 7.0
        # Extreme synthetic over-smoothing (flat cartoon/avatar fills) has near-zero residual (< 0.20)
        # Extreme generative adversarial noise or diffusion residue exceeds 15.0
        if res_mean < 0.20:
            smoothing_score = 0.75  # Unnatural completely flat synthetic fill
        elif res_mean <= 7.0:
            smoothing_score = float(0.10 + 0.15 * (res_mean / 7.0))  # Natural camera skin texture
        else:
            smoothing_score = float(np.clip(0.25 + (res_mean - 7.0) / 10.0 * 0.65, 0.25, 0.90))

        score = float(np.clip(smoothing_score, 0.05, 0.95))
        return score

    @staticmethod
    def compute_chrominance_mismatch(face_crop: np.ndarray) -> float:
        """Measure color consistency across channels in YCrCb color space."""
        ycrcb = cv2.cvtColor(face_crop, cv2.COLOR_RGB2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]

        cr_std = np.std(cr)
        cb_std = np.std(cb)

        # Subtle color variance anomalies
        chroma_score = float(np.clip(abs(cr_std - cb_std) / 15.0, 0.05, 0.95))
        return chroma_score
