"""Temporal consistency and optical flow motion jitter analysis for video sequences."""

from typing import List, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalGRUSeq(nn.Module):
    """Lightweight sequence model to evaluate temporal feature continuity."""

    def __init__(self, input_dim: int = 64, hidden_dim: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x: (B, SeqLen, input_dim)
        Returns: (B, 1) probability of temporal anomaly
        """
        out, _ = self.gru(x)
        # Pool across sequence
        pooled = torch.mean(out, dim=1)
        logits = self.fc(pooled)
        return torch.sigmoid(logits)


class TemporalConsistencyModel:
    """Evaluates inter-frame motion continuity, optical flow jitter, and embedding drift."""

    @staticmethod
    def compute_optical_flow_jitter(frames_rgb: List[np.ndarray]) -> Tuple[float, List[float]]:
        """Compute inter-frame dense optical flow acceleration and jitter.
        
        Deepfake video generation often exhibits micro-jitter or boundary flickering between adjacent frames.
        """
        if len(frames_rgb) < 2:
            return 0.10, [0.0]

        target_size = (128, 128)
        grays = [
            cv2.cvtColor(cv2.resize(f, target_size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            for f in frames_rgb
        ]

        frame_jitters: List[float] = []
        flow_magnitudes: List[np.ndarray] = []

        for i in range(len(grays) - 1):
            prev_g = grays[i]
            next_g = grays[i + 1]

            flow = cv2.calcOpticalFlowFarneback(
                prev_g, next_g, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )

            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_magnitudes.append(mag)

        # Acceleration / jitter is the variance of optical flow magnitude between frame pairs
        for i in range(len(flow_magnitudes)):
            mag = flow_magnitudes[i]
            jitter_val = float(np.std(mag) / (np.mean(mag) + 1e-4))
            frame_jitters.append(round(min(1.0, jitter_val * 0.4), 4))

        if len(flow_magnitudes) >= 2:
            accel_deltas = [
                float(np.mean(np.abs(flow_magnitudes[i] - flow_magnitudes[i - 1])))
                for i in range(1, len(flow_magnitudes))
            ]
            mean_accel = float(np.mean(accel_deltas))
            mean_flow_mag = float(np.mean([np.mean(m) for m in flow_magnitudes]))
            norm_jerk = mean_accel / (mean_flow_mag + 0.6)
            overall_jitter = float(np.clip(norm_jerk * 0.85, 0.05, 0.95))
        else:
            overall_jitter = frame_jitters[0] if frame_jitters else 0.10

        return overall_jitter, frame_jitters

    @staticmethod
    def compute_embedding_drift(frames_rgb: List[np.ndarray]) -> Tuple[float, List[float]]:
        """Compute frame-to-frame structural and color histogram drift."""
        if len(frames_rgb) < 2:
            return 0.10, [0.0]

        target_size = (64, 64)
        drifts: List[float] = []

        for i in range(len(frames_rgb) - 1):
            f1 = cv2.resize(frames_rgb[i], target_size, interpolation=cv2.INTER_AREA)
            f2 = cv2.resize(frames_rgb[i + 1], target_size, interpolation=cv2.INTER_AREA)

            # Histogram correlation across channels
            corrs = []
            for c in range(3):
                h1 = cv2.calcHist([f1], [c], None, [32], [0, 256])
                h2 = cv2.calcHist([f2], [c], None, [32], [0, 256])
                cv2.normalize(h1, h1, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
                cv2.normalize(h2, h2, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
                corr = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
                corrs.append(corr)

            avg_corr = float(np.mean(corrs))
            # Drift is 1.0 - correlation
            drift = max(0.0, 1.0 - avg_corr)
            drifts.append(round(drift, 4))

        # Irregular spikes in drift indicate temporal flickering or face identity morphs
        drift_variance = float(np.std(drifts))
        drift_score = float(np.clip(drift_variance * 4.0, 0.05, 0.95))

        return drift_score, drifts
