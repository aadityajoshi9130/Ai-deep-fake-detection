"""Temporal stream inference detector for video consistency and flicker detection."""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from .model import TemporalConsistencyModel


@dataclass
class TemporalResult:
    """Stores temporal stream analysis metrics across frame sequence."""
    temporal_score: float  # 0.0 (Smooth / Authentic) to 1.0 (Jitter / Flickering Deepfake)
    jitter_score: float  # Optical flow acceleration variance
    drift_score: float  # Color and structural representation drift variance
    frame_deltas: List[float]  # Transition deltas per frame pair (for timeline chart)
    verdict: str


import os
import torch
from preprocessing.frames import FrameUtils
from src.models.video_detector import VideoDeepfakeDetector


class TemporalDetector:
    """Temporal domain detector inspecting inter-frame motion consistency and learned neural sequences."""

    def __init__(self, checkpoint_path: str = "models/video/best_model.pt"):
        self.model = TemporalConsistencyModel()
        self.neural_detector = None
        self.device = torch.device("cpu")

        if os.path.exists(checkpoint_path):
            try:
                ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                state_dict = ckpt.get("model_state_dict", ckpt)
                net = VideoDeepfakeDetector(
                    feature_dim=128,
                    hidden_dim=64,
                    num_temporal_layers=2,
                    dropout=0.35,
                ).to(self.device)
                net.load_state_dict(state_dict)
                net.eval()
                self.neural_detector = net
                print(f"[OK] TemporalDetector loaded trained neural model from {checkpoint_path}")
            except Exception as e:
                print(f"[WARN] TemporalDetector could not load neural checkpoint: {e}")

    def _predict_neural_sequence(self, frames_rgb: List[np.ndarray]) -> Optional[float]:
        """Pass sequence of frames through trained VideoDeepfakeDetector."""
        if self.neural_detector is None or len(frames_rgb) < 3:
            return None
        try:
            seq_len = min(16, len(frames_rgb))
            sub_seq = frames_rgb[:seq_len]
            tensors = [FrameUtils.to_normalized_tensor(f, target_size=(224, 224)).squeeze(0) for f in sub_seq]
            x_seq = torch.stack(tensors, dim=0).unsqueeze(0).to(self.device)  # [1, T, 3, H, W]
            with torch.no_grad():
                _, probs, _ = self.neural_detector(x_seq)
                return float(probs.cpu().item())
        except Exception:
            return None

    def analyze_sequence(self, frames_rgb: List[np.ndarray]) -> TemporalResult:
        """Run temporal analysis across a temporal sequence of frames."""
        if len(frames_rgb) < 2:
            return TemporalResult(
                temporal_score=0.10,
                jitter_score=0.10,
                drift_score=0.10,
                frame_deltas=[0.10],
                verdict="Insufficient Frames for Temporal Modeling",
            )

        jitter_score, frame_jitters = self.model.compute_optical_flow_jitter(frames_rgb)
        drift_score, frame_drifts = self.model.compute_embedding_drift(frames_rgb)

        # Per-frame composite transition delta
        n_pairs = min(len(frame_jitters), len(frame_drifts))
        frame_deltas = [
            round(0.6 * frame_jitters[i] + 0.4 * frame_drifts[i], 4)
            for i in range(n_pairs)
        ]

        neural_score = self._predict_neural_sequence(frames_rgb)
        if neural_score is not None:
            # Fused neural sequence prediction with physical optical flow motion continuity
            fused_temporal = 0.90 * neural_score + 0.10 * jitter_score
        else:
            fused_temporal = 0.60 * jitter_score + 0.40 * drift_score

        fused_temporal = float(np.clip(fused_temporal, 0.02, 0.98))

        if fused_temporal > 0.65:
            verdict = "High Temporal Inconsistency (Inter-frame Jitter & Flickering)"
        elif fused_temporal > 0.45:
            verdict = "Moderate Inter-frame Motion Irregularity"
        else:
            verdict = "Smooth & Natural Temporal Motion Continuity"

        return TemporalResult(
            temporal_score=round(fused_temporal, 4),
            jitter_score=round(jitter_score, 4),
            drift_score=round(drift_score, 4),
            frame_deltas=frame_deltas,
            verdict=verdict,
        )

    def analyze_bursts(self, bursts: List[List[np.ndarray]]) -> TemporalResult:
        """Run temporal optical flow and drift analysis across multiple consecutive frame bursts."""
        if not bursts:
            return TemporalResult(
                temporal_score=0.10,
                jitter_score=0.10,
                drift_score=0.10,
                frame_deltas=[0.10],
                verdict="Insufficient Frames for Temporal Modeling",
            )

        valid_bursts = [b for b in bursts if len(b) >= 2]
        if not valid_bursts:
            return self.analyze_sequence([])

        burst_results = [self.analyze_sequence(b) for b in valid_bursts]
        mean_jitter = float(np.mean([r.jitter_score for r in burst_results]))
        mean_drift = float(np.mean([r.drift_score for r in burst_results]))
        mean_temporal = float(np.mean([r.temporal_score for r in burst_results]))
        fused = float(np.clip(mean_temporal, 0.02, 0.98))

        all_deltas = []
        for r in burst_results:
            all_deltas.extend(r.frame_deltas)

        if fused > 0.62:
            verdict = "High Temporal Inconsistency (Inter-frame Jitter & Flickering)"
        elif fused > 0.38:
            verdict = "Moderate Inter-frame Motion Irregularity"
        else:
            verdict = "Smooth & Natural Temporal Motion Continuity"

        return TemporalResult(
            temporal_score=round(fused, 4),
            jitter_score=round(mean_jitter, 4),
            drift_score=round(mean_drift, 4),
            frame_deltas=all_deltas if all_deltas else [round(fused, 4)],
            verdict=verdict,
        )
