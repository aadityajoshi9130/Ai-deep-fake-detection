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


class TemporalDetector:
    """Temporal domain detector inspecting inter-frame motion consistency and facial coherence."""

    def __init__(self):
        self.model = TemporalConsistencyModel()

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

        # Fused temporal score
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
