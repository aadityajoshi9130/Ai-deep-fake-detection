"""Suspicious frame identification and ranking for video deepfake forensics."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass
class SuspiciousFrame:
    """Stores detailed forensic diagnostics for a single suspicious frame."""
    rank: int
    frame_index: int
    timestamp_sec: float
    composite_score: float
    spatial_score: float
    frequency_score: float
    temporal_jitter: float
    frame_rgb: np.ndarray
    face_crop: Optional[np.ndarray] = None
    heatmap_overlay: Optional[np.ndarray] = None
    reason: str = ""


class SuspiciousFrameRanker:
    """Ranks and extracts the most anomalous frames in a video sequence."""

    @staticmethod
    def rank_frames(
        frame_indices: List[int],
        timestamps: List[float],
        spatial_scores: List[float],
        frequency_scores: List[float],
        temporal_jitters: List[float],
        frames_rgb: List[np.ndarray],
        face_crops: Optional[List[np.ndarray]] = None,
        top_k: int = 5,
    ) -> List[SuspiciousFrame]:
        """Rank frames by composite anomaly score and extract top-k suspicious frames."""
        n = len(frame_indices)
        if n == 0:
            return []

        # Ensure all lists have matching lengths
        face_crops = face_crops if face_crops and len(face_crops) == n else [None] * n

        scored_frames = []
        for i in range(n):
            s = spatial_scores[i] if i < len(spatial_scores) else 0.5
            f = frequency_scores[i] if i < len(frequency_scores) else 0.5
            t = temporal_jitters[i] if i < len(temporal_jitters) else 0.1

            # Composite frame anomaly weight: Spatial 0.50, Temporal 0.30, Frequency 0.20
            comp = 0.50 * s + 0.30 * t + 0.20 * f

            reasons = []
            if s > 0.60:
                reasons.append("High spatial boundary/texture artifact")
            if t > 0.50:
                reasons.append("Temporal motion jitter/flicker")
            if f > 0.60:
                reasons.append("Frequency grid anomaly")

            reason_str = "; ".join(reasons) if reasons else "Elevated background/blending noise"

            scored_frames.append({
                "frame_index": frame_indices[i],
                "timestamp_sec": timestamps[i],
                "composite_score": round(comp, 4),
                "spatial_score": round(s, 4),
                "frequency_score": round(f, 4),
                "temporal_jitter": round(t, 4),
                "frame_rgb": frames_rgb[i],
                "face_crop": face_crops[i],
                "reason": reason_str,
            })

        # Sort descending by composite score
        scored_frames.sort(key=lambda x: x["composite_score"], reverse=True)

        results: List[SuspiciousFrame] = []
        for rank_idx, item in enumerate(scored_frames[:top_k], start=1):
            results.append(
                SuspiciousFrame(
                    rank=rank_idx,
                    frame_index=item["frame_index"],
                    timestamp_sec=item["timestamp_sec"],
                    composite_score=item["composite_score"],
                    spatial_score=item["spatial_score"],
                    frequency_score=item["frequency_score"],
                    temporal_jitter=item["temporal_jitter"],
                    frame_rgb=item["frame_rgb"],
                    face_crop=item["face_crop"],
                    reason=item["reason"],
                )
            )

        return results

    @staticmethod
    def build_timeline(
        frame_indices: List[int],
        timestamps: List[float],
        spatial_scores: List[float],
        frequency_scores: List[float],
        temporal_jitters: List[float],
    ) -> List[Dict[str, float]]:
        """Construct full timeline series for UI charts."""
        timeline = []
        n = len(frame_indices)
        for i in range(n):
            s = spatial_scores[i] if i < len(spatial_scores) else 0.0
            f = frequency_scores[i] if i < len(frequency_scores) else 0.0
            t = temporal_jitters[i] if i < len(temporal_jitters) else 0.0
            comp = 0.50 * s + 0.30 * t + 0.20 * f

            timeline.append({
                "frame_index": frame_indices[i],
                "timestamp_sec": round(timestamps[i], 2),
                "composite_score": round(comp, 4),
                "spatial_score": round(s, 4),
                "frequency_score": round(f, 4),
                "temporal_jitter": round(t, 4),
            })
        return timeline
