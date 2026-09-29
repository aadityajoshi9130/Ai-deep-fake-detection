"""Forensic evidence aggregator for DeepGuard AI."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
from .suspicious_frames import SuspiciousFrame


@dataclass
class ForensicEvidence:
    """Structured evidence package explaining the model's findings."""
    media_type: str  # "image" or "video"
    primary_bbox: Optional[List[int]]  # [x, y, w, h]
    face_detected: bool
    is_fallback_face: bool
    heatmap_overlay: Optional[np.ndarray]  # Blended RGB array
    magnitude_spectrum: Optional[np.ndarray]  # 2D spectrum map
    suspicious_frames: List[SuspiciousFrame]
    timeline_data: List[Dict[str, float]]
    key_findings: List[str]


class EvidenceEngine:
    """Consolidates visual artifacts, spectral plots, and frame diagnostics into an explainable report."""

    @staticmethod
    def generate_image_evidence(
        original_rgb: np.ndarray,
        bbox: Optional[tuple],
        is_fallback_face: bool,
        heatmap_overlay: np.ndarray,
        magnitude_spectrum: np.ndarray,
        spatial_score: float,
        frequency_score: float,
        boundary_score: float,
        texture_score: float,
    ) -> ForensicEvidence:
        """Aggregate evidence for a single image analysis."""
        findings: List[str] = []

        if not is_fallback_face and bbox:
            findings.append(f"Face identified with high confidence at coordinates [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}].")
        else:
            findings.append("No isolated frontal face detected; analyzed central portrait region.")

        if boundary_score > 0.60:
            findings.append("Prominent edge gradient discontinuity detected around facial perimeter (indicative of blending seam).")
        elif boundary_score < 0.35:
            findings.append("Natural smooth gradient transition detected across facial perimeter.")

        if texture_score > 0.60:
            findings.append("Unnatural facial texture profile: High-pass residual suggests synthetic smoothing or generative noise.")
        else:
            findings.append("Micro-texture and skin pore residual align with authentic photographic distribution.")

        if frequency_score > 0.60:
            findings.append("Frequency-domain power spectrum exhibits periodic energy spikes characteristic of upsampling / transposed convolutions.")
        else:
            findings.append("Frequency spectrum exhibits normal 1/f decaying spectral power slope.")

        return ForensicEvidence(
            media_type="image",
            primary_bbox=list(bbox) if bbox else None,
            face_detected=not is_fallback_face,
            is_fallback_face=is_fallback_face,
            heatmap_overlay=heatmap_overlay,
            magnitude_spectrum=magnitude_spectrum,
            suspicious_frames=[],
            timeline_data=[],
            key_findings=findings,
        )

    @staticmethod
    def generate_video_evidence(
        suspicious_frames: List[SuspiciousFrame],
        timeline_data: List[Dict[str, float]],
        spatial_score: float,
        temporal_score: float,
        frequency_score: float,
        jitter_score: float,
        drift_score: float,
    ) -> ForensicEvidence:
        """Aggregate evidence for a multi-frame video analysis."""
        findings: List[str] = []

        if suspicious_frames:
            top_frame = suspicious_frames[0]
            findings.append(
                f"Peak anomaly located at Frame #{top_frame.frame_index} (t={top_frame.timestamp_sec}s) "
                f"with composite suspiciousness of {round(top_frame.composite_score * 100, 1)}%."
            )

        if temporal_score > 0.60:
            findings.append(f"High inter-frame motion jitter ({round(jitter_score * 100, 1)}%): facial boundaries exhibit unnatural flickering across adjacent frames.")
        else:
            findings.append("Inter-frame optical flow continuity is smooth and temporally coherent.")

        if drift_score > 0.50:
            findings.append(f"Structural identity drift ({round(drift_score * 100, 1)}%): subtle facial warping detected across the temporal timeline.")

        if frequency_score > 0.60:
            findings.append("Periodic frequency grid patterns observed across multiple sampled video frames.")

        return ForensicEvidence(
            media_type="video",
            primary_bbox=None,
            face_detected=True,
            is_fallback_face=False,
            heatmap_overlay=suspicious_frames[0].heatmap_overlay if suspicious_frames else None,
            magnitude_spectrum=None,
            suspicious_frames=suspicious_frames,
            timeline_data=timeline_data,
            key_findings=findings,
        )
