"""Inference interface for Frequency-Domain detection stream."""

from dataclasses import dataclass
from typing import List, Optional
import cv2
import numpy as np
from .fft import FFTAnalyzer


@dataclass
class FrequencyResult:
    """Stores frequency-domain detection evaluation results."""
    frequency_score: float  # 0.0 (Natural) to 1.0 (Anomalous / Synthetic)
    high_freq_ratio: float
    grid_artifact_score: float
    spectral_slope: float
    radial_profile: List[float]
    magnitude_spectrum: np.ndarray  # 2D uint8 magnitude map for visual evidence
    verdict: str  # "Normal Spectrum", "Mild Anomaly", "High Anomaly"


class FrequencyDetector:
    """Frequency-domain detector analyzing spectral power distribution and periodic artifacts."""

    def __init__(self):
        self.analyzer = FFTAnalyzer()

    def analyze_crop(self, face_or_frame: np.ndarray) -> FrequencyResult:
        """Run frequency analysis on an aligned RGB face crop or image."""
        if face_or_frame is None or face_or_frame.size == 0:
            return FrequencyResult(
                frequency_score=0.50,
                high_freq_ratio=0.20,
                grid_artifact_score=0.10,
                spectral_slope=-1.5,
                radial_profile=[],
                magnitude_spectrum=np.zeros((128, 128), dtype=np.uint8),
                verdict="Indeterminate",
            )

        # Standardize size for consistent spectral resolution
        target_size = (256, 256)
        resized = cv2.resize(face_or_frame, target_size, interpolation=cv2.INTER_AREA)

        analysis = self.analyzer.analyze_frequency_anomalies(resized)
        score = analysis["anomaly_score"]

        if score > 0.65:
            verdict = "High Spectral Anomaly (Synthetic Grid / Slope Deviation)"
        elif score > 0.45:
            verdict = "Mild Spectral Perturbation"
        else:
            verdict = "Consistent Natural Spectrum"

        return FrequencyResult(
            frequency_score=round(score, 4),
            high_freq_ratio=round(analysis["high_freq_ratio"], 4),
            grid_artifact_score=round(analysis["grid_artifact_score"], 4),
            spectral_slope=round(analysis["spectral_slope"], 3),
            radial_profile=[round(v, 3) for v in analysis["radial_profile"]],
            magnitude_spectrum=analysis["magnitude_spectrum_vis"],
            verdict=verdict,
        )

    def analyze_sequence(self, frames: List[np.ndarray]) -> List[FrequencyResult]:
        """Run frequency analysis across a sequence of frames."""
        return [self.analyze_crop(f) for f in frames]
