"""Tri-View Evidence Fusion Engine (Spatial + Temporal + Frequency)."""

from dataclasses import dataclass
import math
from typing import Dict, Optional


@dataclass
class FusionResult:
    """Stores the combined Tri-View prediction and confidence analysis."""
    prediction: str  # "Possibly Fake", "Inconclusive", "Authentic / Real"
    label: str  # "fake", "real", "inconclusive"
    confidence: float  # Heuristic distance-to-threshold score; not a calibrated probability
    confidence_percentage: str  # e.g., "87.4%"
    composite_score: float  # 0.0 to 1.0
    spatial_score: float
    temporal_score: Optional[float]
    frequency_score: float
    weights_used: Dict[str, float]
    summary_explanation: str


class TriViewFusionEngine:
    """Fuses available forensic streams using configurable prototype weights."""

    DEFAULT_VIDEO_WEIGHTS = {"spatial": 0.15, "temporal": 0.75, "frequency": 0.10}
    DEFAULT_IMAGE_WEIGHTS = {"spatial": 0.60, "temporal": 0.00, "frequency": 0.40}

    def __init__(
        self,
        video_weights: Optional[Dict[str, float]] = None,
        image_weights: Optional[Dict[str, float]] = None,
        fake_threshold: float = 0.55,
        real_threshold: float = 0.42,
    ):
        self.video_weights = self._validate_weights(video_weights or self.DEFAULT_VIDEO_WEIGHTS, video=True)
        self.image_weights = self._validate_weights(image_weights or self.DEFAULT_IMAGE_WEIGHTS, video=False)
        self.fake_threshold = fake_threshold
        self.real_threshold = real_threshold
        if not 0 <= self.real_threshold < self.fake_threshold <= 1:
            raise ValueError("Fusion thresholds must satisfy 0 <= real_threshold < fake_threshold <= 1")

    @staticmethod
    def _validate_weights(weights: Dict[str, float], video: bool) -> Dict[str, float]:
        required = {"spatial", "frequency"} | ({"temporal"} if video else set())
        if not required.issubset(weights):
            raise ValueError(f"Fusion weights must include {sorted(required)}")
        selected = {
            key: float(weights[key])
            for key in ({"spatial", "frequency", "temporal"} if video or "temporal" in weights else required)
        }
        if any(not math.isfinite(value) or value < 0 for value in selected.values()):
            raise ValueError("Fusion weights must be finite and non-negative")
        if not math.isclose(sum(selected.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("Fusion weights must sum to 1.0")
        return selected

    def fuse(
        self,
        spatial_score: float,
        frequency_score: float,
        temporal_score: Optional[float] = None,
        is_video: bool = False,
    ) -> FusionResult:
        """Combine measured stream scores; no probability calibration is implied."""
        spatial_score = float(np_clip(spatial_score, 0.0, 1.0))
        frequency_score = float(np_clip(frequency_score, 0.0, 1.0))

        if is_video:
            w = self.video_weights
            if temporal_score is not None:
                temporal_score = float(np_clip(temporal_score, 0.0, 1.0))
                composite = (
                    w["spatial"] * spatial_score +
                    w["temporal"] * temporal_score +
                    w["frequency"] * frequency_score
                )
                weights_used = dict(w)
            else:
                available_total = w["spatial"] + w["frequency"]
                if available_total <= 0:
                    raise ValueError("No non-temporal fusion weight is available")
                weights_used = {
                    "spatial": w["spatial"] / available_total,
                    "frequency": w["frequency"] / available_total,
                    "temporal": 0.0,
                }
                composite = (
                    weights_used["spatial"] * spatial_score
                    + weights_used["frequency"] * frequency_score
                )
        else:
            temporal_score = None
            w = self.image_weights
            composite = (
                w["spatial"] * spatial_score +
                w["frequency"] * frequency_score
            )
            weights_used = dict(w)

        composite = float(np_clip(composite, 0.01, 0.99))

        # This decision-margin indicator is heuristic, not probability calibration.
        if composite >= self.fake_threshold:
            prediction = "Possibly Fake"
            label = "fake"
            conf = 0.65 + 0.34 * ((composite - self.fake_threshold) / (1.0 - self.fake_threshold))
            summary = (
                "Model detects significant synthetic manipulation cues. "
                "Elevated scores across forensic domains indicate altered facial regions or unnatural temporal dynamics."
            )
        elif composite <= self.real_threshold:
            prediction = "Authentic / Real"
            label = "real"
            conf = 0.65 + 0.34 * ((self.real_threshold - composite) / self.real_threshold)
            summary = (
                "Analyzed media demonstrates natural texture gradients, expected spectral decay, "
                "and absence of generative manipulation artifacts."
            )
        else:
            prediction = "Inconclusive / Low Anomaly"
            label = "inconclusive"
            conf = 0.50 + 0.15 * (1.0 - abs(composite - 0.50) / 0.10)
            summary = (
                "Scores sit near the classification threshold. Slight compression noise or low resolution "
                "prevents definitive classification. Manual forensic review suggested."
            )

        conf = float(np_clip(conf, 0.50, 0.99))
        conf_pct = f"{round(conf * 100, 1)}%"

        return FusionResult(
            prediction=prediction,
            label=label,
            confidence=round(conf, 4),
            confidence_percentage=conf_pct,
            composite_score=round(composite, 4),
            spatial_score=round(spatial_score, 4),
            temporal_score=round(temporal_score, 4) if temporal_score is not None else None,
            frequency_score=round(frequency_score, 4),
            weights_used=weights_used,
            summary_explanation=summary,
        )


def np_clip(val: float, low: float, high: float) -> float:
    """Helper to clip numeric values."""
    return max(low, min(high, val))
