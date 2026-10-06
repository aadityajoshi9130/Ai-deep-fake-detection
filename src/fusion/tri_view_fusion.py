"""Modular Tri-View Evidence Fusion Module for DeepGuard AI."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import yaml


@dataclass
class FusionOutput:
    """Standardized forensic fusion prediction contract."""
    final_score: float
    raw_score: float
    spatial_score: float
    frequency_score: float
    temporal_score: Optional[float]
    available_streams: List[str]
    fusion_weights: Dict[str, float]
    weights_status: str
    prediction: str  # "AUTHENTIC", "NON-AUTHENTIC", "INCONCLUSIVE"
    label: str  # "authentic", "non_authentic", "inconclusive"
    calibrated_confidence: Optional[float]
    confidence_status: str  # "uncalibrated_heuristic" or "calibrated"
    summary_explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_score": round(self.final_score, 4),
            "raw_score": round(self.raw_score, 4),
            "spatial_score": round(self.spatial_score, 4),
            "frequency_score": round(self.frequency_score, 4),
            "temporal_score": round(self.temporal_score, 4) if self.temporal_score is not None else None,
            "available_streams": self.available_streams,
            "fusion_weights": {k: round(v, 4) for k, v in self.fusion_weights.items()},
            "weights_status": self.weights_status,
            "prediction": self.prediction,
            "label": self.label,
            "calibrated_confidence": round(self.calibrated_confidence, 4) if self.calibrated_confidence is not None else None,
            "confidence_status": self.confidence_status,
            "summary_explanation": self.summary_explanation,
        }


class TriViewFusion:
    """Configurable multi-domain forensic fusion engine."""

    CONFIG_FILE = Path(__file__).parent / "fusion_config.yaml"

    def __init__(self, config_path: Optional[str] = None):
        cfg_file = Path(config_path) if config_path else self.CONFIG_FILE
        if cfg_file.exists():
            with open(cfg_file, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f).get("fusion", {})
        else:
            self.config = {
                "weights_status": "PROTOTYPE FUSION WEIGHTS",
                "image_weights": {"spatial": 0.60, "frequency": 0.40, "temporal": 0.00},
                "video_weights": {"spatial": 0.40, "temporal": 0.35, "frequency": 0.25},
                "thresholds": {"authentic_max": 0.42, "non_authentic_min": 0.55},
                "calibration": {"is_calibrated": False, "status": "uncalibrated_heuristic"},
            }

        self.weights_status = self.config.get("weights_status", "PROTOTYPE FUSION WEIGHTS")
        self.image_weights = self.config.get("image_weights", {"spatial": 0.60, "frequency": 0.40, "temporal": 0.00})
        self.video_weights = self.config.get("video_weights", {"spatial": 0.40, "temporal": 0.35, "frequency": 0.25})
        self.thresholds = self.config.get("thresholds", {"authentic_max": 0.42, "non_authentic_min": 0.55})
        self.calibration_cfg = self.config.get("calibration", {"is_calibrated": False, "status": "uncalibrated_heuristic"})

    def fuse(
        self,
        spatial_score: float,
        frequency_score: float,
        temporal_score: Optional[float] = None,
        is_video: bool = False,
    ) -> FusionOutput:
        """Combine multi-domain evidence streams using configurable prototype weights.
        
        Args:
            spatial_score: 0.0 (Natural) to 1.0 (Anomalous).
            frequency_score: 0.0 (Natural) to 1.0 (Anomalous).
            temporal_score: Optional 0.0 to 1.0 (Video only).
            is_video: Whether media is multi-frame sequence.
            
        Returns:
            FusionOutput contract.
        """
        spatial = float(np.clip(spatial_score, 0.0, 1.0))
        frequency = float(np.clip(frequency_score, 0.0, 1.0))

        available_streams = ["spatial", "frequency"]
        weights_dict = dict(self.image_weights)

        if is_video and temporal_score is not None:
            temporal = float(np.clip(temporal_score, 0.0, 1.0))
            available_streams.append("temporal")
            w = self.video_weights
            raw_composite = (
                w["spatial"] * spatial +
                w["temporal"] * temporal +
                w["frequency"] * frequency
            )
            weights_dict = dict(w)
        else:
            temporal = None
            w = self.image_weights
            raw_composite = (
                w["spatial"] * spatial +
                w["frequency"] * frequency
            )
            weights_dict = {"spatial": w["spatial"], "frequency": w["frequency"]}

        raw_score = float(np.clip(raw_composite, 0.01, 0.99))
        final_score = raw_score

        # 3-Category Decision Logic (with validated inconclusive zone)
        auth_max = self.thresholds.get("authentic_max", 0.42)
        non_auth_min = self.thresholds.get("non_authentic_min", 0.55)

        if final_score >= non_auth_min:
            prediction = "NON-AUTHENTIC"
            label = "non_authentic"
            summary = (
                "Multi-domain evidence detects significant synthetic manipulation cues. "
                "Elevated anomalies across spatial boundaries and frequency harmonics indicate manipulation."
            )
        elif final_score <= auth_max:
            prediction = "AUTHENTIC"
            label = "authentic"
            summary = (
                "Analyzed media demonstrates natural texture gradients, expected spectral decay, "
                "and absence of generative manipulation artifacts."
            )
        else:
            prediction = "INCONCLUSIVE"
            label = "inconclusive"
            summary = (
                "Forensic cues sit near the decision boundary. Media compression, low resolution, or subtle edits "
                "prevent definitive classification. Manual forensic audit recommended."
            )

        # Calibrated Confidence Separation
        if self.calibration_cfg.get("is_calibrated", False):
            # When temperature scaling is active
            temp = float(self.calibration_cfg.get("temperature", 1.0))
            calibrated_confidence = float(1.0 / (1.0 + np.exp(-abs(final_score - 0.50) / temp)))
            confidence_status = "calibrated"
        else:
            # Explicitly declare uncalibrated heuristic status
            calibrated_confidence = None
            confidence_status = "uncalibrated_heuristic"

        return FusionOutput(
            final_score=final_score,
            raw_score=raw_score,
            spatial_score=spatial,
            frequency_score=frequency,
            temporal_score=temporal,
            available_streams=available_streams,
            fusion_weights=weights_dict,
            weights_status=self.weights_status,
            prediction=prediction,
            label=label,
            calibrated_confidence=calibrated_confidence,
            confidence_status=confidence_status,
            summary_explanation=summary,
        )
