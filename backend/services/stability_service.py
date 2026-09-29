"""Prediction stability and perturbation robustness evaluation service."""

from dataclasses import dataclass
from typing import Callable, Dict, List
import numpy as np
from preprocessing.image import ImagePreprocessor


@dataclass
class VariantPrediction:
    """Stores inference outcome for a specific perturbation variant."""
    variant_name: str
    composite_score: float
    prediction: str
    confidence: float


@dataclass
class StabilityResult:
    """Stores full stability test analysis."""
    status: str  # "STABLE", "MODERATELY STABLE", "UNSTABLE"
    score_variance: float
    max_delta: float
    variants: List[VariantPrediction]
    recommendation: str
    is_stable: bool


class StabilityService:
    """Evaluates whether model predictions remain consistent across resolution and compression changes."""

    @staticmethod
    def evaluate_image_stability(
        image_rgb: np.ndarray,
        predict_fn: Callable[[np.ndarray], Dict[str, float]],
    ) -> StabilityResult:
        """Run perturbation stability check on an image.
        
        Args:
            image_rgb: Original RGB image.
            predict_fn: Callable that accepts an RGB image and returns a dict with
                        keys {"composite_score", "prediction", "confidence"}.
        """
        variants_dict = ImagePreprocessor.create_perturbed_versions(image_rgb)
        variant_predictions: List[VariantPrediction] = []

        scores: List[float] = []
        predictions: List[str] = []

        for name, variant_img in variants_dict.items():
            res = predict_fn(variant_img)
            score = float(res.get("composite_score", 0.5))
            pred = str(res.get("prediction", "Inconclusive"))
            conf = float(res.get("confidence", 0.5))

            scores.append(score)
            predictions.append(pred)

            variant_predictions.append(
                VariantPrediction(
                    variant_name=name.capitalize(),
                    composite_score=round(score, 4),
                    prediction=pred,
                    confidence=round(conf, 4),
                )
            )

        # Calculate deviation across original, resized, and compressed versions
        variance = float(np.var(scores))
        max_delta = float(np.max(scores) - np.min(scores))

        # Check if classification flipped
        unique_preds = set(predictions)
        label_flipped = len(unique_preds) > 1 and ("Possibly Fake" in unique_preds and "Authentic / Real" in unique_preds)

        if label_flipped or max_delta >= 0.22:
            status = "UNSTABLE"
            is_stable = False
            recommendation = (
                "Prediction changed significantly after transformation (compression / resizing). "
                "Cues are sensitive to image encoding quality. Manual forensic review recommended."
            )
        elif max_delta >= 0.12:
            status = "MODERATELY STABLE"
            is_stable = True
            recommendation = (
                "Minor score fluctuations detected across transformations, but overall classification "
                "remains consistent. Suitable for automated reporting with standard confidence margin."
            )
        else:
            status = "STABLE"
            is_stable = True
            recommendation = (
                "Highly resilient prediction: Model outputs remain virtually identical across original, "
                "rescaled, and compressed versions."
            )

        return StabilityResult(
            status=status,
            score_variance=round(variance, 4),
            max_delta=round(max_delta, 4),
            variants=variant_predictions,
            recommendation=recommendation,
            is_stable=is_stable,
        )
