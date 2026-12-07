"""Prediction stability and perturbation robustness evaluation service."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence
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
    method: str
    thresholds: Dict[str, float]


class StabilityService:
    """Evaluates score and label changes under controlled media transformations."""

    @staticmethod
    def evaluate_image_stability(
        image_rgb: np.ndarray,
        predict_fn: Callable[[np.ndarray], Dict[str, float]],
        stable_threshold: float = 0.12,
        unstable_threshold: float = 0.22,
    ) -> StabilityResult:
        """Analyze original, resized, JPEG-compressed, and brightness-adjusted images."""
        variants = ImagePreprocessor.create_perturbed_versions(image_rgb)
        return StabilityService._evaluate_variants(
            variants, predict_fn, stable_threshold, unstable_threshold
        )

    @staticmethod
    def evaluate_video_stability(
        frames_rgb: Sequence[np.ndarray],
        predict_fn: Callable[[List[np.ndarray]], Dict[str, float]],
        stable_threshold: float = 0.12,
        unstable_threshold: float = 0.22,
    ) -> StabilityResult:
        """Analyze all sampled frames after resize, JPEG, and brightness transforms."""
        if not frames_rgb:
            raise ValueError("Video stability testing requires at least one decoded frame")

        variants: Dict[str, Any] = {"original": list(frames_rgb)}
        transformed = {name: [] for name in ("resized", "compressed", "brightness_adjusted")}
        for frame in frames_rgb:
            frame_variants = ImagePreprocessor.create_perturbed_versions(frame)
            for name in transformed:
                transformed[name].append(frame_variants[name])
        variants.update(transformed)
        return StabilityService._evaluate_variants(
            variants, predict_fn, stable_threshold, unstable_threshold
        )

    @staticmethod
    def _evaluate_variants(
        variants: Dict[str, Any],
        predict_fn: Callable,
        stable_threshold: float,
        unstable_threshold: float,
    ) -> StabilityResult:
        if not 0 <= stable_threshold < unstable_threshold:
            raise ValueError("Stability thresholds must satisfy 0 <= stable < unstable")

        variant_predictions: List[VariantPrediction] = []
        scores: List[float] = []
        predictions: List[str] = []
        variant_names = {
            "original": "Original",
            "resized": "Resized",
            "compressed": "JPEG compressed",
            "brightness_adjusted": "Brightness adjusted",
        }

        for name, variant in variants.items():
            result = predict_fn(variant)
            if not isinstance(result, dict) or not {
                "composite_score", "prediction", "confidence"
            }.issubset(result):
                raise ValueError(
                    "Stability predictor must return composite_score, prediction, and confidence"
                )
            score = float(result["composite_score"])
            prediction = str(result["prediction"])
            confidence = float(result["confidence"])
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Stability predictor returned an invalid score: {score}")
            if not prediction.strip() or not np.isfinite(confidence):
                raise ValueError("Stability predictor returned an invalid prediction or confidence")

            scores.append(score)
            predictions.append(prediction)
            variant_predictions.append(
                VariantPrediction(
                    variant_name=variant_names.get(name, name.replace("_", " ").title()),
                    composite_score=round(score, 4),
                    prediction=prediction,
                    confidence=round(confidence, 4),
                )
            )

        variance = float(np.var(scores))
        max_delta = float(np.max(scores) - np.min(scores))
        label_flipped = len({_prediction_class(value) for value in predictions}) > 1

        if label_flipped or max_delta >= unstable_threshold:
            status = "UNSTABLE"
            is_stable = False
            recommendation = (
                "The result changed under at least one tested transformation. "
                "Review the original and transformed evidence; stability does not establish correctness."
            )
        elif max_delta >= stable_threshold:
            status = "MODERATELY STABLE"
            is_stable = True
            recommendation = (
                "The score varied under tested transformations. Stability is a robustness check, "
                "not evidence that the underlying prediction is correct."
            )
        else:
            status = "STABLE"
            is_stable = True
            recommendation = (
                "The score and label remained consistent under tested transformations. "
                "This does not establish that the prediction is correct."
            )

        return StabilityResult(
            status=status,
            score_variance=round(variance, 4),
            max_delta=round(max_delta, 4),
            variants=variant_predictions,
            recommendation=recommendation,
            is_stable=is_stable,
            method=(
                "UNSTABLE if labels differ or max(score)-min(score) >= unstable threshold; "
                "MODERATELY STABLE if max(score)-min(score) >= stable threshold; otherwise STABLE."
            ),
            thresholds={
                "stable_score_range": stable_threshold,
                "unstable_score_range": unstable_threshold,
            },
        )


def _prediction_class(prediction: str) -> str:
    normalized = prediction.strip().lower()
    if "real" in normalized or "authentic" in normalized:
        return "real"
    if "fake" in normalized or "non-authentic" in normalized:
        return "fake"
    if "inconclusive" in normalized or "insufficient" in normalized:
        return "inconclusive"
    return normalized
