"""Unit tests for Tri-View Feature Fusion and Stability Verification."""

import numpy as np
import pytest
from ml.fusion.fusion import TriViewFusionEngine, FusionResult
from backend.services.stability_service import StabilityService, StabilityResult


def test_triview_fusion_weights_and_confidence():
    """Verify calibrated fusion weights and nuanced prediction output."""
    engine = TriViewFusionEngine()

    # High anomaly input
    res_fake = engine.fuse(spatial_score=0.91, frequency_score=0.82, temporal_score=0.84, is_video=True)
    assert res_fake.prediction == "Possibly Fake"
    assert res_fake.label == "fake"
    assert res_fake.confidence >= 0.70
    assert "%" in res_fake.confidence_percentage

    # Low anomaly input
    res_real = engine.fuse(spatial_score=0.15, frequency_score=0.20, temporal_score=0.10, is_video=True)
    assert res_real.prediction == "Authentic / Real"
    assert res_real.label == "real"
    assert res_real.confidence >= 0.70

    # Image mode (no temporal)
    res_img = engine.fuse(spatial_score=0.88, frequency_score=0.75, is_video=False)
    assert res_img.weights_used["temporal"] == 0.0
    assert res_img.prediction == "Possibly Fake"


def test_stability_service_evaluation():
    """Verify stability testing identifies consistent vs unstable models."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 150

    # Dummy predictor that always yields identical outputs -> STABLE
    def stable_predictor(im):
        return {"composite_score": 0.85, "prediction": "Possibly Fake", "confidence": 0.88}

    res_stable = StabilityService.evaluate_image_stability(img, stable_predictor)
    assert isinstance(res_stable, StabilityResult)
    assert res_stable.status == "STABLE"
    assert res_stable.is_stable is True

    # Dummy predictor that swings radically -> UNSTABLE
    call_count = [0]
    def unstable_predictor(im):
        call_count[0] += 1
        score = 0.85 if call_count[0] % 2 == 1 else 0.15
        pred = "Possibly Fake" if score > 0.5 else "Authentic / Real"
        return {"composite_score": score, "prediction": pred, "confidence": 0.80}

    res_unstable = StabilityService.evaluate_image_stability(img, unstable_predictor)
    assert res_unstable.status == "UNSTABLE"
    assert res_unstable.is_stable is False


def test_src_tri_view_fusion_contract():
    """Verify new src.fusion.TriViewFusion output dictionary and prototype weights."""
    from src.fusion import TriViewFusion
    fusion = TriViewFusion()

    # Low anomaly
    out_real = fusion.fuse(spatial_score=0.15, frequency_score=0.20, is_video=False)
    d_real = out_real.to_dict()
    assert d_real["prediction"] == "AUTHENTIC"
    assert d_real["label"] == "authentic"
    assert d_real["weights_status"] == "PROTOTYPE FUSION WEIGHTS"
    assert d_real["confidence_status"] == "uncalibrated_heuristic"
    assert d_real["calibrated_confidence"] is None

    # High anomaly
    out_fake = fusion.fuse(spatial_score=0.85, frequency_score=0.80, temporal_score=0.90, is_video=True)
    d_fake = out_fake.to_dict()
    assert d_fake["prediction"] == "NON-AUTHENTIC"
    assert d_fake["label"] == "non_authentic"
    assert "temporal" in d_fake["available_streams"]
    assert d_fake["fusion_weights"]["temporal"] == 0.35

    # Ambiguous intermediate zone
    out_inconclusive = fusion.fuse(spatial_score=0.50, frequency_score=0.48, is_video=False)
    assert out_inconclusive.prediction == "INCONCLUSIVE"
