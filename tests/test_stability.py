"""Unit tests for Stability Verification and Perturbation Robustness Engine."""

import os
import cv2
import numpy as np
import pytest
from src.stability import StabilityVerificationEngine


def test_controlled_variants_generation():
    """Verify all 5 required perturbation variants are generated."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 128
    variants = StabilityVerificationEngine.generate_controlled_variants(img)

    assert "original" in variants
    assert "resize_0.6x" in variants
    assert "downscale_upscale" in variants
    assert "jpeg_q50" in variants
    assert "mild_blur" in variants
    assert len(variants) == 5


def test_stability_evaluation_report_schema(tmp_path):
    """Verify stability evaluation outputs compliant JSON report with all required fields."""
    img = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
    report_file = str(tmp_path / "stability_report.json")

    def mock_predict(im):
        return {
            "final_score": 0.25,
            "prediction": "AUTHENTIC",
            "spatial_score": 0.20,
            "frequency_score": 0.30,
        }

    rep = StabilityVerificationEngine.evaluate_stability(img, mock_predict, report_file)

    assert "status" in rep
    assert rep["status"] in {"STABLE", "MODERATELY_STABLE", "UNSTABLE"}
    assert "max_delta" in rep
    assert "score_variance" in rep
    assert "baseline_score" in rep
    assert "baseline_category" in rep
    assert "category_flipped" in rep
    assert "variants" in rep
    assert len(rep["variants"]) == 5
    assert os.path.exists(report_file)

    for v in rep["variants"]:
        assert "transformation" in v
        assert "score" in v
        assert "prediction" in v
        assert "score_delta" in v
        assert "category_changed" in v
