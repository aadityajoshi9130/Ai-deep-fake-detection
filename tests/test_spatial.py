"""Unit tests for Spatial Analysis Stream and Feature Extractors."""

import numpy as np
import pytest
from ml.spatial.model import SpatialFeatureExtractor, SpatialCNNBackbone
from ml.spatial.inference import SpatialDetector, SpatialResult
from preprocessing.face import FaceDetector


def test_spatial_feature_extractor():
    """Verify boundary discontinuity and texture metrics."""
    extractor = SpatialFeatureExtractor()

    # Image with clean boundary
    clean_crop = np.ones((100, 100, 3), dtype=np.uint8) * 128
    score_clean = extractor.compute_boundary_discontinuity(clean_crop)
    assert 0.0 <= score_clean <= 1.0

    # Image with sharp boundary discoloration seam
    seam_crop = clean_crop.copy()
    seam_crop[:15, :] = 20
    seam_crop[-15:, :] = 20
    score_seam = extractor.compute_boundary_discontinuity(seam_crop)
    assert score_seam > score_clean


def test_spatial_detector_inference():
    """Verify SpatialDetector runs forward pass and outputs valid activation map."""
    detector = SpatialDetector(device="cpu")
    crop = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    res = detector.analyze_crop(crop)
    assert isinstance(res, SpatialResult)
    assert 0.0 <= res.spatial_score <= 1.0
    assert res.activation_map.shape == (224, 224)
    assert np.all(res.activation_map >= 0.0) and np.all(res.activation_map <= 1.0)


def test_face_detector_fallback():
    """Verify FaceDetector handles images with and without faces cleanly."""
    detector = FaceDetector(target_size=(224, 224))

    # Blank image (triggers fallback gracefully)
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    faces = detector.detect_faces(blank)
    assert len(faces) >= 1
    assert faces[0].is_fallback is True
    assert faces[0].aligned_crop.shape == (224, 224, 3)
