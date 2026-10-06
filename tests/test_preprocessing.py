"""Unit tests for Face Preprocessing, Bounding Box, Alignment, and Fallback Handling."""

import cv2
import numpy as np
import pytest
from preprocessing.face import FaceDetector, FaceDetectionResult
from preprocessing.image import ImagePreprocessor


def test_face_detector_initialization():
    """Verify detector initializes with target size and margin parameters."""
    detector = FaceDetector(target_size=(224, 224), margin=0.20)
    assert detector.target_size == (224, 224)
    assert detector.margin == 0.20


def test_face_detection_metadata_provenance():
    """Verify detection result contains full metadata tracking without silent fallback masquerading."""
    detector = FaceDetector(target_size=(224, 224), margin=0.20)
    # Synthetic face image with skin ellipse
    img = np.ones((400, 400, 3), dtype=np.uint8) * 40
    cv2.ellipse(img, (200, 200), (80, 110), 0, 0, 360, (180, 140, 120), -1)

    faces = detector.detect_faces(img, max_faces=1)
    assert len(faces) == 1
    face = faces[0]

    assert isinstance(face, FaceDetectionResult)
    assert face.aligned_crop.shape == (224, 224, 3)
    meta = face.metadata

    assert "detector_used" in meta
    assert "bounding_box" in meta
    assert "alignment_status" in meta
    assert "fallback_status" in meta
    assert "crop_dimensions" in meta
    assert meta["crop_dimensions"] == [224, 224, 3]


def test_fallback_crop_when_no_face_present():
    """Verify fallback mechanism engages when given a blank or textureless image."""
    detector = FaceDetector(target_size=(224, 224))
    black_img = np.zeros((300, 300, 3), dtype=np.uint8)

    faces = detector.detect_faces(black_img, max_faces=1)
    assert len(faces) == 1
    fallback = faces[0]

    assert fallback.is_fallback is True
    assert fallback.detector_used == "center_fallback"
    assert fallback.alignment_status == "unaligned_fallback"
    assert fallback.metadata["fallback_status"] is True
    assert fallback.aligned_crop.shape == (224, 224, 3)


def test_image_preprocessor_perturbations():
    """Verify perturbation dictionary generates all required variants."""
    img = np.random.randint(0, 255, (250, 250, 3), dtype=np.uint8)
    variants = ImagePreprocessor.create_perturbed_versions(img)

    assert "original" in variants
    assert "resized" in variants
    assert "compressed" in variants
    for name, v in variants.items():
        assert v.ndim == 3
        assert v.size > 0
