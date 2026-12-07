"""Unit tests for Spatial Analysis Stream and Feature Extractors."""

import numpy as np
import pytest
import torch
from ml.spatial.model import SpatialFeatureExtractor, SpatialCNNBackbone
from ml.spatial.inference import SpatialDetector, SpatialResult
from preprocessing.face import FaceDetector
from preprocessing.frames import FrameUtils
from preprocessing.image import ImagePreprocessor
from ml.frequency.inference import FrequencyDetector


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
    assert res.raw_logits is not None
    assert res.raw_probability is not None
    assert res.tensor_sha256 is not None


def test_spatial_detector_uses_full_frame_for_trained_model_input(monkeypatch, caplog):
    """Keep local face cues while matching the model's full-image training input."""
    detector = SpatialDetector(device="cpu")
    face_crop = np.full((224, 224, 3), 80, dtype=np.uint8)
    full_frame = np.full((320, 400, 3), 180, dtype=np.uint8)
    expected_tensor = FrameUtils.to_normalized_tensor(full_frame)
    captured = {}
    original_forward = detector.backbone.forward

    def capture_input(tensor):
        captured["tensor"] = tensor.detach().cpu().clone()
        return original_forward(tensor)

    monkeypatch.setattr(detector.backbone, "forward", capture_input)
    with caplog.at_level("INFO", logger="deepguard.inference"):
        result = detector.analyze_crop(
            face_crop,
            model_input=full_frame,
            request_id="input-contract-test",
        )

    torch.testing.assert_close(captured["tensor"], expected_tensor)
    assert result.model_input_shape == full_frame.shape
    assert result.tensor_sha256 is not None
    assert any("input-contract-test" in record.message for record in caplog.records)


def test_detectors_reject_empty_inputs_instead_of_returning_default_scores():
    detector = SpatialDetector(device="cpu")
    empty = np.empty((0, 0, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="non-empty RGB face crop"):
        detector.analyze_crop(empty)
    with pytest.raises(ValueError, match="non-empty RGB image"):
        FrequencyDetector().analyze_crop(empty)


def test_corrupted_image_is_rejected_before_inference(tmp_path):
    """Reject malformed image bytes instead of returning a score-shaped fallback."""
    corrupted = tmp_path / "corrupted.jpg"
    corrupted.write_bytes(b"not a decodable image")

    valid, message = ImagePreprocessor.validate_file(str(corrupted))

    assert not valid
    assert "corrupted" in message.lower() or "unreadable" in message.lower()


def test_face_detector_fallback():
    """Verify FaceDetector handles images with and without faces cleanly."""
    detector = FaceDetector(target_size=(224, 224))

    # Blank image (triggers fallback gracefully)
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    faces = detector.detect_faces(blank)
    assert len(faces) >= 1
    assert faces[0].is_fallback is True
    assert faces[0].aligned_crop.shape == (224, 224, 3)
