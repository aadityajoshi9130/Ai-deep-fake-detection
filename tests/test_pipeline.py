"""End-to-End Pipeline, ModelFactory, and Serialization Tests."""

import json
import os
import cv2
import numpy as np
import pytest
import torch

from src.models import ModelFactory
from src.fusion import TriViewFusion
from src.evaluation import ForensicMetrics, ExpectedCalibrationError
from backend.services.image_service import ImageAnalysisService
from backend.services.video_service import VideoAnalysisService
from preprocessing.face import FaceDetectionResult


def test_model_factory_and_tensor_contracts():
    """Verify all supported backbones instantiate and pass tensor contracts."""
    for model_name in ["custom_cnn", "efficientnet_b0", "resnet18"]:
        model = ModelFactory.create_model(model_name, pretrained=False)
        verification = ModelFactory.verify_forward_pass(model, batch_size=2)
        assert verification["status"] == "verified"
        assert verification["logits_shape"] == [2, 1]
        assert len(verification["embedding_shape"]) == 2
        assert len(verification["feat_map_shape"]) == 4


def test_image_pipeline_end_to_end_on_fixture():
    """Verify end-to-end image service on a labeled local face sample."""
    sample_path = "data/raw/real/person_01_authentic_v1.jpg"
    assert os.path.exists(sample_path)

    img_bgr = cv2.imread(sample_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    service = ImageAnalysisService()
    res = service.analyze_image(img_rgb, media_name="sample-authentic.jpg")

    assert "prediction" in res
    assert "analysis" in res
    assert "stability" in res
    assert "evidence" in res
    assert res["analysis"]["spatial"] is not None
    assert res["analysis"]["frequency"] is not None
    assert res["analysis"]["temporal"] is None  # Image mode


def test_image_without_reliably_detected_face_returns_unavailable_evidence(monkeypatch):
    """Do not assign fallback crops fixed forensic scores or a decisive verdict."""
    service = ImageAnalysisService()
    fallback_crop = np.zeros((224, 224, 3), dtype=np.uint8)
    fallback = FaceDetectionResult(
        bbox=(0, 0, 224, 224),
        confidence=0.50,
        face_crop=fallback_crop,
        aligned_crop=fallback_crop,
        is_fallback=True,
        fallback_status=True,
    )
    monkeypatch.setattr(service.face_detector, "detect_faces", lambda *_args, **_kwargs: [fallback])
    monkeypatch.setattr(
        service.spatial_detector,
        "analyze_crop",
        lambda *_args, **_kwargs: pytest.fail("Spatial inference must not run without a reliable face."),
    )

    result = service.analyze_image(
        np.zeros((224, 224, 3), dtype=np.uint8),
        diagnostic_context={"request_id": "no-face-test"},
    )

    assert result["label"] == "inconclusive"
    assert result["raw_score"] is None
    assert result["analysis"]["spatial"] is None
    assert result["checks"]["visual"]["score"] is None
    assert result["checks"]["pattern"]["score"] is None
    assert result["evidence"]["face_detected"] is False
    assert result["inconclusive_reason"]


def test_image_stability_becomes_unavailable_when_variant_loses_face(monkeypatch):
    """Keep a valid base result when a transformed variant lacks a reliable face."""
    sample_path = "data/raw/real/person_01_authentic_v1.jpg"
    assert os.path.exists(sample_path)

    img_bgr = cv2.imread(sample_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    service = ImageAnalysisService()
    face_crop = cv2.resize(img_rgb[40:200, 40:200], (224, 224))
    usable_face = FaceDetectionResult(
        bbox=(40, 40, 160, 160),
        confidence=0.90,
        face_crop=face_crop,
        aligned_crop=face_crop,
        is_fallback=False,
        fallback_status=False,
    )
    fallback_face = FaceDetectionResult(
        bbox=(0, 0, 224, 224),
        confidence=0.50,
        face_crop=face_crop,
        aligned_crop=face_crop,
        is_fallback=True,
        fallback_status=True,
    )
    detection_calls = 0

    def detect_faces(*_args, **_kwargs):
        nonlocal detection_calls
        detection_calls += 1
        return [usable_face] if detection_calls == 1 else [fallback_face]

    monkeypatch.setattr(service.face_detector, "detect_faces", detect_faces)
    result = service.analyze_image(
        img_rgb,
        diagnostic_context={"request_id": "stability-no-face-variant"},
    )

    assert result["raw_score"] is not None
    assert result["stability"]["status"] == "NOT AVAILABLE"
    assert result["stability"]["max_delta"] is None
    assert result["stability"]["variants"] == []
    assert "reliable face" in result["stability"]["explanation"]


def test_video_pipeline_end_to_end_on_fixture():
    """Verify end-to-end video service on sample video fixture."""
    video_path = "samples/sample_video.mp4"
    assert os.path.exists(video_path)

    service = VideoAnalysisService()
    res = service.analyze_video(video_path)

    assert "prediction" in res
    assert "analysis" in res
    assert "timeline" in res
    assert "suspicious_frames" in res
    assert res["analysis"]["temporal"] is not None
    assert len(res["timeline"]) > 0


def test_forensic_metrics_without_fabrication():
    """Verify metrics calculation handles empty and real evaluation arrays without fabricating."""
    # Empty inputs
    empty_res = ForensicMetrics.calculate_metrics(np.array([]), np.array([]))
    assert empty_res["accuracy"] == "NOT AVAILABLE — REQUIRES LABELED TEST DATA"

    # Synthetic ground truth & predictions
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.85, 0.9, 0.15, 0.7, 0.4, 0.8])
    metrics = ForensicMetrics.calculate_metrics(y_true, y_prob, threshold=0.5)

    assert metrics["total_samples"] == 8
    assert isinstance(metrics["f1"], float)
    assert isinstance(metrics["roc_auc"], float)
    assert 0.0 <= metrics["false_positive_rate"] <= 1.0
    assert 0.0 <= metrics["false_negative_rate"] <= 1.0


def test_json_serializability_of_results():
    """Verify analysis payload is cleanly serializable to JSON without raw ndarray crashes."""
    service = ImageAnalysisService()
    img = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
    res = service.analyze_image(img)

    # Remove in-memory binary cv2 objects for serialization check
    payload = {k: v for k, v in res.items() if k != "vis_assets"}
    serialized = json.dumps(payload, default=str)
    assert len(serialized) > 100
    deserialized = json.loads(serialized)
    assert deserialized["job_id"] == res["job_id"]
