"""Comprehensive tests for production-quality rebuild: upload validation, database, history, and reports."""

import io
import os
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.config import settings
from backend.database import db_manager
from backend.services.image_service import ImageAnalysisService
from backend.services.video_service import VideoAnalysisService
from preprocessing.image import ImagePreprocessor
from preprocessing.video import VideoPreprocessor
import numpy as np

client = TestClient(app)


def test_upload_empty_file_rejected():
    """Verify empty 0-byte file is rejected with 400."""
    response = client.post(
        "/api/v1/media",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_unsupported_file_rejected():
    """Verify unsupported extension is rejected with 400."""
    response = client.post(
        "/api/v1/media",
        files={"file": ("malicious.exe", b"fake binary content", "application/x-msdownload")},
    )
    assert response.status_code == 400
    assert "unsupported" in response.json()["detail"].lower()


def test_upload_corrupted_image_rejected():
    """Verify non-image bytes named .jpg are rejected by image header validation."""
    response = client.post(
        "/api/v1/media",
        files={"file": ("corrupted.jpg", b"This is not a valid JPEG image header", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "corrupted" in response.json()["detail"].lower() or "unreadable" in response.json()["detail"].lower()


def test_upload_oversized_file_rejected(monkeypatch):
    """Verify file exceeding size limit is rejected."""
    # Temporarily set MAX_IMAGE_SIZE_BYTES to 100 bytes for testing
    monkeypatch.setattr(settings, "MAX_IMAGE_SIZE_BYTES", 100)

    large_dummy_bytes = b"X" * 200
    response = client.post(
        "/api/v1/media",
        files={"file": ("toolarge.jpg", large_dummy_bytes, "image/jpeg")},
    )
    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"].lower()


def test_upload_valid_sample_image():
    """Verify valid sample image initiates job successfully."""
    sample_path = "samples/sample_authentic.jpg"
    assert os.path.exists(sample_path)

    with open(sample_path, "rb") as f:
        response = client.post(
            "/api/v1/media",
            files={"file": ("sample_test.jpg", f, "image/jpeg")},
        )
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "queued"
    assert data["media_type"] == "image"


def test_database_manager_crud_lifecycle():
    """Verify SQLite database record creation, progress update, completion, and retrieval."""
    test_id = "test_crud_01"
    db_manager.create_record(
        job_id=test_id,
        filename="test_file.png",
        media_type="image",
        file_size_bytes=1024,
    )

    rec = db_manager.get_record(test_id)
    assert rec is not None
    assert rec["filename"] == "test_file.png"
    assert rec["status"] == "queued"

    db_manager.update_progress(test_id, 45, "Checking visual patterns...")
    rec2 = db_manager.get_record(test_id)
    assert rec2["progress"] == 45
    assert rec2["status"] == "processing"

    sample_result = {
        "prediction": "Likely Real",
        "confidence": 85.5,
        "raw_score": 0.22,
        "summary_explanation": "Test explanation",
    }
    db_manager.complete_record(
        job_id=test_id,
        result=sample_result,
        verdict="Likely Real",
        confidence=85.5,
        raw_score=0.22,
        summary_explanation="Test explanation",
    )

    rec3 = db_manager.get_record(test_id)
    assert rec3["status"] == "completed"
    assert rec3["progress"] == 100
    assert rec3["verdict"] == "Likely Real"
    assert rec3["result"]["prediction"] == "Likely Real"

    # Clean up test record
    deleted = db_manager.delete_record(test_id)
    assert deleted is True
    assert db_manager.get_record(test_id) is None


def test_history_api_endpoints():
    """Verify /api/v1/history returns records and allows querying details."""
    response = client.get("/api/v1/history")
    assert response.status_code == 200
    data = response.json()
    assert "count" in data
    assert "history" in data
    assert isinstance(data["history"], list)


def test_image_service_checks_structure():
    """Verify ImageAnalysisService returns the 3 structured checks and plain language findings."""
    service = ImageAnalysisService()
    dummy_img = np.ones((224, 224, 3), dtype=np.uint8) * 128

    progress_log = []
    def on_prog(pct, msg):
        progress_log.append((pct, msg))

    res = service.analyze_image(dummy_img, job_id="test_img_01", media_name="test.jpg", progress_callback=on_prog)

    assert "prediction" in res
    assert res["prediction"] in ["Likely Real", "Possibly Fake", "Inconclusive"]
    assert "checks" in res
    assert "visual" in res["checks"]
    assert "pattern" in res["checks"]
    assert "movement" in res["checks"]
    assert "stability" in res
    assert "technical_details" in res
    assert len(progress_log) > 0


def test_reports_api_json_and_html():
    """Verify report generation endpoints produce actual result data in JSON and HTML format."""
    # Create and complete a dummy job in db
    test_id = "test_rep_01"
    dummy_res = {
        "prediction": "Likely Real",
        "confidence": 88.0,
        "confidence_percentage": "88.0%",
        "raw_score": 0.18,
        "summary_explanation": "All visual and frequency checks passed within nominal authentic bounds.",
        "checks": {
            "visual": {"name": "Visual Check", "status": "Nominal", "score": 0.15, "summary": "Clean borders."},
            "pattern": {"name": "Image Pattern Check", "status": "Nominal", "score": 0.21, "summary": "1/f decay."},
        },
        "stability": {"status": "STABLE", "explanation": "Consistent across perturbations."},
    }
    db_manager.create_record(test_id, "authentic_sample.jpg", "image", 2048)
    db_manager.complete_record(test_id, dummy_res, "Likely Real", 88.0, 0.18)

    # 1. JSON download endpoint
    json_resp = client.get(f"/api/v1/reports/{test_id}/download")
    assert json_resp.status_code == 200
    assert json_resp.headers["content-type"] == "application/json"
    data = json_resp.json()
    assert data["prediction"] == "Likely Real"
    assert data["confidence"] == 88.0

    # 2. HTML printable endpoint
    html_resp = client.get(f"/api/v1/reports/{test_id}/html")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    assert "DEEPGUARD AI" in html_resp.text
    assert "authentic_sample.jpg" in html_resp.text
    assert "Likely Real" in html_resp.text

    # Cleanup
    db_manager.delete_record(test_id)
