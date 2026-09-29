"""Integration tests for FastAPI endpoints."""

import os
from fastapi.testclient import TestClient
import pytest
from backend.main import app

client = TestClient(app)


def test_html_root_page():
    """Verify root endpoint serves the HTML5 web interface."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "DeepGuard" in response.text
    assert "Tri-View" in response.text


def test_api_info_endpoint():
    """Verify /api returns platform metadata and capabilities."""
    response = client.get("/api")
    assert response.status_code == 200
    data = response.json()
    assert data["platform"] == "DeepGuard AI"
    assert "capabilities" in data


def test_api_health():
    """Verify health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_api_sample_preset_run():
    """Verify seminar preset runner initiates job."""
    response = client.post("/api/v1/samples/run/authentic")
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["media_type"] == "image"


def test_api_image_upload_and_status():
    """Verify image upload initiates job and status can be queried."""
    sample_path = os.path.join(os.path.dirname(__file__), "..", "samples", "sample_authentic.jpg")
    if not os.path.exists(sample_path):
        pytest.skip("Sample image fixture not found.")

    with open(sample_path, "rb") as f:
        response = client.post(
            "/api/v1/media",
            files={"file": ("sample_authentic.jpg", f, "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["media_type"] == "image"

    job_id = data["job_id"]

    # Poll status
    status_resp = client.get(f"/api/v1/analysis/{job_id}")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["job_id"] == job_id
    assert status_data["status"] in ["queued", "processing", "completed"]
