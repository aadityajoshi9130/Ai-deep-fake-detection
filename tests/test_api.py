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


def test_dataset_model_and_training_status_endpoints():
    dataset = client.get("/api/v1/status/dataset")
    models = client.get("/api/v1/status/models")
    training = client.get("/api/v1/status/training")

    assert dataset.status_code == models.status_code == training.status_code == 200
    dataset_data = dataset.json()
    assert set(dataset_data["sample_counts"]) == {
        "image_real", "image_fake", "video_real", "video_fake"
    }
    assert isinstance(dataset_data["ready_for_training"], bool)
    assert set(models.json()) == {"spatial", "temporal", "frequency"}
    assert set(training.json()) == {"image", "video"}
    evaluation = client.get("/api/v1/evaluation/image")
    assert evaluation.status_code in {200, 404}
    if evaluation.status_code == 200:
        assert evaluation.json()["available"] is True
        assert "test_metrics" in evaluation.json()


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


def test_privacy_policy_page():
    """Verify /privacy-policy serves the Privacy Policy."""
    response = client.get("/privacy-policy")
    assert response.status_code == 200
    assert "Privacy Policy" in response.text
    assert "DeepGuard AI" in response.text


def test_terms_page():
    """Verify /terms serves the Terms and Conditions."""
    response = client.get("/terms")
    assert response.status_code == 200
    assert "Terms and Conditions" in response.text


def test_robots_and_sitemap():
    """Verify /robots.txt and /sitemap.xml endpoints."""
    robots_resp = client.get("/robots.txt")
    assert robots_resp.status_code == 200
    assert "User-agent:" in robots_resp.text

    sitemap_resp = client.get("/sitemap.xml")
    assert sitemap_resp.status_code == 200
    assert "<urlset" in sitemap_resp.text


def test_custom_404_handler():
    """Verify 404 handling: branded HTML for pages, JSON for /api/."""
    html_resp = client.get("/non-existent-page")
    assert html_resp.status_code == 404
    assert "Page not found" in html_resp.text

    api_resp = client.get("/api/v1/non-existent-endpoint")
    assert api_resp.status_code == 404
    assert api_resp.json() == {"detail": "Not Found"}


def test_security_headers():
    """Verify production security headers are attached to responses."""
    response = client.get("/")
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("x-frame-options") == "SAMEORIGIN"
    assert "default-src" in response.headers.get("content-security-policy", "")

