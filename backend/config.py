"""DeepGuard AI - Centralized Application Configuration."""

import os
from pathlib import Path
from typing import Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class Settings:
    """Application settings, file upload constraints, and forensic thresholds."""

    # Paths
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_DIR: Path = PROJECT_ROOT / "data"
    UPLOAD_DIR: Path = PROJECT_ROOT / "uploads"
    CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
    FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
    DB_PATH: Path = PROJECT_ROOT / "data" / "deepguard.db"

    # Upload Constraints
    MAX_IMAGE_SIZE_BYTES: int = 50 * 1024 * 1024       # 50 MB
    MAX_VIDEO_SIZE_BYTES: int = 500 * 1024 * 1024     # 500 MB
    MAX_IMAGE_DIMENSION: int = 4096

    ALLOWED_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ALLOWED_IMAGE_MIMES: Set[str] = {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/x-ms-bmp",
    }

    ALLOWED_VIDEO_EXTENSIONS: Set[str] = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    ALLOWED_VIDEO_MIMES: Set[str] = {
        "video/mp4",
        "video/quicktime",
        "video/x-msvideo",
        "video/x-matroska",
        "video/webm",
        "application/octet-stream", # Some browsers send this for mkv/webm
    }

    # Video Decimation Limits
    VIDEO_TARGET_FPS: float = 2.5
    VIDEO_MAX_FRAMES: int = 30
    VIDEO_MIN_FRAMES: int = 6

    # Video decision thresholds.
    AUTHENTIC_THRESHOLD: float = 0.38
    FAKE_THRESHOLD: float = 0.62

    # Image-only cutoffs from the identity-disjoint validation split (16 samples per class).
    IMAGE_AUTHENTIC_THRESHOLD: float = 0.3021
    IMAGE_FAKE_THRESHOLD: float = 0.3611

    # Stability Thresholds
    STABILITY_DELTA_STABLE: float = 0.12
    STABILITY_DELTA_MODERATE: float = 0.22

    # Configurable image fusion weights.
    IMAGE_SPATIAL_WEIGHT: float = 0.75
    IMAGE_FREQUENCY_WEIGHT: float = 0.25

    VIDEO_SPATIAL_WEIGHT: float = 0.40
    VIDEO_TEMPORAL_WEIGHT: float = 0.35
    VIDEO_FREQUENCY_WEIGHT: float = 0.25

    # Storage & Cleanup
    CLEANUP_TEMP_UPLOADS: bool = False  # Set to True if uploads should be deleted after processing

# Ensure directories exist
settings = Settings()
os.makedirs(settings.DATA_DIR, exist_ok=True)
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.CHECKPOINTS_DIR, exist_ok=True)
