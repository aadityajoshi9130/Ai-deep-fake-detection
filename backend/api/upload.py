"""Upload endpoint for media ingestion, validation, and background job dispatch."""

import hashlib
import json
import os
import shutil
import threading
import uuid
import logging
from typing import Any, Dict, Optional
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image
from backend.config import settings
from backend.schemas.analysis import MediaUploadResponse, JobStatus
from backend.job_store import job_store
from backend.services.image_service import ImageAnalysisService
from backend.services.video_service import VideoAnalysisService
from preprocessing.image import ImagePreprocessor
from preprocessing.video import VideoPreprocessor

logger = logging.getLogger("deepguard.upload")
logger.setLevel(logging.INFO)
router = APIRouter()

image_service = ImageAnalysisService()
video_service = VideoAnalysisService()


def _image_file_diagnostics(
    file_path: str,
    original_filename: str,
    request_id: str,
) -> Dict[str, Any]:
    digest = hashlib.sha256()
    with open(file_path, "rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)

    with Image.open(file_path) as image:
        width, height = image.size
        image_format = image.format

    extension = os.path.splitext(original_filename)[1].lower()[:16]
    return {
        "request_id": request_id,
        "filename": f"<redacted>{extension}",
        "file_size_bytes": os.path.getsize(file_path),
        "file_sha256": digest.hexdigest(),
        "image_width": width,
        "image_height": height,
        "image_format": image_format,
    }


def process_media_background(
    job_id: str,
    file_path: str,
    media_type: str,
    original_filename: str,
    request_id: Optional[str] = None,
):
    """Background task to run forensic inference pipelines with real progress callbacks."""
    try:
        request_id = request_id or uuid.uuid4().hex

        def on_progress(pct: int, msg: str):
            job_store.update_progress(job_id, pct, msg)

        on_progress(10, "Validating file integrity...")

        if media_type == "image":
            diagnostic_context = _image_file_diagnostics(
                file_path,
                original_filename,
                request_id,
            )
            logger.info("image_upload_diagnostics=%s", json.dumps(diagnostic_context, sort_keys=True))
            image_rgb = ImagePreprocessor.load_image_rgb(file_path)
            res = image_service.analyze_image(
                image_rgb,
                job_id=job_id,
                media_name=original_filename,
                progress_callback=on_progress,
                diagnostic_context=diagnostic_context,
            )
            job_store.complete_job(job_id, res)
        else:
            res = video_service.analyze_video(
                file_path,
                job_id=job_id,
                progress_callback=on_progress,
            )
            job_store.complete_job(job_id, res)

    except Exception as e:
        logger.error(f"Error analyzing {media_type} job {job_id}: {str(e)}", exc_info=True)
        job_store.fail_job(job_id, str(e))
    finally:
        if settings.CLEANUP_TEMP_UPLOADS and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass


@router.post("/media", response_model=MediaUploadResponse)
@router.post("/upload", response_model=MediaUploadResponse)
async def upload_media(file: UploadFile = File(...)):
    """Upload an image or video file for deepfake analysis with strict input validation."""
    raw_filename = file.filename or "media_upload"
    # Prevent path traversal
    filename = os.path.basename(raw_filename)
    ext = os.path.splitext(filename)[1].lower()
    content_type = (file.content_type or "").lower()

    # 1. Extension and media type detection
    if ext in settings.ALLOWED_IMAGE_EXTENSIONS:
        media_type = "image"
        max_size = settings.MAX_IMAGE_SIZE_BYTES
    elif ext in settings.ALLOWED_VIDEO_EXTENSIONS:
        media_type = "video"
        max_size = settings.MAX_VIDEO_SIZE_BYTES
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Allowed image formats: {sorted(list(settings.ALLOWED_IMAGE_EXTENSIONS))}; "
                f"Allowed video formats: {sorted(list(settings.ALLOWED_VIDEO_EXTENSIONS))}."
            ),
        )

    # 2. Generate safe UUID filename
    job_id = str(uuid.uuid4())[:8]
    request_id = uuid.uuid4().hex
    safe_disk_filename = f"{job_id}_{filename}"
    saved_path = os.path.join(str(settings.UPLOAD_DIR), safe_disk_filename)

    # 3. Stream upload with size validation
    file_size = 0
    try:
        with open(saved_path, "wb") as buffer:
            chunk_size = 1024 * 1024  # 1MB chunks
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > max_size:
                    buffer.close()
                    if os.path.exists(saved_path):
                        os.remove(saved_path)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size ({max_size / (1024*1024):.0f}MB).",
                    )
                buffer.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        if os.path.exists(saved_path):
            os.remove(saved_path)
        logger.error(f"Upload write failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded file.")

    # 4. Check for empty files
    if file_size == 0:
        if os.path.exists(saved_path):
            os.remove(saved_path)
        raise HTTPException(status_code=400, detail="The uploaded file is empty (0 bytes).")

    # 5. Fast header check for images to catch corrupted or deceptive files early
    if media_type == "image":
        valid, msg = ImagePreprocessor.validate_file(saved_path)
        if not valid:
            if os.path.exists(saved_path):
                os.remove(saved_path)
            raise HTTPException(status_code=400, detail=msg)
    else:
        valid, msg = VideoPreprocessor.validate_file(saved_path)
        if not valid:
            if os.path.exists(saved_path):
                os.remove(saved_path)
            raise HTTPException(status_code=400, detail=msg)

    # 6. Initialize job in database
    job_store.create_job(
        job_id=job_id,
        media_type=media_type,
        filename=filename,
        file_size_bytes=file_size,
    )

    # 7. Dispatch background worker thread
    worker = threading.Thread(
        target=process_media_background,
        args=(job_id, saved_path, media_type, filename, request_id),
        daemon=True,
    )
    worker.start()

    return MediaUploadResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        media_type=media_type,
        filename=filename,
        message="File received. Analysis has been queued.",
    )


@router.post("/samples/run/{sample_type}", response_model=MediaUploadResponse)
async def run_preset_sample(sample_type: str):
    """Run detection on built-in test fixtures for seminar verification."""
    from samples.sample_generator import (
        generate_sample_authentic_image,
        generate_sample_synthetic_image,
        generate_sample_video,
    )

    if sample_type == "authentic":
        path = generate_sample_authentic_image()
        media_type = "image"
        filename = "sample_authentic.jpg"
    elif sample_type == "synthetic":
        path = generate_sample_synthetic_image()
        media_type = "image"
        filename = "sample_synthetic.jpg"
    elif sample_type == "video":
        path = generate_sample_video()
        media_type = "video"
        filename = "sample_video.mp4"
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown sample preset '{sample_type}'. Allowed: authentic, synthetic, video",
        )

    file_size = os.path.getsize(path) if os.path.exists(path) else 0
    job_id = str(uuid.uuid4())[:8]
    request_id = uuid.uuid4().hex
    job_store.create_job(
        job_id=job_id,
        media_type=media_type,
        filename=filename,
        file_size_bytes=file_size,
    )

    worker = threading.Thread(
        target=process_media_background,
        args=(job_id, path, media_type, filename, request_id),
        daemon=True,
    )
    worker.start()

    return MediaUploadResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        media_type=media_type,
        filename=filename,
        message="Preset media queued for analysis.",
    )
