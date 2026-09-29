"""Upload endpoint for media ingestion and job dispatch."""

import os
import shutil
import threading
import uuid
from fastapi import APIRouter, File, HTTPException, UploadFile
from backend.schemas.analysis import MediaUploadResponse, JobStatus
from backend.job_store import job_store
from backend.services.image_service import ImageAnalysisService
from backend.services.video_service import VideoAnalysisService
from preprocessing.image import ImagePreprocessor, ALLOWED_IMAGE_EXTENSIONS
from preprocessing.video import ALLOWED_VIDEO_EXTENSIONS

router = APIRouter()
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

image_service = ImageAnalysisService()
video_service = VideoAnalysisService()


def process_media_background(job_id: str, file_path: str, media_type: str, original_filename: str):
    """Background task to run deepfake detection pipelines."""
    try:
        job_store.update_progress(job_id, 10, "Initializing ML inference streams...")
        if media_type == "image":
            image_rgb = ImagePreprocessor.load_image_rgb(file_path)
            res = image_service.analyze_image(image_rgb, job_id=job_id, media_name=original_filename)
            job_store.complete_job(job_id, res)
        else:
            def on_progress(pct: int, msg: str):
                job_store.update_progress(job_id, pct, msg)

            res = video_service.analyze_video(file_path, job_id=job_id, progress_callback=on_progress)
            job_store.complete_job(job_id, res)
    except Exception as e:
        job_store.fail_job(job_id, str(e))


@router.post("/media", response_model=MediaUploadResponse)
async def upload_media(file: UploadFile = File(...)):
    """Upload an image or video file for deepfake forensics analysis."""
    filename = file.filename or "media_upload"
    ext = os.path.splitext(filename)[1].lower()

    if ext in ALLOWED_IMAGE_EXTENSIONS:
        media_type = "image"
    elif ext in ALLOWED_VIDEO_EXTENSIONS:
        media_type = "video"
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Allowed: images {ALLOWED_IMAGE_EXTENSIONS}, videos {ALLOWED_VIDEO_EXTENSIONS}",
        )

    job_id = str(uuid.uuid4())[:8]
    safe_name = f"{job_id}_{filename}"
    saved_path = os.path.join(UPLOAD_DIR, safe_name)

    # Save uploaded stream
    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    job_store.create_job(job_id=job_id, media_type=media_type, filename=filename)

    # Launch processing in background thread
    worker = threading.Thread(
        target=process_media_background,
        args=(job_id, saved_path, media_type, filename),
        daemon=True,
    )
    worker.start()

    return MediaUploadResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        media_type=media_type,
        filename=filename,
        message="Media uploaded successfully. Analysis job has started.",
    )


@router.post("/samples/run/{sample_type}", response_model=MediaUploadResponse)
async def run_preset_sample(sample_type: str):
    """Run detection on built-in seminar preset fixtures."""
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
        raise HTTPException(status_code=400, detail=f"Unknown sample preset '{sample_type}'. Allowed: authentic, synthetic, video")

    job_id = str(uuid.uuid4())[:8]
    job_store.create_job(job_id=job_id, media_type=media_type, filename=filename)

    worker = threading.Thread(
        target=process_media_background,
        args=(job_id, path, media_type, filename),
        daemon=True,
    )
    worker.start()

    return MediaUploadResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        media_type=media_type,
        filename=filename,
        message=f"Preset fixture '{sample_type}' queued successfully.",
    )
