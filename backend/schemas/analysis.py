"""Schemas for jobs, uploads, and statuses."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class MediaUploadResponse(BaseModel):
    """Response returned when a file is uploaded."""
    job_id: str = Field(..., description="Unique job identifier")
    status: JobStatus = Field(JobStatus.QUEUED, description="Current job status")
    media_type: str = Field(..., description="'image' or 'video'")
    filename: str = Field(..., description="Uploaded filename")
    message: str = "Analysis job queued successfully."


class JobStatusResponse(BaseModel):
    """Response for querying job progress."""
    job_id: str
    status: JobStatus
    progress: int = Field(..., ge=0, le=100, description="Completion percentage")
    current_step: Optional[str] = None
    error: Optional[str] = None
