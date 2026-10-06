"""Analysis status and result endpoints."""

from fastapi import APIRouter, HTTPException
from backend.job_store import job_store
from backend.schemas.analysis import JobStatusResponse, JobStatus

router = APIRouter()


@router.get("/analysis/{job_id}", response_model=JobStatusResponse)
@router.get("/analysis/{job_id}/status", response_model=JobStatusResponse)
async def get_analysis_status(job_id: str):
    """Retrieve the progress and processing status of an analysis job."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        progress=job["progress"],
        current_step=job.get("current_step"),
        error=job.get("error"),
    )


@router.get("/analysis/{job_id}/result")
@router.get("/analysis/{job_id}/results")
async def get_analysis_result(job_id: str):
    """Retrieve full Tri-View predictions, confidence, evidence, and stability breakdown."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    if job["status"] == JobStatus.FAILED:
        raise HTTPException(status_code=500, detail=f"Job failed: {job.get('error')}")

    if job["status"] != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=202,
            detail=f"Analysis is still {job['status']} ({job['progress']}%).",
        )

    return job["result"]
