"""History endpoint for querying past analysis sessions."""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from backend.job_store import job_store

router = APIRouter()


@router.get("/history")
async def list_history(
    limit: int = Query(50, ge=1, le=100),
):
    """Retrieve list of previous forensic analyses stored in local database."""
    records = job_store.list_history(limit=limit)
    return {
        "count": len(records),
        "history": records,
    }


@router.get("/history/{job_id}")
async def get_history_detail(job_id: str):
    """Retrieve full detail for a historical analysis job."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Analysis record '{job_id}' not found.")
    return job


@router.delete("/history/{job_id}")
async def delete_history_record(job_id: str):
    """Delete a past analysis record."""
    deleted = job_store.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Analysis record '{job_id}' not found.")
    return {"status": "success", "message": f"Record '{job_id}' deleted."}
