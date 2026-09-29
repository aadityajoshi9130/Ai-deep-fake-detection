"""Report generation and export endpoints."""

import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from backend.job_store import job_store
from backend.schemas.analysis import JobStatus

router = APIRouter()


@router.get("/reports/{job_id}/download")
async def download_report(job_id: str):
    """Download full forensic audit report in JSON format."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    if job["status"] != JobStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="Cannot export report: Job not completed yet.")

    result_data = job.get("result", {})
    report_json = json.dumps(result_data, indent=2)

    headers = {
        "Content-Disposition": f'attachment; filename="DeepGuard_Report_{job_id}.json"'
    }
    return Response(content=report_json, media_type="application/json", headers=headers)
