"""Hybrid Job Store and State Manager backed by persistent SQLite storage."""

import threading
from typing import Any, Dict, List, Optional
from backend.database import db_manager
from backend.schemas.analysis import JobStatus


class JobStore:
    """Thread-safe job registry backed by persistent SQLite storage."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.db = db_manager

    def create_job(self, job_id: str, media_type: str, filename: str, file_size_bytes: int = 0) -> None:
        with self._lock:
            job_data = {
                "job_id": job_id,
                "media_type": media_type,
                "filename": filename,
                "status": JobStatus.QUEUED,
                "progress": 0,
                "current_step": "File received",
                "result": None,
                "error": None,
            }
            self._jobs[job_id] = job_data
            self.db.create_record(
                job_id=job_id,
                filename=filename,
                media_type=media_type,
                file_size_bytes=file_size_bytes,
                status=JobStatus.QUEUED.value,
                current_step="File received",
            )

    def update_progress(self, job_id: str, progress: int, current_step: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = JobStatus.PROCESSING
                self._jobs[job_id]["progress"] = progress
                self._jobs[job_id]["current_step"] = current_step
            self.db.update_progress(job_id=job_id, progress=progress, current_step=current_step)

    def complete_job(self, job_id: str, result: Dict[str, Any]) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = JobStatus.COMPLETED
                self._jobs[job_id]["progress"] = 100
                self._jobs[job_id]["current_step"] = "Analysis complete"

            from backend.utils import numpy_to_base64_data_url

            # Package serializable base64 visual assets
            vis_data = {}
            if "vis_assets" in result:
                assets = result["vis_assets"]
                if "boxed_image" in assets and assets["boxed_image"] is not None:
                    vis_data["boxed_image"] = numpy_to_base64_data_url(assets["boxed_image"])
                if "face_crop" in assets and assets["face_crop"] is not None:
                    vis_data["face_crop"] = numpy_to_base64_data_url(assets["face_crop"])
                if "heatmap_crop" in assets and assets["heatmap_crop"] is not None:
                    vis_data["heatmap_crop"] = numpy_to_base64_data_url(assets["heatmap_crop"])
                if "magnitude_spectrum" in assets and assets["magnitude_spectrum"] is not None:
                    vis_data["magnitude_spectrum"] = numpy_to_base64_data_url(assets["magnitude_spectrum"])
                if "radial_profile" in assets:
                    vis_data["radial_profile"] = assets["radial_profile"]
                if "top_heatmap" in assets and assets["top_heatmap"] is not None:
                    vis_data["top_heatmap"] = numpy_to_base64_data_url(assets["top_heatmap"])
                if "suspicious_frames_objs" in assets:
                    s_list = []
                    for sf in assets["suspicious_frames_objs"]:
                        thumb_b64 = numpy_to_base64_data_url(sf.face_crop if sf.face_crop is not None else sf.frame_rgb)
                        heat_b64 = numpy_to_base64_data_url(sf.heatmap_overlay) if sf.heatmap_overlay is not None else thumb_b64
                        s_list.append({
                            "rank": sf.rank,
                            "frame_index": sf.frame_index,
                            "timestamp_sec": sf.timestamp_sec,
                            "composite_score": sf.composite_score,
                            "spatial_score": sf.spatial_score,
                            "frequency_score": sf.frequency_score,
                            "temporal_jitter": sf.temporal_jitter,
                            "reason": sf.reason,
                            "thumbnail_b64": thumb_b64,
                            "heatmap_b64": heat_b64,
                        })
                    vis_data["suspicious_frames"] = s_list

            clean_result = {k: v for k, v in result.items() if k != "vis_assets"}
            clean_result["visualizations"] = vis_data
            if job_id in self._jobs:
                self._jobs[job_id]["result"] = clean_result

            # Extract fields for database indexing
            analysis = clean_result.get("analysis", {})
            stability = clean_result.get("stability", {})
            verdict = clean_result.get("prediction", "Inconclusive")
            conf = clean_result.get("confidence")
            raw_s = clean_result.get("raw_score", analysis.get("composite"))
            vis_s = analysis.get("spatial")
            pat_s = analysis.get("frequency")
            mov_s = analysis.get("temporal")
            stab_status = stability.get("status")
            stab_delta = stability.get("max_delta")
            summary = clean_result.get("summary_explanation", "")

            self.db.complete_record(
                job_id=job_id,
                result=clean_result,
                verdict=verdict,
                confidence=conf,
                raw_score=raw_s,
                visual_score=vis_s,
                pattern_score=pat_s,
                movement_score=mov_s,
                stability_status=stab_status,
                stability_delta=stab_delta,
                summary_explanation=summary,
            )

    def fail_job(self, job_id: str, error_msg: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = JobStatus.FAILED
                self._jobs[job_id]["error"] = error_msg
                self._jobs[job_id]["current_step"] = "Analysis failed"
            self.db.fail_record(job_id=job_id, error_msg=error_msg)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id]
        # Fallback to persistent database if not in memory
        record = self.db.get_record(job_id)
        if record:
            return {
                "job_id": record["id"],
                "media_type": record["media_type"],
                "filename": record["filename"],
                "status": record["status"],
                "progress": record["progress"],
                "current_step": record["current_step"],
                "result": record.get("result"),
                "error": record.get("error"),
            }
        return None

    def list_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.db.list_records(limit=limit)

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            self._jobs.pop(job_id, None)
        return self.db.delete_record(job_id)


# Global singleton instance
job_store = JobStore()
