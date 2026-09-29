"""In-memory analysis job store and state manager for DeepGuard AI."""

import threading
from typing import Any, Dict, Optional
from backend.schemas.analysis import JobStatus


class JobStore:
    """Thread-safe job registry for prototype execution."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def create_job(self, job_id: str, media_type: str, filename: str) -> None:
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "media_type": media_type,
                "filename": filename,
                "status": JobStatus.QUEUED,
                "progress": 0,
                "current_step": "Queued for processing",
                "result": None,
                "error": None,
            }

    def update_progress(self, job_id: str, progress: int, current_step: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = JobStatus.PROCESSING
                self._jobs[job_id]["progress"] = progress
                self._jobs[job_id]["current_step"] = current_step

    def complete_job(self, job_id: str, result: Dict[str, Any]) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = JobStatus.COMPLETED
                self._jobs[job_id]["progress"] = 100
                self._jobs[job_id]["current_step"] = "Analysis finished"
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

                # Clean result without raw numpy arrays
                clean_result = {k: v for k, v in result.items() if k != "vis_assets"}
                clean_result["visualizations"] = vis_data
                self._jobs[job_id]["result"] = clean_result

    def fail_job(self, job_id: str, error_msg: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = JobStatus.FAILED
                self._jobs[job_id]["error"] = error_msg
                self._jobs[job_id]["current_step"] = "Analysis failed"

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)


# Global singleton instance
job_store = JobStore()
