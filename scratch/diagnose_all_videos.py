"""DeepGuard AI - Streamlined Full Video Diagnostic Script.
Runs the exact production VideoAnalysisService once per video,
capturing properties, face stats, stream scores (Spatial, Temporal, Frequency),
and final predictions for every labeled REAL and FAKE video.
"""

import json
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.video_service import VideoAnalysisService


def get_video_properties(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {}
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
    cap.release()
    file_size_mb = os.path.getsize(path) / (1024 * 1024)
    return {
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "aspect_ratio": round(width / max(1, height), 2),
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_sec": round(duration, 2),
        "fourcc": fourcc,
        "size_mb": round(file_size_mb, 2),
    }


def main():
    service = VideoAnalysisService()

    real_dir = Path("data/video/raw/real")
    fake_dir = Path("data/video/raw/fake")

    real_videos = sorted(list(real_dir.glob("*.mp4")))
    fake_videos = sorted(list(fake_dir.glob("*.mp4")))

    upload_ref = Path("uploads/9e8fbd62_VID-20250526-WA0002.mp4")
    if upload_ref.exists():
        real_videos.append(upload_ref)

    dataset_items = []
    for p in real_videos:
        dataset_items.append({"path": str(p), "ground_truth": "REAL", "name": p.name})
    for p in fake_videos:
        dataset_items.append({"path": str(p), "ground_truth": "FAKE", "name": p.name})

    print(f"Total videos to analyze: {len(dataset_items)} ({len(real_videos)} REAL, {len(fake_videos)} FAKE)", flush=True)

    out_file = PROJECT_ROOT / "scratch" / "video_diagnostics_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, item in enumerate(dataset_items):
        vpath = item["path"]
        gt = item["ground_truth"]
        vname = item["name"]
        t0 = time.time()

        props = get_video_properties(vpath)

        try:
            prod_res = service.analyze_video(vpath, job_id=f"diag_{idx}")
            pred = prod_res["prediction"]
            score = prod_res["raw_score"]
            conf = prod_res["confidence_percentage"]
            s_score = prod_res["analysis"]["spatial"]
            t_score = prod_res["analysis"]["temporal"]
            f_score = prod_res["analysis"]["frequency"]
            movement_status = prod_res["checks"]["movement"]["status"]
            visual_status = prod_res["checks"]["visual"]["status"]
            pattern_status = prod_res["checks"]["pattern"]["status"]
            timeline = prod_res.get("timeline", [])
            err = None
        except Exception as e:
            pred = "ERROR"
            score = None
            conf = None
            s_score = None
            t_score = None
            f_score = None
            movement_status = str(e)
            visual_status = None
            pattern_status = None
            timeline = []
            err = str(e)

        elapsed = time.time() - t0
        print(f"[{idx+1:02d}/{len(dataset_items)}] {gt:4s} | {pred:14s} | Score: {score} | S: {s_score} | T: {t_score} | F: {f_score} | {vname[:35]} ({elapsed:.1f}s)", flush=True)

        entry = {
            "name": vname,
            "path": vpath,
            "ground_truth": gt,
            "properties": props,
            "prediction": pred,
            "fake_score": score,
            "confidence": conf,
            "spatial": s_score,
            "temporal": t_score,
            "frequency": f_score,
            "movement_status": movement_status,
            "visual_status": visual_status,
            "pattern_status": pattern_status,
            "error": err,
        }
        results.append(entry)

        # Incrementally save results
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\n[OK] Diagnostic complete! All {len(results)} videos evaluated and saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
