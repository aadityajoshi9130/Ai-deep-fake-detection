"""DeepGuard AI - Dataset Forensic & Shortcut Audit.
Audits the entire current video dataset across REAL vs FAKE:
- Codec (FourCC)
- Resolutions & aspect ratios
- Frame rates (FPS)
- Durations
- File sizes
- Identities & sources
Identifies shortcut learning risks (compression bias, resolution correlation, phone vs synthetic capture).
"""

import os
from pathlib import Path
import cv2
import pandas as pd
import numpy as np


def analyze_video(p: Path, label: str):
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n_frames / fps if fps > 0 else 0
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
    cap.release()

    size_mb = p.stat().st_size / (1024 * 1024)

    # Guess source from naming convention
    name = p.name
    if "WhatsApp" in name or "WA" in name:
        source_type = "WhatsApp_Phone_Recording"
    elif "gemini" in name:
        source_type = "Gemini_AI_Generated"
    elif "_medium" in name:
        source_type = "Stock_or_Benchmark_Download"
    else:
        source_type = "Unknown_Local"

    return {
        "name": name,
        "label": label,
        "source_type": source_type,
        "width": w,
        "height": h,
        "resolution": f"{w}x{h}",
        "aspect_ratio": round(w / max(1, h), 2),
        "fps": round(fps, 2),
        "frames": n_frames,
        "duration_sec": round(dur, 2),
        "fourcc": fourcc,
        "size_mb": round(size_mb, 2),
    }


def main():
    records = []
    real_paths = sorted(list(Path("data/video/raw/real").glob("*.mp4")))
    fake_paths = sorted(list(Path("data/video/raw/fake").glob("*.mp4")))

    upload_ref = Path("uploads/9e8fbd62_VID-20250526-WA0002.mp4")
    if upload_ref.exists():
        real_paths.append(upload_ref)

    for p in real_paths:
        r = analyze_video(p, "REAL")
        if r:
            records.append(r)
    for p in fake_paths:
        r = analyze_video(p, "FAKE")
        if r:
            records.append(r)

    df = pd.DataFrame(records)
    out_csv = Path("scratch/dataset_metadata_audit.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"Audited {len(df)} videos. Saved to {out_csv}\n")
    print("=== SUMMARY BY CLASS ===")
    for label in ["REAL", "FAKE"]:
        sub = df[df["label"] == label]
        print(f"\n--- {label} (N={len(sub)}) ---")
        print(f"Sources: {dict(sub['source_type'].value_counts())}")
        print(f"Resolutions: {dict(sub['resolution'].value_counts())}")
        print(f"FPS values: {dict(sub['fps'].round(1).value_counts())}")
        print(f"Codecs (FourCC): {dict(sub['fourcc'].value_counts())}")
        print(f"Duration (sec): mean={sub['duration_sec'].mean():.1f}s, min={sub['duration_sec'].min():.1f}s, max={sub['duration_sec'].max():.1f}s")
        print(f"File Size (MB): mean={sub['size_mb'].mean():.1f}MB, min={sub['size_mb'].min():.1f}MB, max={sub['size_mb'].max():.1f}MB")


if __name__ == "__main__":
    main()
