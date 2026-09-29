import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from preprocessing.face import FaceDetector


class DatasetAuditor:
    """Profiles and validates deepfake dataset integrity, class balance, and corruption."""

    def __init__(self, data_root: str):
        self.data_root = Path(data_root)
        self.face_detector = FaceDetector(target_size=(224, 224))

    @staticmethod
    def compute_file_hash(filepath: Path) -> str:
        """Compute MD5 hash to flag duplicate media files."""
        hasher = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def audit(self) -> Dict[str, Any]:
        """Scan dataset directory structure and extract forensic metrics."""
        records: List[Dict[str, Any]] = []
        hashes = set()
        duplicate_count = 0
        corrupted_count = 0

        valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".avi"}

        all_files = [
            p for p in self.data_root.rglob("*")
            if p.is_file() and p.suffix.lower() in valid_exts
        ]

        if not all_files:
            # Fallback scan in samples directory if data/raw is empty
            samples_dir = Path("samples")
            if samples_dir.exists():
                all_files = [
                    p for p in samples_dir.glob("*")
                    if p.is_file() and p.suffix.lower() in valid_exts
                ]

        for filepath in all_files:
            filename = filepath.name
            ext = filepath.suffix.lower()
            is_video = ext in {".mp4", ".mov", ".avi"}

            # Check duplicates
            try:
                fhash = self.compute_file_hash(filepath)
                if fhash in hashes:
                    duplicate_count += 1
                else:
                    hashes.add(fhash)
            except Exception:
                pass

            # Determine label and manipulation type from path or filename
            p_lower = str(filepath).lower()
            if "fake" in p_lower or "synthetic" in p_lower or "manipulated" in p_lower:
                label = "fake"
                if "face2face" in p_lower:
                    manip_type = "Face2Face"
                elif "faceswap" in p_lower:
                    manip_type = "FaceSwap"
                elif "neuraltextures" in p_lower:
                    manip_type = "NeuralTextures"
                elif "deepfakes" in p_lower:
                    manip_type = "Deepfakes"
                else:
                    manip_type = "Synthetic_GAN_Diffusion"
            else:
                label = "real"
                manip_type = "Pristine_Authentic"

            # Parse actor/identity if structured
            identity_id = filepath.parent.name if filepath.parent != self.data_root else "id_unknown"

            # Technical inspection
            width, height, fps, duration, face_detected = 0, 0, 0.0, 0.0, False

            try:
                if is_video:
                    cap = cv2.VideoCapture(str(filepath))
                    if cap.isOpened():
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        fps = float(cap.get(cv2.CAP_PROP_FPS))
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        duration = total_frames / max(fps, 1.0)
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            faces = self.face_detector.detect_faces(rgb, max_faces=1)
                            face_detected = len(faces) > 0 and not faces[0].is_fallback
                        cap.release()
                    else:
                        corrupted_count += 1
                else:
                    img = Image.open(filepath)
                    width, height = img.size
                    rgb = np.array(img.convert("RGB"))
                    faces = self.face_detector.detect_faces(rgb, max_faces=1)
                    face_detected = len(faces) > 0 and not faces[0].is_fallback

                records.append({
                    "filepath": str(filepath),
                    "filename": filename,
                    "media_type": "video" if is_video else "image",
                    "label": label,
                    "manipulation_type": manip_type,
                    "identity_id": identity_id,
                    "width": width,
                    "height": height,
                    "resolution": f"{width}x{height}",
                    "fps": round(fps, 2),
                    "duration_sec": round(duration, 2),
                    "face_detected": face_detected,
                })
            except Exception:
                corrupted_count += 1

        df = pd.DataFrame(records)

        # Summary statistics
        real_count = int((df["label"] == "real").sum()) if not df.empty else 0
        fake_count = int((df["label"] == "fake").sum()) if not df.empty else 0
        total_count = len(df)
        imbalance_ratio = round(fake_count / max(real_count, 1), 3)

        manip_counts = df["manipulation_type"].value_counts().to_dict() if not df.empty else {}
        face_detect_rate = round(float((df["face_detected"].sum() / max(total_count, 1)) * 100), 1) if not df.empty else 0.0

        summary = {
            "total_media_count": total_count,
            "real_count": real_count,
            "fake_count": fake_count,
            "class_imbalance_ratio_fake_to_real": imbalance_ratio,
            "manipulation_types_distribution": manip_counts,
            "face_detection_success_rate_percent": face_detect_rate,
            "duplicate_files_detected": duplicate_count,
            "corrupted_files_detected": corrupted_count,
        }

        # Save reports
        reports_dir = Path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)

        # 1. CSV
        df.to_csv(reports_dir / "dataset_analysis.csv", index=False)

        # 2. JSON
        with open(reports_dir / "dataset_analysis.json", "w") as f:
            json.dump(summary, f, indent=2)

        # 3. Visual Chart PNG (using pure OpenCV / PIL drawing without requiring matplotlib)
        self.generate_distribution_chart(summary, reports_dir / "dataset_analysis.png")

        return summary

    @staticmethod
    def generate_distribution_chart(summary: Dict[str, Any], output_path: Path):
        """Generate high-contrast distribution plot image."""
        w, h = 800, 500
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (15, 23, 42)  # Dark slate background

        cv2.putText(canvas, "DeepGuard AI - Dataset Audit Profile", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 242, 254), 2, cv2.LINE_AA)

        # Draw Class Balance Bar
        real_c = summary.get("real_count", 0)
        fake_c = summary.get("fake_count", 0)
        tot = max(real_c + fake_c, 1)

        real_w = int((real_c / tot) * 720)
        fake_w = int((fake_c / tot) * 720)

        # Bar background
        cv2.rectangle(canvas, (40, 100), (40 + real_w, 140), (16, 185, 129), -1)  # Emerald Real
        cv2.rectangle(canvas, (40 + real_w, 100), (40 + real_w + fake_w, 140), (244, 63, 94), -1)  # Rose Fake

        cv2.putText(canvas, f"Real Media: {real_c} ({int(real_c/tot*100)}%)", (40, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (16, 185, 129), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Manipulated / Fake: {fake_c} ({int(fake_c/tot*100)}%)", (440, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (244, 63, 94), 1, cv2.LINE_AA)

        # Metrics Summary Box
        cv2.putText(canvas, f"Total Inspected Items: {summary.get('total_media_count', 0)}", (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (248, 250, 252), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Face Detection Success: {summary.get('face_detection_success_rate_percent', 0)}%", (40, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Class Imbalance Ratio (Fake/Real): {summary.get('class_imbalance_ratio_fake_to_real', 0)}", (40, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (248, 250, 252), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Duplicate Files: {summary.get('duplicate_files_detected', 0)}", (40, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (251, 146, 60), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Corrupted Files: {summary.get('corrupted_files_detected', 0)}", (40, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (244, 63, 94), 1, cv2.LINE_AA)

        cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit deepfake dataset")
    parser.add_argument("--data-root", type=str, default="data/raw", help="Path to raw dataset directory")
    args = parser.parse_args()

    auditor = DatasetAuditor(data_root=args.data_root)
    results = auditor.audit()
    print("Dataset Audit Completed Successfully:")
    print(json.dumps(results, indent=2))
