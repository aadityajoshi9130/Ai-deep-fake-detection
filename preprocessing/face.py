"""Universal Face detection and alignment module for DeepGuard AI."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class FaceDetectionResult:
    """Represents a detected face in a frame/image with complete forensic provenance."""
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    face_crop: np.ndarray  # RGB cropped face
    aligned_crop: np.ndarray  # Standardized crop (224x224)
    is_fallback: bool = False
    center: Tuple[int, int] = (0, 0)
    detector_used: str = "skin_contour_geometry"  # "opencv_haar", "skin_contour_geometry", "center_fallback"
    alignment_status: str = "margin_aligned"  # "affine_leveled", "margin_aligned", "unaligned_fallback"
    fallback_status: bool = False
    crop_dimensions: Tuple[int, int, int] = (224, 224, 3)
    tilt_angle: float = 0.0

    @property
    def metadata(self) -> dict:
        return {
            "detector_used": self.detector_used,
            "bounding_box": list(self.bbox),
            "alignment_status": self.alignment_status,
            "fallback_status": self.fallback_status or self.is_fallback,
            "crop_dimensions": list(self.crop_dimensions),
            "tilt_angle": round(self.tilt_angle, 2),
            "detection_confidence": round(self.confidence, 4),
        }


class FaceDetector:
    """Robust face detection supporting OpenCV 4.x/5.x with skin-tone contouring and fallback handling."""

    def __init__(self, target_size: Tuple[int, int] = (224, 224), margin: float = 0.20):
        self.target_size = target_size
        self.margin = margin
        self.has_cascade = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades")

        # 1. Try to initialize modern OpenCV YuNet CNN face detector
        self.yunet_detector = None
        yunet_candidates = [
            Path(__file__).resolve().parent.parent / "data" / "face_detection_yunet_2023mar.onnx",
            Path("data/face_detection_yunet_2023mar.onnx"),
        ]
        if hasattr(cv2, "FaceDetectorYN"):
            for candidate in yunet_candidates:
                if candidate.exists():
                    try:
                        self.yunet_model_path = str(candidate)
                        self.yunet_detector = cv2.FaceDetectorYN.create(
                            self.yunet_model_path, "", (300, 300), score_threshold=0.55
                        )
                        break
                    except Exception:
                        self.yunet_detector = None

        self.face_cascade = None
        if self.has_cascade:
            try:
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
            except Exception:
                self.face_cascade = None

    def detect_faces(self, image: np.ndarray, max_faces: int = 5) -> List[FaceDetectionResult]:
        """Detect faces in an RGB image.
        
        Args:
            image: RGB image as numpy array (H, W, 3).
            max_faces: Maximum number of faces to return.
            
        Returns:
            List of FaceDetectionResult objects.
        """
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        detected_boxes: List[Tuple[int, int, int, int, float, str]] = []

        # 1. Try OpenCV YuNet CNN Detector
        if self.yunet_detector is not None:
            try:
                self.yunet_detector.setInputSize((w, h))
                img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                _, faces = self.yunet_detector.detect(img_bgr)
                if faces is not None:
                    for f in faces:
                        box = f[0:4].astype(int)
                        conf = float(f[-1])
                        fx, fy, fw, fh = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                        # Sanitize coordinates
                        fx = max(0, min(fx, w - 1))
                        fy = max(0, min(fy, h - 1))
                        fw = max(10, min(fw, w - fx))
                        fh = max(10, min(fh, h - fy))
                        detected_boxes.append((fx, fy, fw, fh, conf, "opencv_yunet"))
            except Exception:
                pass

        # 2. Try Haar Cascade if available and no YuNet detections
        if not detected_boxes and self.face_cascade is not None and not self.face_cascade.empty():
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
            )
            for (x, y, fw, fh) in faces:
                detected_boxes.append((x, y, fw, fh, 0.90, "opencv_haar"))

        # 3. If no cascade/YuNet faces found, use YCrCb skin-color & facial contour segmentation
        if not detected_boxes:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
            # Standard human skin chrominance threshold
            skin_mask = cv2.inRange(
                ycrcb,
                np.array([0, 133, 77], dtype=np.uint8),
                np.array([255, 173, 127], dtype=np.uint8),
            )
            # Morphological smoothing to join facial regions
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_area = (h * w) * 0.015  # At least 1.5% of total image area

            valid_contours = []
            for c in contours:
                if cv2.contourArea(c) > min_area:
                    x, y, fw, fh = cv2.boundingRect(c)
                    y_center = y + fh / 2.0
                    # Face heads are typically in the upper 70% of portraits/photos and do not span entire frame
                    if y_center <= h * 0.70 and fw <= w * 0.75 and fh <= h * 0.65:
                        aspect = float(fw) / max(fh, 1)
                        if 0.50 <= aspect <= 1.50:
                            valid_contours.append((c, x, y, fw, fh))

            valid_contours = sorted(valid_contours, key=lambda item: cv2.contourArea(item[0]), reverse=True)[:max_faces]
            for _, x, y, fw, fh in valid_contours:
                detected_boxes.append((x, y, fw, fh, 0.40, "skin_contour_geometry"))

        results: List[FaceDetectionResult] = []

        if detected_boxes:
            # Sort by area
            detected_boxes = sorted(detected_boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_faces]

            for (x, y, fw, fh, base_conf, det_type) in detected_boxes:
                # Add contextual margin
                pad_x = int(fw * self.margin)
                pad_y = int(fh * self.margin)

                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w, x + fw + pad_x)
                y2 = min(h, y + fh + pad_y)

                face_crop = image[y:y+fh, x:x+fw]
                padded_crop = image[y1:y2, x1:x2]

                if padded_crop.size == 0:
                    padded_crop = face_crop

                # Affine tilt estimation & leveling
                tilt_angle = 0.0
                alignment_status = "margin_aligned"
                final_crop = padded_crop

                try:
                    gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
                    _, thresh = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    crop_contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if crop_contours:
                        largest_c = max(crop_contours, key=cv2.contourArea)
                        if len(largest_c) >= 5:
                            _, _, raw_angle = cv2.fitEllipse(largest_c)
                            # Convert raw angle to tilt relative to vertical
                            tilt_candidate = (raw_angle - 90.0) if raw_angle > 45 else raw_angle
                            if 3.0 <= abs(tilt_candidate) <= 30.0:
                                ph, pw = padded_crop.shape[:2]
                                rot_mat = cv2.getRotationMatrix2D((pw // 2, ph // 2), tilt_candidate, 1.0)
                                final_crop = cv2.warpAffine(padded_crop, rot_mat, (pw, ph), borderMode=cv2.BORDER_REFLECT)
                                tilt_angle = tilt_candidate
                                alignment_status = "affine_leveled"
                except Exception:
                    pass

                aligned_crop = cv2.resize(final_crop, self.target_size, interpolation=cv2.INTER_AREA)
                center = (x + fw // 2, y + fh // 2)

                results.append(
                    FaceDetectionResult(
                        bbox=(int(x), int(y), int(fw), int(fh)),
                        confidence=base_conf,
                        face_crop=face_crop,
                        aligned_crop=aligned_crop,
                        is_fallback=(det_type == "skin_contour_geometry"),
                        center=center,
                        detector_used=det_type,
                        alignment_status=alignment_status,
                        fallback_status=(det_type == "skin_contour_geometry"),
                        crop_dimensions=(self.target_size[0], self.target_size[1], 3),
                        tilt_angle=tilt_angle,
                    )
                )

        if not results:
            # Fallback: center portrait crop
            cw, ch = int(w * 0.6), int(h * 0.6)
            cx, cy = (w - cw) // 2, (h - ch) // 2
            center_crop = image[cy:cy+ch, cx:cx+cw]
            aligned_crop = cv2.resize(center_crop, self.target_size, interpolation=cv2.INTER_AREA)

            results.append(
                FaceDetectionResult(
                    bbox=(cx, cy, cw, ch),
                    confidence=0.50,
                    face_crop=center_crop,
                    aligned_crop=aligned_crop,
                    is_fallback=True,
                    center=(w // 2, h // 2),
                    detector_used="center_fallback",
                    alignment_status="unaligned_fallback",
                    fallback_status=True,
                    crop_dimensions=(self.target_size[0], self.target_size[1], 3),
                    tilt_angle=0.0,
                )
            )

        return results

    def get_primary_face(self, image: np.ndarray) -> FaceDetectionResult:
        """Get the single most prominent face or fallback."""
        faces = self.detect_faces(image, max_faces=1)
        return faces[0]
