"""Universal Face detection and alignment module for DeepGuard AI."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class FaceDetectionResult:
    """Represents a detected face in a frame/image."""
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    face_crop: np.ndarray  # RGB cropped face
    aligned_crop: np.ndarray  # Padded / standardized crop (224x224)
    is_fallback: bool = False
    center: Tuple[int, int] = (0, 0)


class FaceDetector:
    """Robust face detection supporting OpenCV 4.x/5.x with skin-tone contouring and fallback handling."""

    def __init__(self, target_size: Tuple[int, int] = (224, 224), margin: float = 0.20):
        self.target_size = target_size
        self.margin = margin
        self.has_cascade = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades")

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
        detected_boxes: List[Tuple[int, int, int, int, float]] = []

        # 1. Try Haar Cascade if available in this OpenCV build
        if self.face_cascade is not None and not self.face_cascade.empty():
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
            )
            for (x, y, fw, fh) in faces:
                detected_boxes.append((x, y, fw, fh, 0.90))

        # 2. If no cascade faces found, use YCrCb skin-color & facial contour segmentation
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
            min_area = (h * w) * 0.02  # At least 2% of total image area

            valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
            valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:max_faces]

            for c in valid_contours:
                x, y, fw, fh = cv2.boundingRect(c)
                # Check aspect ratio (faces are usually roughly between 0.6 and 1.6)
                aspect = float(fw) / max(fh, 1)
                if 0.45 <= aspect <= 1.8:
                    detected_boxes.append((x, y, fw, fh, 0.82))

        results: List[FaceDetectionResult] = []

        if detected_boxes:
            # Sort by area
            detected_boxes = sorted(detected_boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_faces]

            for (x, y, fw, fh, base_conf) in detected_boxes:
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

                aligned_crop = cv2.resize(padded_crop, self.target_size, interpolation=cv2.INTER_AREA)
                center = (x + fw // 2, y + fh // 2)

                results.append(
                    FaceDetectionResult(
                        bbox=(int(x), int(y), int(fw), int(fh)),
                        confidence=base_conf,
                        face_crop=face_crop,
                        aligned_crop=aligned_crop,
                        is_fallback=False,
                        center=center,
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
                )
            )

        return results

    def get_primary_face(self, image: np.ndarray) -> FaceDetectionResult:
        """Get the single most prominent face or fallback."""
        faces = self.detect_faces(image, max_faces=1)
        return faces[0]
