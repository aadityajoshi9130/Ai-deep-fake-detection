"""Image loading and preprocessing utilities for DeepGuard AI."""

import os
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_IMAGE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_IMAGE_DIMENSION = 4096


class ImagePreprocessor:
    """Handles image validation, loading, standardizing, and perturbation for stability tests."""

    @staticmethod
    def validate_file(file_path: str) -> Tuple[bool, str]:
        """Validate if file exists, is valid image type, and within size limits."""
        if not os.path.exists(file_path):
            return False, f"File not found: {file_path}"

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            return False, f"Unsupported image extension '{ext}'. Allowed: {ALLOWED_IMAGE_EXTENSIONS}"

        size = os.path.getsize(file_path)
        if size == 0:
            return False, "File is empty (0 bytes)."
        if size > MAX_IMAGE_SIZE_BYTES:
            return False, f"File exceeds maximum size of 50MB ({size / (1024*1024):.1f}MB)."

        # Verify image header and integrity (fast verify check)
        try:
            with Image.open(file_path) as img:
                img.verify()
        except Exception as e:
            return False, f"The uploaded image file is corrupted or unreadable: {e}"

        return True, "Valid"

    @staticmethod
    def load_image_rgb(file_path: str) -> np.ndarray:
        """Load image as RGB numpy array (H, W, 3). Raises ValueError if corrupted."""
        valid, msg = ImagePreprocessor.validate_file(file_path)
        if not valid:
            raise ValueError(msg)

        # Use OpenCV for fast decoding
        img_bgr = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            # Fallback to PIL in case of exotic color profiles / webp
            try:
                pil_img = Image.open(file_path).convert("RGB")
                img_rgb = np.array(pil_img)
                return img_rgb
            except Exception as e:
                raise ValueError(f"Corrupted or unreadable image file: {e}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Sanity check dimensions
        h, w = img_rgb.shape[:2]
        if max(h, w) > MAX_IMAGE_DIMENSION:
            scale = MAX_IMAGE_DIMENSION / float(max(h, w))
            new_w, new_h = int(w * scale), int(h * scale)
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return img_rgb

    @staticmethod
    def load_from_bytes(data: bytes) -> np.ndarray:
        """Load RGB image directly from byte buffer."""
        nparr = np.frombuffer(data, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Could not decode image from byte buffer.")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def create_perturbed_versions(image_rgb: np.ndarray) -> dict:
        """Generate controlled resize, JPEG-compression, and brightness variants."""
        h, w = image_rgb.shape[:2]

        # 1. Resized (simulate downscale to 60% and upscale back)
        down_w, down_h = max(64, int(w * 0.60)), max(64, int(h * 0.60))
        down = cv2.resize(image_rgb, (down_w, down_h), interpolation=cv2.INTER_AREA)
        resized = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)

        # 2. JPEG compression simulation (Quality 50)
        img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50]
        _, encimg = cv2.imencode(".jpg", img_bgr, encode_param)
        decimg = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
        compressed = cv2.cvtColor(decimg, cv2.COLOR_BGR2RGB)
        brightness_adjusted = cv2.convertScaleAbs(image_rgb, alpha=1.10, beta=10)

        return {
            "original": image_rgb,
            "resized": resized,
            "compressed": compressed,
            "brightness_adjusted": brightness_adjusted,
        }
