"""Encoding and serialization utilities for DeepGuard AI."""

import base64
import cv2
import numpy as np


def numpy_to_base64_data_url(image_rgb: np.ndarray, quality: int = 85) -> str:
    """Convert RGB numpy array to base64 JPEG data URL for HTML/JS frontend."""
    if image_rgb is None or image_rgb.size == 0:
        return ""

    if len(image_rgb.shape) == 2:
        img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, buffer = cv2.imencode(".jpg", img_bgr, encode_param)
    if not success:
        return ""

    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"
