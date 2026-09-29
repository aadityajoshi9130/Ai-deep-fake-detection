"""Visual explainability and anomaly heatmap generation."""

from typing import Optional, Tuple
import cv2
import numpy as np


class HeatmapGenerator:
    """Generates visual attention and spatial anomaly heatmaps overlaid on images."""

    @staticmethod
    def create_overlay(
        image_rgb: np.ndarray,
        activation_map: np.ndarray,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.50,
    ) -> np.ndarray:
        """Create a smooth color heatmap overlaid on the original image.
        
        Args:
            image_rgb: RGB image (H, W, 3).
            activation_map: 2D float array with values in [0.0, 1.0].
            colormap: OpenCV colormap (default JET).
            alpha: Blend weight for the heatmap (0.0 to 1.0).
            
        Returns:
            Blended RGB image (H, W, 3) uint8.
        """
        h, w = image_rgb.shape[:2]

        if activation_map.shape[:2] != (h, w):
            activation_map = cv2.resize(activation_map, (w, h), interpolation=cv2.INTER_CUBIC)

        norm_act = np.clip(activation_map, 0.0, 1.0)
        act_uint8 = np.uint8(255 * norm_act)

        # Apply OpenCV colormap (yields BGR)
        heatmap_bgr = cv2.applyColorMap(act_uint8, colormap)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        # Alpha blend: (1 - alpha) * original + alpha * heatmap
        blended = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
        return blended

    @staticmethod
    def draw_bounding_box(
        image_rgb: np.ndarray,
        bbox: Tuple[int, int, int, int],
        label: str = "Face",
        score: Optional[float] = None,
        color_rgb: Tuple[int, int, int] = (0, 230, 255),
    ) -> np.ndarray:
        """Draw bounding box with label and score tag on image."""
        img = image_rgb.copy()
        x, y, w, h = bbox

        # Draw glowing bounding box
        cv2.rectangle(img, (x, y), (x + w, y + h), color_rgb, 2)

        # Tag banner
        tag = f"{label}: {round(score * 100, 1)}%" if score is not None else label
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

        tag_y1 = max(0, y - th - 8)
        tag_y2 = y
        cv2.rectangle(img, (x, tag_y1), (x + tw + 10, tag_y2), color_rgb, -1)
        cv2.putText(
            img,
            tag,
            (x + 5, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (10, 10, 15),  # Dark text on glowing tag
            1,
            cv2.LINE_AA,
        )
        return img
