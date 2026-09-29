"""Frame batching and tensor transformation utilities."""

from typing import List, Tuple
import cv2
import numpy as np
import torch


class FrameUtils:
    """Utilities for normalising images/crops into standardized arrays and PyTorch tensors."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @classmethod
    def to_normalized_tensor(cls, image_rgb: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
        """Resize, scale to [0, 1], normalize with ImageNet stats, and convert to Tensor (1, 3, H, W)."""
        if image_rgb.shape[:2] != target_size:
            resized = cv2.resize(image_rgb, target_size, interpolation=cv2.INTER_AREA)
        else:
            resized = image_rgb

        float_img = resized.astype(np.float32) / 255.0
        norm_img = (float_img - cls.IMAGENET_MEAN) / cls.IMAGENET_STD

        # HWC to CHW
        chw = np.transpose(norm_img, (2, 0, 1))
        tensor = torch.from_numpy(chw).unsqueeze(0).float()
        return tensor

    @classmethod
    def batch_to_tensors(cls, images: List[np.ndarray], target_size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
        """Convert a list of RGB images into a batched Tensor (B, 3, H, W)."""
        if not images:
            return torch.empty((0, 3, target_size[1], target_size[0]), dtype=torch.float32)

        tensors = [cls.to_normalized_tensor(img, target_size) for img in images]
        return torch.cat(tensors, dim=0)
