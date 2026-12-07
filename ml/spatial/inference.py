"""Spatial stream inference detector with activation map generation."""

from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import logging
import uuid
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch
from .model import SpatialFeatureExtractor
from src.models.resnet_detector import ResNet18Detector
from preprocessing.frames import FrameUtils

logger = logging.getLogger("deepguard.inference")
logger.setLevel(logging.INFO)


@dataclass
class SpatialResult:
    """Stores spatial stream analysis metrics and visual heatmap activation."""
    spatial_score: float  # 0.0 (Authentic) to 1.0 (Manipulated)
    boundary_score: float  # Discontinuity along face perimeter
    texture_score: float  # Texture smoothing / unnatural noise
    chroma_score: float  # Color inconsistency
    deep_score: float  # Deep CNN representation score
    activation_map: np.ndarray  # 2D float array (0.0 to 1.0) for visual heatmap overlay
    verdict: str
    raw_logits: Optional[List[float]] = None
    raw_probability: Optional[float] = None
    tensor_shape: Optional[Tuple[int, ...]] = None
    tensor_min: Optional[float] = None
    tensor_max: Optional[float] = None
    tensor_mean: Optional[float] = None
    tensor_std: Optional[float] = None
    tensor_sha256: Optional[str] = None
    model_input_shape: Optional[Tuple[int, int, int]] = None


class SpatialDetector:
    """Spatial detector combining forensic cues and a trained ResNet-18 checkpoint."""

    def __init__(self, device: Optional[str] = None, checkpoint_path: Optional[str] = None):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.extractor = SpatialFeatureExtractor()
        self.temperature = 1.4098

        # 1. Resolve checkpoint path
        resolved_ckpt = None
        candidates = [
            checkpoint_path,
            Path(__file__).resolve().parent.parent.parent / "checkpoints" / "resnet18_calibrated.pth",
            Path("checkpoints/resnet18_calibrated.pth"),
            Path(__file__).resolve().parent.parent.parent / "checkpoints" / "best_model.pth",
            Path("checkpoints/best_model.pth"),
        ]
        for c in candidates:
            if c and Path(c).exists():
                resolved_ckpt = str(c)
                break

        if resolved_ckpt is None:
            raise FileNotFoundError(
                "No trained spatial checkpoint found. Expected checkpoints/resnet18_calibrated.pth "
                "or checkpoints/best_model.pth."
            )

        self.backbone = ResNet18Detector(pretrained=False, embedding_dim=128, num_classes=1)
        try:
            ckpt_data = torch.load(resolved_ckpt, map_location=self.device, weights_only=False)
            state_dict = ckpt_data.get("model_state_dict", ckpt_data)
            self.backbone.load_state_dict(state_dict, strict=True)
            self.temperature = float(ckpt_data.get("temperature", 1.4098))
            if not np.isfinite(self.temperature) or self.temperature <= 0:
                raise ValueError(f"Invalid checkpoint temperature: {self.temperature}")
        except (OSError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
            raise RuntimeError(f"Could not load trained spatial checkpoint '{resolved_ckpt}': {exc}") from exc

        self.backbone = self.backbone.to(self.device)
        self.backbone.eval()
        logger.info(
            "spatial_checkpoint_loaded=%s",
            json.dumps(
                {
                    "checkpoint": resolved_ckpt,
                    "temperature": self.temperature,
                    "model_training_mode": self.backbone.training,
                },
                sort_keys=True,
            ),
        )

    def analyze_crop(
        self,
        face_crop: np.ndarray,
        model_input: Optional[np.ndarray] = None,
        request_id: Optional[str] = None,
    ) -> SpatialResult:
        """Analyze face-local cues and run the classifier on its trained input representation."""
        if face_crop is None or face_crop.size == 0:
            raise ValueError("Spatial inference requires a non-empty RGB face crop.")
        if face_crop.ndim != 3 or face_crop.shape[2] != 3:
            raise ValueError("Spatial inference requires an RGB face crop with three channels.")
        if model_input is not None and (
            model_input.size == 0 or model_input.ndim != 3 or model_input.shape[2] != 3
        ):
            raise ValueError("Model input must be a non-empty RGB image with three channels.")

        # 1. Classical forensic features
        boundary_score = self.extractor.compute_boundary_discontinuity(face_crop)
        texture_score = self.extractor.compute_texture_irregularity(face_crop)
        chroma_score = self.extractor.compute_chrominance_mismatch(face_crop)

        # 2. Deep neural feature extraction & activation map
        model_image = model_input if model_input is not None else face_crop
        tensor = FrameUtils.to_normalized_tensor(model_image, target_size=(224, 224)).to(self.device)
        tensor_cpu = tensor.detach().cpu().contiguous()
        tensor_stats = {
            "shape": list(tensor.shape),
            "min": float(tensor.min().item()),
            "max": float(tensor.max().item()),
            "mean": float(tensor.mean().item()),
            "std": float(tensor.std().item()),
            "sha256": hashlib.sha256(tensor_cpu.numpy().tobytes()).hexdigest(),
        }

        with torch.enable_grad():
            logits, _, feat_map = self.backbone(tensor)
            scaled_logits = logits.view(-1) / self.temperature
            deep_prob = torch.sigmoid(scaled_logits[0]).item()
            raw_logits = logits.detach().view(-1).cpu().tolist()
            raw_probability = torch.sigmoid(logits.detach().view(-1)[0]).item()

            gradients = torch.autograd.grad(scaled_logits[0], feat_map)[0]
            channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
            act_map_tensor = torch.relu((channel_weights * feat_map).sum(dim=1, keepdim=True))
            act_map = act_map_tensor[0, 0].detach().cpu().numpy()
            maximum = float(np.max(act_map))
            if maximum > 0:
                act_map /= maximum

            h, w = model_image.shape[:2]
            act_map_resized = cv2.resize(act_map, (w, h), interpolation=cv2.INTER_CUBIC)
            composite_act_map = np.clip(act_map_resized, 0.0, 1.0).astype(np.float32)

        # 3. Fuse spatial cues
        # Weighted combination of classical and deep cues
        fused_spatial = (
            0.65 * deep_prob +
            0.15 * boundary_score +
            0.10 * texture_score +
            0.10 * chroma_score
        )
        fused_spatial = float(np.clip(fused_spatial, 0.02, 0.98))

        if fused_spatial > 0.62:
            verdict = "High Spatial Inconsistency (Boundary Seams / Texture Anomaly)"
        elif fused_spatial > 0.38:
            verdict = "Subtle Spatial Artifacts Detected"
        else:
            verdict = "Natural Facial Geometry & Texture"

        diagnostic_request_id = request_id or uuid.uuid4().hex
        logger.info(
            "spatial_inference_diagnostics=%s",
            json.dumps(
                {
                    "request_id": diagnostic_request_id,
                    "face_crop_shape": list(face_crop.shape),
                    "model_input_shape": list(model_image.shape),
                    "tensor": tensor_stats,
                    "raw_logits": raw_logits,
                    "raw_probability": raw_probability,
                    "temperature_scaled_probability": deep_prob,
                    "temperature": self.temperature,
                    "spatial_score": round(fused_spatial, 4),
                },
                sort_keys=True,
            ),
        )

        return SpatialResult(
            spatial_score=round(fused_spatial, 4),
            boundary_score=round(boundary_score, 4),
            texture_score=round(texture_score, 4),
            chroma_score=round(chroma_score, 4),
            deep_score=round(deep_prob, 4),
            activation_map=composite_act_map,
            verdict=verdict,
            raw_logits=raw_logits,
            raw_probability=raw_probability,
            tensor_shape=tuple(tensor.shape),
            tensor_min=tensor_stats["min"],
            tensor_max=tensor_stats["max"],
            tensor_mean=tensor_stats["mean"],
            tensor_std=tensor_stats["std"],
            tensor_sha256=tensor_stats["sha256"],
            model_input_shape=tuple(model_image.shape),
        )

    def analyze_sequence(self, face_crops: List[np.ndarray]) -> List[SpatialResult]:
        """Analyze a list of face crops across video frames."""
        return [self.analyze_crop(crop) for crop in face_crops]
