"""Spatial stream inference detector with activation map generation."""

from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch
from .model import SpatialCNNBackbone, SpatialFeatureExtractor
from src.models.resnet_detector import ResNet18Detector
from preprocessing.frames import FrameUtils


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


class SpatialDetector:
    """Spatial domain inference detector combining forensic cues and calibrated ResNet-18 representations."""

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

        # 2. Instantiate ResNet-18 backbone
        try:
            self.backbone = ResNet18Detector(pretrained=(resolved_ckpt is None), embedding_dim=128, num_classes=1)
            if resolved_ckpt:
                ckpt_data = torch.load(resolved_ckpt, map_location=self.device)
                state_dict = ckpt_data.get("model_state_dict", ckpt_data)
                self.backbone.load_state_dict(state_dict)
                self.temperature = float(ckpt_data.get("temperature", 1.4098))
        except Exception:
            # Fallback to SpatialCNNBackbone if weights are unavailable
            self.backbone = SpatialCNNBackbone()

        self.backbone = self.backbone.to(self.device)
        self.backbone.eval()

    def analyze_crop(self, face_crop: np.ndarray) -> SpatialResult:
        """Analyze a standardized RGB face crop."""
        if face_crop is None or face_crop.size == 0:
            return SpatialResult(
                spatial_score=0.50,
                boundary_score=0.50,
                texture_score=0.50,
                chroma_score=0.50,
                deep_score=0.50,
                activation_map=np.zeros((224, 224), dtype=np.float32),
                verdict="Indeterminate",
            )

        # 1. Classical forensic features
        boundary_score = self.extractor.compute_boundary_discontinuity(face_crop)
        texture_score = self.extractor.compute_texture_irregularity(face_crop)
        chroma_score = self.extractor.compute_chrominance_mismatch(face_crop)

        # 2. Deep neural feature extraction & activation map
        tensor = FrameUtils.to_normalized_tensor(face_crop, target_size=(224, 224)).to(self.device)

        with torch.no_grad():
            logits, _, feat_map = self.backbone(tensor)
            scaled_logits = logits.view(-1) / self.temperature
            deep_prob = torch.sigmoid(scaled_logits).item()

            # Generate activation map from deep feature maps (mean along channels)
            act_map = torch.mean(feat_map[0], dim=0).cpu().numpy()
            act_map = np.maximum(act_map, 0)
            if np.max(act_map) > 0:
                act_map = act_map / np.max(act_map)
            else:
                act_map = np.zeros_like(act_map)

            # Resize activation map to match face_crop dimensions
            h, w = face_crop.shape[:2]
            act_map_resized = cv2.resize(act_map, (w, h), interpolation=cv2.INTER_CUBIC)

            # Blend activation map with edge gradient to highlight seams
            gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150) / 255.0
            composite_act_map = 0.65 * act_map_resized + 0.35 * edges
            composite_act_map = np.clip(composite_act_map, 0.0, 1.0).astype(np.float32)

        # 3. Fuse spatial cues
        # Calibrated weighted combination of classical and deep cues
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

        return SpatialResult(
            spatial_score=round(fused_spatial, 4),
            boundary_score=round(boundary_score, 4),
            texture_score=round(texture_score, 4),
            chroma_score=round(chroma_score, 4),
            deep_score=round(deep_prob, 4),
            activation_map=composite_act_map,
            verdict=verdict,
        )

    def analyze_sequence(self, face_crops: List[np.ndarray]) -> List[SpatialResult]:
        """Analyze a list of face crops across video frames."""
        return [self.analyze_crop(crop) for crop in face_crops]
