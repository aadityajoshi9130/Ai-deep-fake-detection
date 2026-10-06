"""Model Factory for DeepGuard AI Vision Backbones."""

import os
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn

from .custom_detector import CustomCNNDetector
from .efficientnet_detector import EfficientNetB0Detector
from .resnet_detector import ResNet18Detector


class ModelFactory:
    """Instantiates, configures, and verifies neural detection backbones."""

    SUPPORTED_MODELS = {
        "custom_cnn": CustomCNNDetector,
        "efficientnet_b0": EfficientNetB0Detector,
        "resnet18": ResNet18Detector,
    }

    @classmethod
    def create_model(
        cls,
        model_name: str = "efficientnet_b0",
        pretrained: bool = False,
        embedding_dim: int = 128,
        num_classes: int = 1,
        device: Optional[torch.device] = None,
    ) -> nn.Module:
        """Create and initialize a supported detector model.
        
        Args:
            model_name: "efficientnet_b0", "resnet18", or "custom_cnn".
            pretrained: Whether to initialize with ImageNet weights if available.
            embedding_dim: Latent representation dimension.
            num_classes: 1 for binary sigmoid logit, 3 for multi-class classification.
            device: torch.device instance or None.
            
        Returns:
            nn.Module ready for evaluation or fine-tuning.
        """
        canonical_name = model_name.lower().replace("-", "_")
        if canonical_name not in cls.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model '{model_name}'. Choose from: {list(cls.SUPPORTED_MODELS.keys())}"
            )

        model_cls = cls.SUPPORTED_MODELS[canonical_name]
        if canonical_name == "custom_cnn":
            model = model_cls(embedding_dim=embedding_dim, num_classes=num_classes)
        else:
            model = model_cls(
                pretrained=pretrained,
                embedding_dim=embedding_dim,
                num_classes=num_classes,
            )

        if device is not None:
            model = model.to(device)

        return model

    @classmethod
    def count_parameters(cls, model: nn.Module) -> Dict[str, int]:
        """Count total and trainable parameters in model."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}

    @classmethod
    def verify_forward_pass(
        cls,
        model: nn.Module,
        batch_size: int = 2,
        input_size: Tuple[int, int] = (224, 224),
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Test a dummy forward pass through the model to verify tensor shape contracts."""
        dev = device or next(model.parameters()).device
        model.eval()
        dummy_tensor = torch.randn(batch_size, 3, input_size[0], input_size[1], device=dev)

        with torch.no_grad():
            logits, embedding, feat_map = model(dummy_tensor)

        return {
            "status": "verified",
            "input_shape": list(dummy_tensor.shape),
            "logits_shape": list(logits.shape),
            "embedding_shape": list(embedding.shape),
            "feat_map_shape": list(feat_map.shape),
        }

    @classmethod
    def save_checkpoint(
        cls,
        model: nn.Module,
        save_path: str,
        epoch: int = 0,
        model_name: str = "efficientnet_b0",
        metrics: Optional[Dict[str, float]] = None,
    ) -> str:
        """Save standard model weights checkpoint with metadata."""
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        payload = {
            "epoch": epoch,
            "model_name": model_name,
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        }
        torch.save(payload, save_path)
        return save_path

    @classmethod
    def load_checkpoint(
        cls,
        model: nn.Module,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Load weights into model from checkpoint file."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        map_location = device or next(model.parameters()).device
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        return {
            "epoch": checkpoint.get("epoch", 0),
            "model_name": checkpoint.get("model_name", "unknown"),
            "metrics": checkpoint.get("metrics", {}),
        }
