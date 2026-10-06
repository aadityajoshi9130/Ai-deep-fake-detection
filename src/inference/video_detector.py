"""Video Detector Inference Module for DeepGuard AI.

Loads the trained VideoDeepfakeDetector neural checkpoint (models/video/best_model.pt)
and provides the standard analyze_video(video_path) function returning structured forensic metrics.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch

from src.models.video_detector import VideoDeepfakeDetector
from preprocessing.video import VideoPreprocessor
from preprocessing.face import FaceDetector
from preprocessing.frames import FrameUtils
from ml.spatial.inference import SpatialDetector
from ml.frequency.inference import FrequencyDetector
from ml.fusion.fusion import TriViewFusionEngine


class VideoDetector:
    """End-to-end video deepfake detector using trained spatial-temporal weights."""

    def __init__(
        self,
        checkpoint_path: str = "models/video/best_model.pt",
        device: Optional[str] = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.checkpoint_path = checkpoint_path
        self.face_detector = FaceDetector(target_size=(224, 224))
        self.spatial_detector = SpatialDetector()
        self.frequency_detector = FrequencyDetector()
        self.fusion_engine = TriViewFusionEngine()

        # Load trained neural video detector
        self.model = VideoDeepfakeDetector(
            feature_dim=128,
            hidden_dim=64,
            num_temporal_layers=2,
            dropout=0.35,
        ).to(self.device)

        if os.path.exists(checkpoint_path):
            try:
                ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                state_dict = ckpt.get("model_state_dict", ckpt)
                self.model.load_state_dict(state_dict)
                print(f"[OK] Loaded trained video checkpoint: {checkpoint_path}")
            except Exception as e:
                print(f"[WARN] Could not load checkpoint ({e}). Using initialized weights.")
        else:
            print(f"[WARN] Checkpoint not found at {checkpoint_path}")

        self.model.eval()

    def analyze_video(self, video_path: str) -> Dict[str, Any]:
        """Analyze a video file and return structured classification and forensic metrics."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        meta = VideoPreprocessor.extract_metadata(video_path)
        sampled_frames = VideoPreprocessor.sample_frames(
            file_path=video_path,
            target_fps=15.0,
            max_frames=30,
            min_frames=8,
        )

        if not sampled_frames:
            raise ValueError(f"Could not extract any usable video frames from {video_path}")

        frames_rgb = [f.image_rgb for f in sampled_frames]
        timestamps = [f.timestamp_sec for f in sampled_frames]

        # Face detection across sampled frames
        face_crops = []
        valid_face_flags = []
        for f in frames_rgb:
            face_res = self.face_detector.get_primary_face(f)
            face_crops.append(face_res.aligned_crop)
            valid_face_flags.append(face_res.confidence > 0.40)

        # 1. Spatial stream analysis
        spatial_scores = [self.spatial_detector.analyze_crop(crop).spatial_score for crop in face_crops]
        valid_spatial = [spatial_scores[i] for i, v in enumerate(valid_face_flags) if v]
        spatial_score = float(np.mean(valid_spatial)) if valid_spatial else float(np.mean(spatial_scores))

        # 2. Frequency stream analysis
        freq_scores = [self.frequency_detector.analyze_crop(crop).frequency_score for crop in face_crops]
        valid_freq = [freq_scores[i] for i, v in enumerate(valid_face_flags) if v]
        frequency_score = float(np.mean(valid_freq)) if valid_freq else float(np.mean(freq_scores))

        # 3. Neural Temporal Stream Analysis using trained VideoDeepfakeDetector
        # Build sequence tensor: [1, T, 3, 224, 224]
        seq_len = min(16, len(face_crops))
        selected_crops = face_crops[:seq_len]
        norm_tensors = [FrameUtils.to_normalized_tensor(crop, target_size=(224, 224)).squeeze(0) for crop in selected_crops]
        seq_tensor = torch.stack(norm_tensors, dim=0).unsqueeze(0).to(self.device)  # [1, T, 3, H, W]

        with torch.no_grad():
            logits, probs, attn_weights = self.model(seq_tensor)
            neural_temporal_score = float(probs.cpu().item())
            attn = attn_weights.cpu().squeeze(0).tolist()

        # Segments breakdown across frames
        segments = []
        for i in range(len(selected_crops)):
            t_sec = timestamps[i] if i < len(timestamps) else round(i * 0.5, 2)
            w = attn[i] if i < len(attn) else 0.05
            segments.append({
                "index": i,
                "timestamp_sec": round(t_sec, 2),
                "attention_weight": round(w, 4),
                "spatial_score": round(spatial_scores[i], 4),
                "frequency_score": round(freq_scores[i], 4),
            })

        # 4. Evidence Fusion
        temporal_score = neural_temporal_score
        fusion_res = self.fusion_engine.fuse(
            spatial_score=spatial_score,
            frequency_score=frequency_score,
            temporal_score=temporal_score,
            is_video=True,
        )

        composite_score = fusion_res.composite_score
        confidence = fusion_res.confidence

        # Verdict
        if composite_score <= 0.40:
            verdict = "Likely Real"
        elif composite_score >= 0.55:
            verdict = "Possibly Fake"
        else:
            verdict = "Inconclusive"

        # Stability evaluation
        stability = "Stable" if 0.08 <= abs(composite_score - 0.5) else "Borderline"

        return {
            "verdict": verdict,
            "score": round(composite_score, 4),
            "confidence": round(confidence, 4),
            "spatial_score": round(spatial_score, 4),
            "temporal_score": round(temporal_score, 4),
            "frequency_score": round(frequency_score, 4),
            "stability": stability,
            "frames_sampled": len(sampled_frames),
            "frames_used": len(selected_crops),
            "duration": meta.duration_seconds,
            "segments": segments,
        }


# Global singleton instance for clean module-level API
_global_detector: Optional[VideoDetector] = None


def get_video_detector() -> VideoDetector:
    global _global_detector
    if _global_detector is None:
        _global_detector = VideoDetector()
    return _global_detector


def analyze_video(video_path: str) -> Dict[str, Any]:
    """Convenience function satisfying Section 30 API requirement."""
    detector = get_video_detector()
    return detector.analyze_video(video_path)
