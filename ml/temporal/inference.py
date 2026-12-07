"""Temporal stream inference detector for video consistency and flicker detection."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from .model import TemporalConsistencyModel
import torch
from preprocessing.frames import FrameUtils
from src.models.video_detector import VideoDeepfakeDetector


@dataclass
class TemporalResult:
    """Stores temporal stream analysis metrics across frame sequence."""
    temporal_score: float  # 0.0 (Smooth / Authentic) to 1.0 (Jitter / Flickering Deepfake)
    jitter_score: float  # Optical flow acceleration variance
    drift_score: float  # Color and structural representation drift variance
    frame_deltas: List[float]  # Transition deltas per frame pair (for timeline chart)
    verdict: str
    attention_weights: List[float] = field(default_factory=list)


class TemporalDetector:
    """Temporal domain detector inspecting inter-frame motion consistency and learned neural sequences."""

    def __init__(self, checkpoint_path: Optional[str] = None):
        self.model = TemporalConsistencyModel()
        self.device = torch.device("cpu")
        root = Path(__file__).resolve().parents[2]
        resolved_checkpoint = Path(checkpoint_path) if checkpoint_path else root / "models" / "video" / "best_model.pt"
        if not resolved_checkpoint.is_absolute():
            resolved_checkpoint = root / resolved_checkpoint
        if not resolved_checkpoint.is_file():
            raise FileNotFoundError(f"Trained temporal checkpoint not found: {resolved_checkpoint}")

        self.neural_detector = VideoDeepfakeDetector(
            pretrained_backbone_path=None,
            feature_dim=128,
            hidden_dim=64,
            num_temporal_layers=2,
            dropout=0.35,
        ).to(self.device)
        try:
            checkpoint = torch.load(resolved_checkpoint, map_location=self.device, weights_only=False)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            self.neural_detector.load_state_dict(state_dict, strict=True)
        except (OSError, RuntimeError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                f"Could not load trained temporal checkpoint '{resolved_checkpoint}': {exc}"
            ) from exc
        self.neural_detector.eval()

    def _predict_neural_sequence(self, frames_rgb: List[np.ndarray]) -> Optional[Tuple[float, List[float]]]:
        """Return the trained model score and learned per-frame attention."""
        if len(frames_rgb) < 3:
            return None
        seq_len = min(16, len(frames_rgb))
        sub_seq = frames_rgb[:seq_len]
        tensors = [FrameUtils.to_normalized_tensor(f, target_size=(224, 224)).squeeze(0) for f in sub_seq]
        x_seq = torch.stack(tensors, dim=0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            _, probs, attention = self.neural_detector(x_seq)
        return float(probs.cpu().item()), [float(value) for value in attention[0].cpu().tolist()]

    def analyze_sequence(self, frames_rgb: List[np.ndarray]) -> TemporalResult:
        """Run temporal analysis across a temporal sequence of frames."""
        if len(frames_rgb) < 3:
            raise ValueError("Temporal inference requires at least three decoded frames")

        jitter_score, frame_jitters = self.model.compute_optical_flow_jitter(frames_rgb)
        drift_score, frame_drifts = self.model.compute_embedding_drift(frames_rgb)

        # Per-frame composite transition delta
        n_pairs = min(len(frame_jitters), len(frame_drifts))
        frame_deltas = [
            round(0.6 * frame_jitters[i] + 0.4 * frame_drifts[i], 4)
            for i in range(n_pairs)
        ]

        neural_result = self._predict_neural_sequence(frames_rgb)
        if neural_result is not None:
            neural_score, attention_weights = neural_result
            # Fused neural sequence prediction with physical optical flow motion continuity
            fused_temporal = 0.90 * neural_score + 0.10 * jitter_score
        else:
            attention_weights = []
            fused_temporal = 0.60 * jitter_score + 0.40 * drift_score

        fused_temporal = float(np.clip(fused_temporal, 0.02, 0.98))

        if fused_temporal > 0.65:
            verdict = "High Temporal Inconsistency (Inter-frame Jitter & Flickering)"
        elif fused_temporal > 0.45:
            verdict = "Moderate Inter-frame Motion Irregularity"
        else:
            verdict = "Smooth & Natural Temporal Motion Continuity"

        return TemporalResult(
            temporal_score=round(fused_temporal, 4),
            jitter_score=round(jitter_score, 4),
            drift_score=round(drift_score, 4),
            frame_deltas=frame_deltas,
            verdict=verdict,
            attention_weights=attention_weights,
        )

    def analyze_bursts(self, bursts: List[List[np.ndarray]]) -> TemporalResult:
        """Run temporal optical flow and drift analysis across multiple consecutive frame bursts."""
        if not bursts:
            return TemporalResult(
                temporal_score=0.10,
                jitter_score=0.10,
                drift_score=0.10,
                frame_deltas=[0.10],
                verdict="Insufficient Frames for Temporal Modeling",
            )

        valid_bursts = [b for b in bursts if len(b) >= 3]
        if not valid_bursts:
            raise ValueError("Temporal inference requires at least one burst with three decoded frames")

        burst_results = [self.analyze_sequence(b) for b in valid_bursts]
        mean_jitter = float(np.mean([r.jitter_score for r in burst_results]))
        mean_drift = float(np.mean([r.drift_score for r in burst_results]))
        mean_temporal = float(np.mean([r.temporal_score for r in burst_results]))
        fused = float(np.clip(mean_temporal, 0.02, 0.98))

        all_deltas = []
        for r in burst_results:
            all_deltas.extend(r.frame_deltas)

        if fused > 0.62:
            verdict = "High Temporal Inconsistency (Inter-frame Jitter & Flickering)"
        elif fused > 0.38:
            verdict = "Moderate Inter-frame Motion Irregularity"
        else:
            verdict = "Smooth & Natural Temporal Motion Continuity"

        return TemporalResult(
            temporal_score=round(fused, 4),
            jitter_score=round(mean_jitter, 4),
            drift_score=round(mean_drift, 4),
            frame_deltas=all_deltas if all_deltas else [round(fused, 4)],
            verdict=verdict,
            attention_weights=[],
        )
