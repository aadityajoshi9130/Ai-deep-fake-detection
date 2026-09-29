"""End-to-end Video Analysis Service for DeepGuard AI."""

from typing import Any, Callable, Dict, List, Optional
import numpy as np

from preprocessing.video import VideoPreprocessor, VideoMetadata, SampledFrame
from preprocessing.face import FaceDetector, FaceDetectionResult
from ml.spatial.inference import SpatialDetector, SpatialResult
from ml.temporal.inference import TemporalDetector, TemporalResult
from ml.frequency.inference import FrequencyDetector, FrequencyResult
from ml.fusion.fusion import TriViewFusionEngine, FusionResult
from explainability.heatmap import HeatmapGenerator
from explainability.suspicious_frames import SuspiciousFrameRanker, SuspiciousFrame
from explainability.evidence import EvidenceEngine, ForensicEvidence
from .stability_service import StabilityService, StabilityResult


class VideoAnalysisService:
    """Orchestrates end-to-end video deepfake detection across spatial, temporal, and frequency streams."""

    def __init__(self):
        self.face_detector = FaceDetector(target_size=(224, 224))
        self.spatial_detector = SpatialDetector()
        self.temporal_detector = TemporalDetector()
        self.frequency_detector = FrequencyDetector()
        self.fusion_engine = TriViewFusionEngine()

    def analyze_video(
        self,
        video_path: str,
        job_id: str = "vid_job",
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Execute complete video analysis pipeline with progress reporting."""
        def update_progress(pct: int, msg: str):
            if progress_callback:
                progress_callback(pct, msg)

        # 1. Metadata extraction
        update_progress(5, "Extracting video stream metadata...")
        meta = VideoPreprocessor.extract_metadata(video_path)

        # 2. Frame decimation & sampling (2 to 4 FPS)
        update_progress(15, f"Sampling representative frames (Duration: {meta.duration_seconds}s)...")
        sampled_frames: List[SampledFrame] = VideoPreprocessor.sample_frames(
            file_path=video_path,
            target_fps=2.5,
            max_frames=30,
            min_frames=6,
        )

        if not sampled_frames:
            raise ValueError(f"Could not extract any valid frames from {video_path}")

        raw_frames_rgb = [f.image_rgb for f in sampled_frames]
        frame_indices = [f.frame_index for f in sampled_frames]
        timestamps = [f.timestamp_sec for f in sampled_frames]

        # 3. Face detection and tracking
        update_progress(30, f"Running face detection across {len(sampled_frames)} frames...")
        face_crops: List[np.ndarray] = []
        face_bboxes: List[tuple] = []
        face_confidences: List[float] = []

        for frame in raw_frames_rgb:
            face_res = self.face_detector.get_primary_face(frame)
            face_crops.append(face_res.aligned_crop)
            face_bboxes.append(face_res.bbox)
            face_confidences.append(face_res.confidence)

        # 4. Spatial Stream Inference
        update_progress(50, "Executing Spatial stream (boundary & texture analysis)...")
        spatial_results: List[SpatialResult] = [
            self.spatial_detector.analyze_crop(crop) for crop in face_crops
        ]
        spatial_scores = [sr.spatial_score for sr in spatial_results]
        video_spatial_score = float(np.mean(spatial_scores))

        # 5. Temporal Stream Inference
        update_progress(65, "Executing Temporal stream (optical flow & motion jitter)...")
        temporal_res: TemporalResult = self.temporal_detector.analyze_sequence(face_crops)
        video_temporal_score = temporal_res.temporal_score

        # 6. Frequency Stream Inference
        update_progress(78, "Executing Frequency stream (FFT 2D power spectrum)...")
        freq_results: List[FrequencyResult] = [
            self.frequency_detector.analyze_crop(crop) for crop in face_crops
        ]
        freq_scores = [fr.frequency_score for fr in freq_results]
        video_frequency_score = float(np.mean(freq_scores))

        # 7. Tri-View Feature Fusion
        update_progress(88, "Synthesizing Tri-View feature fusion...")
        fusion_res: FusionResult = self.fusion_engine.fuse(
            spatial_score=video_spatial_score,
            frequency_score=video_frequency_score,
            temporal_score=video_temporal_score,
            is_video=True,
        )

        # 8. Suspicious Frame Ranking and Heatmaps
        update_progress(92, "Ranking suspicious frames and generating evidence heatmaps...")
        # Match temporal jitters length with frames length
        temporal_jitters = [temporal_res.jitter_score] * len(sampled_frames)
        if len(temporal_res.frame_deltas) > 0:
            for i, delta in enumerate(temporal_res.frame_deltas):
                if i < len(temporal_jitters):
                    temporal_jitters[i] = delta

        suspicious_frames: List[SuspiciousFrame] = SuspiciousFrameRanker.rank_frames(
            frame_indices=frame_indices,
            timestamps=timestamps,
            spatial_scores=spatial_scores,
            frequency_scores=freq_scores,
            temporal_jitters=temporal_jitters,
            frames_rgb=raw_frames_rgb,
            face_crops=face_crops,
            top_k=5,
        )

        # Add visual heatmaps to top suspicious frames
        for s_frame in suspicious_frames:
            # Find matching spatial result index
            match_idx = frame_indices.index(s_frame.frame_index)
            act_map = spatial_results[match_idx].activation_map
            crop = face_crops[match_idx]
            s_frame.heatmap_overlay = HeatmapGenerator.create_overlay(
                image_rgb=crop,
                activation_map=act_map,
                alpha=0.45,
            )

        timeline_data = SuspiciousFrameRanker.build_timeline(
            frame_indices=frame_indices,
            timestamps=timestamps,
            spatial_scores=spatial_scores,
            frequency_scores=freq_scores,
            temporal_jitters=temporal_jitters,
        )

        # 9. Evidence Engine Packaging
        evidence: ForensicEvidence = EvidenceEngine.generate_video_evidence(
            suspicious_frames=suspicious_frames,
            timeline_data=timeline_data,
            spatial_score=video_spatial_score,
            temporal_score=video_temporal_score,
            frequency_score=video_frequency_score,
            jitter_score=temporal_res.jitter_score,
            drift_score=temporal_res.drift_score,
        )

        # 10. Stability Check on representative frame
        update_progress(96, "Testing video prediction stability under compression...")
        rep_frame = raw_frames_rgb[0]
        def predict_rep_variant(img: np.ndarray) -> Dict[str, float]:
            sub_face = self.face_detector.get_primary_face(img).aligned_crop
            sub_s = self.spatial_detector.analyze_crop(sub_face).spatial_score
            sub_f = self.frequency_detector.analyze_crop(sub_face).frequency_score
            sub_fuse = self.fusion_engine.fuse(
                spatial_score=sub_s,
                frequency_score=sub_f,
                temporal_score=video_temporal_score,
                is_video=True,
            )
            return {
                "composite_score": sub_fuse.composite_score,
                "prediction": sub_fuse.prediction,
                "confidence": sub_fuse.confidence,
            }

        stability_res: StabilityResult = StabilityService.evaluate_image_stability(
            image_rgb=rep_frame,
            predict_fn=predict_rep_variant,
        )

        update_progress(100, "Analysis complete!")

        return {
            "job_id": job_id,
            "media_name": meta.file_path,
            "media_type": "video",
            "prediction": fusion_res.prediction,
            "label": fusion_res.label,
            "confidence": fusion_res.confidence,
            "confidence_percentage": fusion_res.confidence_percentage,
            "metadata": {
                "duration_seconds": meta.duration_seconds,
                "fps": meta.fps,
                "total_frames": meta.total_frames,
                "sampled_frames_count": len(sampled_frames),
                "resolution": f"{meta.width}x{meta.height}",
                "file_size_mb": meta.file_size_mb,
            },
            "analysis": {
                "spatial": fusion_res.spatial_score,
                "temporal": fusion_res.temporal_score,
                "frequency": fusion_res.frequency_score,
                "composite": fusion_res.composite_score,
            },
            "stability": {
                "status": stability_res.status,
                "score_variance": stability_res.score_variance,
                "max_delta": stability_res.max_delta,
                "recommendation": stability_res.recommendation,
                "variants": [
                    {
                        "variant": v.variant_name,
                        "score": v.composite_score,
                        "prediction": v.prediction,
                        "confidence": v.confidence,
                    }
                    for v in stability_res.variants
                ],
            },
            "evidence": {
                "media_type": "video",
                "face_detected": True,
                "is_fallback_face": False,
                "bounding_box": None,
                "key_findings": evidence.key_findings,
                "suspicious_frames": [
                    {
                        "rank": sf.rank,
                        "frame_index": sf.frame_index,
                        "timestamp_sec": sf.timestamp_sec,
                        "composite_score": sf.composite_score,
                        "spatial_score": sf.spatial_score,
                        "frequency_score": sf.frequency_score,
                        "temporal_jitter": sf.temporal_jitter,
                        "reason": sf.reason,
                    }
                    for sf in suspicious_frames
                ],
                "timeline": timeline_data,
            },
            "summary_explanation": fusion_res.summary_explanation,
            # In-memory assets for visual rendering
            "vis_assets": {
                "suspicious_frames_objs": suspicious_frames,
                "timeline_data": timeline_data,
                "top_heatmap": suspicious_frames[0].heatmap_overlay if suspicious_frames else None,
            },
        }
