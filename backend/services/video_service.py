"""End-to-end Video Analysis Service for DeepGuard AI.
Coordinates frame extraction, face tracking, spatial analysis, temporal optical flow,
frequency spectra, Tri-View evidence fusion, and stability testing.
"""

from typing import Any, Callable, Dict, List, Optional
import time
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
from backend.config import settings


class VideoAnalysisService:
    """Orchestrates end-to-end video deepfake detection across spatial, temporal, and frequency streams."""

    def __init__(self):
        self.face_detector = FaceDetector(target_size=(224, 224))
        self.spatial_detector = SpatialDetector()
        self.temporal_detector = TemporalDetector()
        self.frequency_detector = FrequencyDetector()
        self.fusion_engine = TriViewFusionEngine(
            video_weights={
                "spatial": settings.VIDEO_SPATIAL_WEIGHT,
                "temporal": settings.VIDEO_TEMPORAL_WEIGHT,
                "frequency": settings.VIDEO_FREQUENCY_WEIGHT,
            },
            image_weights={
                "spatial": settings.IMAGE_SPATIAL_WEIGHT,
                "temporal": 0.0,
                "frequency": settings.IMAGE_FREQUENCY_WEIGHT,
            },
            fake_threshold=settings.FAKE_THRESHOLD,
            real_threshold=settings.AUTHENTIC_THRESHOLD,
        )

    def analyze_video(
        self,
        video_path: str,
        job_id: str = "vid_job",
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Execute complete video analysis pipeline with stage-based progress reporting."""
        started_at = time.perf_counter()

        def update_progress(pct: int, msg: str):
            if progress_callback:
                progress_callback(pct, msg)

        # 1. Metadata extraction
        update_progress(10, "Preparing file & extracting video metadata...")
        meta = VideoPreprocessor.extract_metadata(video_path)

        # 2. Frame decimation & sampling
        update_progress(25, f"Sampling representative frames ({meta.duration_seconds}s sequence)...")
        sampled_frames: List[SampledFrame] = VideoPreprocessor.sample_frames(
            file_path=video_path,
            target_fps=settings.VIDEO_TARGET_FPS,
            max_frames=settings.VIDEO_MAX_FRAMES,
            min_frames=settings.VIDEO_MIN_FRAMES,
        )

        if not sampled_frames:
            raise ValueError(f"Could not extract any usable video frames from {video_path}")

        raw_frames_rgb = [f.image_rgb for f in sampled_frames]
        frame_indices = [f.frame_index for f in sampled_frames]
        timestamps = [f.timestamp_sec for f in sampled_frames]

        # 3. Face detection and tracking
        update_progress(40, f"Checking visual patterns: tracking faces across {len(sampled_frames)} frames...")
        face_crops: List[np.ndarray] = []
        face_bboxes: List[tuple] = []
        face_confidences: List[float] = []
        face_fallbacks: List[bool] = []

        for frame in raw_frames_rgb:
            face_res = self.face_detector.get_primary_face(frame)
            face_crops.append(face_res.aligned_crop)
            face_bboxes.append(face_res.bbox)
            face_confidences.append(face_res.confidence)
            face_fallbacks.append(face_res.is_fallback or getattr(face_res, "fallback_status", False))

        # Facial Evidence Quality Check
        valid_face_indices = [
            i for i, (c, fb) in enumerate(zip(face_confidences, face_fallbacks))
            if c > 0.50 and not fb
        ]
        face_detection_ratio = len(valid_face_indices) / max(len(raw_frames_rgb), 1)
        mean_face_confidence = float(np.mean([face_confidences[i] for i in valid_face_indices])) if valid_face_indices else 0.0
        face_widths = [face_bboxes[i][2] for i in valid_face_indices] if valid_face_indices else []
        mean_face_width = float(np.mean(face_widths)) if face_widths else 0.0

        insufficient_evidence = False
        insufficient_reason = ""
        if len(valid_face_indices) < 3 or face_detection_ratio < 0.20:
            insufficient_evidence = True
            insufficient_reason = f"Low facial detection rate ({face_detection_ratio * 100:.1f}% usable facial frames)"
        elif mean_face_width < 45.0:
            insufficient_evidence = True
            insufficient_reason = f"Facial resolution too low ({mean_face_width:.0f}px width; minimum 50px required)"
        elif mean_face_confidence < 0.48:
            insufficient_evidence = True
            insufficient_reason = f"Low facial detection confidence (mean confidence: {mean_face_confidence:.2f})"

        # 4. Spatial Stream Inference
        update_progress(55, "Checking visual patterns: boundary seams & texture continuity...")
        spatial_results: List[SpatialResult] = [
            self.spatial_detector.analyze_crop(crop) for crop in face_crops
        ]
        spatial_scores = [sr.spatial_score for sr in spatial_results]
        
        # Prioritize non-fallback detected faces for spatial/frequency scores
        if valid_face_indices:
            video_spatial_score = float(np.mean([spatial_scores[i] for i in valid_face_indices]))
        else:
            video_spatial_score = float(np.mean(spatial_scores))

        # 5. Temporal Stream Inference (Deepfake facial dynamics & optical flow)
        update_progress(70, "Checking movement patterns: BiGRU neural temporal dynamics & facial optical flow...")
        temporal_res: TemporalResult = self.temporal_detector.analyze_sequence(face_crops)
        video_temporal_score = temporal_res.temporal_score

        # 6. Frequency Stream Inference
        update_progress(82, "Checking image patterns: 2D FFT spectral decay across frames...")
        freq_results: List[FrequencyResult] = [
            self.frequency_detector.analyze_crop(crop) for crop in face_crops
        ]
        freq_scores = [fr.frequency_score for fr in freq_results]
        if valid_face_indices:
            video_frequency_score = float(np.mean([freq_scores[i] for i in valid_face_indices]))
        else:
            video_frequency_score = float(np.mean(freq_scores))

        # 7. Tri-View Feature Fusion
        update_progress(90, "Combining results from all evidence streams...")
        fusion_res: FusionResult = self.fusion_engine.fuse(
            spatial_score=video_spatial_score,
            frequency_score=video_frequency_score,
            temporal_score=video_temporal_score,
            is_video=True,
        )

        # 8. Suspicious Frame Ranking and Heatmaps
        update_progress(94, "Ranking suspicious frames and generating visual evidence...")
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

        # 10. Stability Check across the complete sampled sequence
        update_progress(97, "Testing video stability across resize, compression, and brightness...")
        def predict_video_variant(frames: List[np.ndarray]) -> Dict[str, float]:
            variant_crops = [
                self.face_detector.get_primary_face(frame).aligned_crop for frame in frames
            ]
            sub_s = float(np.mean([
                self.spatial_detector.analyze_crop(crop).spatial_score
                for crop in variant_crops
            ]))
            sub_f = float(np.mean([
                self.frequency_detector.analyze_crop(crop).frequency_score
                for crop in variant_crops
            ]))
            sub_temporal = self.temporal_detector.analyze_sequence(variant_crops).temporal_score
            sub_fuse = self.fusion_engine.fuse(
                spatial_score=sub_s,
                frequency_score=sub_f,
                temporal_score=sub_temporal,
                is_video=True,
            )
            return {
                "composite_score": sub_fuse.composite_score,
                "prediction": sub_fuse.prediction,
                "confidence": sub_fuse.confidence,
            }

        stability_res: StabilityResult = StabilityService.evaluate_video_stability(
            frames_rgb=raw_frames_rgb,
            predict_fn=predict_video_variant,
            stable_threshold=settings.STABILITY_DELTA_STABLE,
            unstable_threshold=settings.STABILITY_DELTA_MODERATE,
        )

        update_progress(100, "Analysis complete")

        # Map to standard understandable states: LIKELY REAL, POSSIBLY FAKE, INSUFFICIENT EVIDENCE / INCONCLUSIVE
        composite_score = fusion_res.composite_score
        if insufficient_evidence:
            user_verdict = "Insufficient Evidence"
            verdict_label = "inconclusive"
            confidence_val = None
            confidence_pct = None
            conf_status = f"Insufficient Evidence: {insufficient_reason}"
            why_explanation = "The system could not obtain enough reliable facial evidence to make a confident determination."
        elif composite_score <= settings.AUTHENTIC_THRESHOLD:
            user_verdict = "Likely Real"
            verdict_label = "real"
            confidence_val = round(fusion_res.confidence * 100, 1)
            confidence_pct = fusion_res.confidence_percentage
            conf_status = "Uncalibrated fusion score; not a probability."
            why_explanation = "Natural facial movement continuity and consistent temporal dynamics observed across frames."
        elif composite_score >= settings.FAKE_THRESHOLD:
            user_verdict = "Possibly Fake"
            verdict_label = "fake"
            confidence_val = round(fusion_res.confidence * 100, 1)
            confidence_pct = fusion_res.confidence_percentage
            conf_status = "Uncalibrated fusion score; not a probability."
            if video_temporal_score > 0.5:
                why_explanation = "Strong temporal inconsistency detected across facial frames."
            elif video_spatial_score > 0.5:
                why_explanation = "Visual boundary seams and texture inconsistencies detected in facial regions."
            else:
                why_explanation = "Anomalous high-frequency spectral patterns detected across frames."
        else:
            user_verdict = "Inconclusive"
            verdict_label = "inconclusive"
            confidence_val = None
            confidence_pct = None
            conf_status = "Uncalibrated fusion score; not a probability."
            why_explanation = "Multi-stream evidence was ambiguous and did not cross the confidence thresholds."

        # Plain language explanations
        visual_status = "Unusual patterns detected" if video_spatial_score > 0.5 else "Nominal visual patterns"
        movement_status = "Unusual motion jitter / drift" if video_temporal_score > 0.5 else "Natural inter-frame motion"
        pattern_status = "Unusual spectral patterns" if video_frequency_score > 0.5 else "Standard frequency decay"

        if stability_res.status == "STABLE":
            stability_explanation = "The result stayed consistent after small modifications to the file (resizing, compression)."
        elif stability_res.status == "MODERATELY STABLE":
            stability_explanation = "The result showed minor variations under file changes, but remained generally consistent."
        else:
            stability_explanation = "The result changed noticeably after small file modifications; this result should be treated with more caution."

        what_this_means = (
            "DeepGuard AI checked visual facial boundaries, inter-frame motion continuity, and frequency decay. "
            "Model confidence represents statistical anomaly scores and should be treated as an estimate, "
            "not as absolute proof that the media is authentic or manipulated."
        )

        return {
            "job_id": job_id,
            "media_name": meta.file_path,
            "media_type": "video",
            "prediction": user_verdict,
            "label": verdict_label,
            "confidence": confidence_val,
            "confidence_percentage": confidence_pct,
            "raw_score": round(composite_score, 4),
            "calibrated_confidence": None,
            "score_type": "uncalibrated_anomaly_score",
            "confidence_status": conf_status,
            "decision_category": user_verdict,
            "why_explanation": why_explanation,
            "explanation": why_explanation,
            "sub_category": ("MORPHED / MANIPULATED" if video_temporal_score > 0.5 else ("AI-GENERATED / SYNTHETIC" if video_frequency_score > 0.5 else "NON-AUTHENTIC DETECTED")) if verdict_label == "fake" else None,
            # User-Facing Structured Checks
            "checks": {
                "visual": {
                    "name": "Visual Check",
                    "status": visual_status,
                    "score": round(video_spatial_score, 3),
                    "summary": f"Spatial texture and boundary continuity across {len(sampled_frames)} frames (score: {video_spatial_score:.2f}).",
                },
                "movement": {
                    "name": "Movement Check",
                    "status": movement_status,
                    "score": round(video_temporal_score, 3),
                    "summary": f"Optical flow acceleration variance and identity drift (score: {video_temporal_score:.2f}).",
                },
                "pattern": {
                    "name": "Image Pattern Check",
                    "status": pattern_status,
                    "score": round(video_frequency_score, 3),
                    "summary": f"Average 2D FFT spectral decay across sampled frames (score: {video_frequency_score:.2f}).",
                },
            },
            "metadata": {
                "duration_seconds": meta.duration_seconds,
                "fps": meta.fps,
                "total_frames": meta.total_frames,
                "sampled_frames_count": len(sampled_frames),
                "resolution": f"{meta.width}x{meta.height}",
                "file_size_mb": meta.file_size_mb,
            },
            "analysis": {
                "spatial": round(video_spatial_score, 4),
                "temporal": round(video_temporal_score, 4),
                "frequency": round(video_frequency_score, 4),
                "composite": round(composite_score, 4),
            },
            "stability": {
                "status": stability_res.status,
                "score_variance": stability_res.score_variance,
                "max_delta": stability_res.max_delta,
                "recommendation": stability_res.recommendation,
                "explanation": stability_explanation,
                "method": stability_res.method,
                "thresholds": stability_res.thresholds,
                "variants": [
                    {
                        "variant": v.variant_name,
                        "score": round(v.composite_score, 3),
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
            "timeline": timeline_data,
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
            "summary_explanation": fusion_res.summary_explanation,
            "what_this_means": what_this_means,
            "processing_time_seconds": round(time.perf_counter() - started_at, 4),
            "explanation_method": "Grad-CAM for per-frame fake-class logits",
            "technical_details": {
                "optical_flow_method": "Gunnar Farneback Dense Flow",
                "jitter_score": round(temporal_res.jitter_score, 4),
                "identity_drift_score": round(temporal_res.drift_score, 4),
                "sampled_fps": settings.VIDEO_TARGET_FPS,
                "face_detection_ratio": round(face_detection_ratio, 3),
                "mean_face_confidence": round(mean_face_confidence, 3),
                "mean_face_width": round(mean_face_width, 1),
                "insufficient_evidence": insufficient_evidence,
                "insufficient_reason": insufficient_reason if insufficient_evidence else None,
                "weights_used": {
                    "spatial": settings.VIDEO_SPATIAL_WEIGHT,
                    "temporal": settings.VIDEO_TEMPORAL_WEIGHT,
                    "frequency": settings.VIDEO_FREQUENCY_WEIGHT,
                },
                "temporal_attention": [
                    {
                        "frame_index": frame_indices[index],
                        "timestamp_sec": timestamps[index],
                        "weight": round(weight, 5),
                    }
                    for index, weight in enumerate(temporal_res.attention_weights or [])
                    if index < len(frame_indices)
                ],
            },
            # In-memory assets for visual rendering
            "vis_assets": {
                "suspicious_frames_objs": suspicious_frames,
                "timeline_data": timeline_data,
                "top_heatmap": suspicious_frames[0].heatmap_overlay if suspicious_frames else None,
            },
        }
