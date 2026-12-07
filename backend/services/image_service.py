"""End-to-end Image Analysis Service for DeepGuard AI.
Coordinates face detection, visual check, image pattern check, evidence synthesis, and stability verification.
"""

from typing import Any, Callable, Dict, Optional, Tuple
import hashlib
import json
import logging
import os
import time
import uuid
import cv2
import numpy as np

from preprocessing.face import FaceDetector, FaceDetectionResult
from preprocessing.image import ImagePreprocessor
from ml.spatial.inference import SpatialDetector, SpatialResult
from ml.frequency.inference import FrequencyDetector, FrequencyResult
from ml.fusion.fusion import TriViewFusionEngine, FusionResult
from explainability.heatmap import HeatmapGenerator
from explainability.evidence import EvidenceEngine, ForensicEvidence
from .stability_service import StabilityService, StabilityResult
from backend.config import settings

logger = logging.getLogger("deepguard.inference")
logger.setLevel(logging.INFO)


class _NoUsableFaceError(ValueError):
    """Raised when a stability variant cannot provide a reliable face crop."""


class ImageAnalysisService:
    """Orchestrates end-to-end image deepfake detection, explainability, and stability testing."""

    def __init__(self):
        self.face_detector = FaceDetector(target_size=(224, 224))
        self.spatial_detector = SpatialDetector()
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
            fake_threshold=settings.IMAGE_FAKE_THRESHOLD,
            real_threshold=settings.IMAGE_AUTHENTIC_THRESHOLD,
        )

    def analyze_image(
        self,
        image_rgb: np.ndarray,
        job_id: str = "img_job",
        media_name: str = "image.jpg",
        progress_callback: Optional[Callable[[int, str], None]] = None,
        diagnostic_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute complete image analysis pipeline with real stage progress updates."""
        started_at = time.perf_counter()
        diagnostic_context = diagnostic_context or {}
        request_id = str(diagnostic_context.get("request_id") or uuid.uuid4().hex)

        def update_progress(pct: int, msg: str):
            if progress_callback:
                progress_callback(pct, msg)

        # Stage 1: File Preparation & Dimensions
        update_progress(15, "Preparing file & standardizing image representation...")
        h, w = image_rgb.shape[:2]
        contiguous_image = np.ascontiguousarray(image_rgb)
        logger.info(
            "image_input_diagnostics=%s",
            json.dumps(
                {
                    **diagnostic_context,
                    "request_id": request_id,
                    "filename": diagnostic_context.get(
                        "filename",
                        f"<redacted>{os.path.splitext(media_name)[1].lower()[:16]}",
                    ),
                    "decoded_rgb_sha256": hashlib.sha256(contiguous_image.tobytes()).hexdigest(),
                    "decoded_shape": list(image_rgb.shape),
                    "decoded_dtype": str(image_rgb.dtype),
                    "decoded_min": int(np.min(image_rgb)),
                    "decoded_max": int(np.max(image_rgb)),
                    "decoded_mean": float(np.mean(image_rgb)),
                    "decoded_std": float(np.std(image_rgb)),
                },
                sort_keys=True,
            ),
        )

        # Stage 2: Face Detection & Alignment
        update_progress(35, "Checking visual patterns: localizing face & alignment...")
        faces = self.face_detector.detect_faces(image_rgb, max_faces=1)
        usable_faces = [
            face for face in faces
            if not face.is_fallback
            and not face.fallback_status
            and face.confidence > 0.50
        ]
        if not usable_faces:
            if faces:
                reason = "No reliable face could be localized; only a fallback face crop was available."
            else:
                reason = "No usable face was detected in the image."
            logger.info(
                "image_inference_result=%s",
                json.dumps(
                    {
                        "request_id": request_id,
                        "face_detection_count": len(faces),
                        "face_crop_dimensions": None,
                        "prediction": "Inconclusive",
                        "spatial_score": None,
                        "frequency_score": None,
                        "composite_score": None,
                        "fake_threshold": settings.IMAGE_FAKE_THRESHOLD,
                        "real_threshold": settings.IMAGE_AUTHENTIC_THRESHOLD,
                        "reason": reason,
                    },
                    sort_keys=True,
                ),
            )
            update_progress(100, reason)
            return {
                "job_id": job_id,
                "request_id": request_id,
                "media_name": media_name,
                "media_type": "image",
                "prediction": "Inconclusive",
                "label": "inconclusive",
                "confidence": None,
                "confidence_percentage": "Inconclusive",
                "raw_score": None,
                "calibrated_confidence": None,
                "score_type": "unavailable",
                "confidence_status": "Unavailable — no reliable face was detected.",
                "decision_category": "Inconclusive",
                "sub_category": None,
                "checks": {
                    "visual": {
                        "name": "Visual Check",
                        "status": "Unavailable",
                        "score": None,
                        "summary": reason,
                    },
                    "pattern": {
                        "name": "Image Pattern Check",
                        "status": "Unavailable",
                        "score": None,
                        "summary": "Frequency analysis was not fused because no reliable face was detected.",
                    },
                    "movement": {
                        "name": "Movement Check",
                        "status": "Not applicable — image input",
                        "score": None,
                        "summary": "Movement analysis is performed on multi-frame video files.",
                    },
                },
                "analysis": {
                    "spatial": None,
                    "temporal": None,
                    "frequency": None,
                    "composite": None,
                },
                "stability": {
                    "status": "NOT AVAILABLE",
                    "score_variance": None,
                    "max_delta": None,
                    "recommendation": reason,
                    "explanation": reason,
                    "method": None,
                    "thresholds": None,
                    "variants": [],
                },
                "evidence": {
                    "media_type": "image",
                    "face_detected": False,
                    "is_fallback_face": bool(faces),
                    "bounding_box": None,
                    "key_findings": [reason],
                    "suspicious_frames": [],
                    "timeline": [],
                },
                "summary_explanation": reason,
                "what_this_means": reason,
                "inconclusive_reason": reason,
                "processing_time_seconds": round(time.perf_counter() - started_at, 4),
                "explanation_method": "unavailable",
                "technical_details": {
                    "face_detection_count": len(faces),
                    "face_detector_used": "fallback" if faces else "none",
                    "face_crop_dimensions": None,
                    "resolution_analyzed": f"{w}x{h}",
                    "inconclusive_reason": reason,
                },
                "vis_assets": {},
            }

        primary_face: FaceDetectionResult = usable_faces[0]
        crop_to_analyze = primary_face.aligned_crop

        # Stage 3: Visual Check (Spatial Boundary & Texture)
        update_progress(55, "Checking visual patterns: boundary seams & skin texture...")
        spatial_res: SpatialResult = self.spatial_detector.analyze_crop(
            crop_to_analyze,
            model_input=image_rgb,
            request_id=request_id,
        )

        # Stage 4: Image Pattern Check (2D FFT Frequency Spectrum & Sensor Noise)
        update_progress(75, "Checking image patterns: 2D FFT spectral decay & sensor noise...")
        freq_res: FrequencyResult = self.frequency_detector.analyze_crop(crop_to_analyze, full_frame=image_rgb)

        # Stage 5: Evidence Fusion using configured image weights and validation-derived cutoffs.
        update_progress(88, "Combining results from all checks...")
        fusion_res: FusionResult = self.fusion_engine.fuse(
            spatial_score=spatial_res.spatial_score,
            frequency_score=freq_res.frequency_score,
            temporal_score=None,
            is_video=False,
        )
        composite_score = fusion_res.composite_score

        # Visual Explainability (Heatmap and Bounding Box)
        heatmap_crop = HeatmapGenerator.create_overlay(
            image_rgb=image_rgb,
            activation_map=spatial_res.activation_map,
            alpha=0.45,
        )

        boxed_image = HeatmapGenerator.draw_bounding_box(
            image_rgb=image_rgb,
            bbox=primary_face.bbox,
            label="Analyzed Area",
            score=primary_face.confidence,
        )

        # Forensic Evidence packaging
        evidence: ForensicEvidence = EvidenceEngine.generate_image_evidence(
            original_rgb=image_rgb,
            bbox=primary_face.bbox,
            is_fallback_face=primary_face.is_fallback,
            heatmap_overlay=heatmap_crop,
            magnitude_spectrum=freq_res.magnitude_spectrum,
            spatial_score=spatial_res.spatial_score,
            frequency_score=freq_res.frequency_score,
            boundary_score=spatial_res.boundary_score,
            texture_score=spatial_res.texture_score,
        )

        # Stage 6: Stability Verification
        update_progress(94, "Checking stability across perturbations...")
        def predict_variant(img: np.ndarray) -> Dict[str, float]:
            sub_faces = self.face_detector.detect_faces(img, max_faces=1)
            sub_usable_faces = [
                face for face in sub_faces
                if not face.is_fallback
                and not face.fallback_status
                and face.confidence > 0.50
            ]
            if not sub_usable_faces:
                raise _NoUsableFaceError("A stability variant did not contain a reliably detected face.")
            sub_crop = sub_usable_faces[0].aligned_crop
            sub_s = self.spatial_detector.analyze_crop(
                sub_crop,
                model_input=img,
                request_id=f"{request_id}:stability",
            ).spatial_score
            sub_f = self.frequency_detector.analyze_crop(sub_crop, full_frame=img).frequency_score
            sub_fuse = self.fusion_engine.fuse(sub_s, sub_f, is_video=False)
            return {
                "composite_score": sub_fuse.composite_score,
                "prediction": sub_fuse.prediction,
                "confidence": sub_fuse.confidence,
            }

        try:
            stability_res: Optional[StabilityResult] = StabilityService.evaluate_image_stability(
                image_rgb=image_rgb,
                predict_fn=predict_variant,
                stable_threshold=settings.STABILITY_DELTA_STABLE,
                unstable_threshold=settings.STABILITY_DELTA_MODERATE,
            )
        except _NoUsableFaceError as exc:
            stability_res = None
            logger.info(
                "image_stability_unavailable=%s",
                json.dumps({"request_id": request_id, "reason": str(exc)}, sort_keys=True),
            )

        update_progress(100, "Analysis complete")

        # Map to 3 standard understandable states: LIKELY REAL, POSSIBLY FAKE, INCONCLUSIVE
        if composite_score <= settings.IMAGE_AUTHENTIC_THRESHOLD:
            user_verdict = "Likely Real"
            verdict_label = "real"
            confidence_val = round(fusion_res.confidence * 100, 1)
            confidence_percentage = fusion_res.confidence_percentage
            confidence_status = "Uncalibrated fusion score; not a probability."
            what_this_means = (
                "DeepGuard AI checked visual facial features, boundary seams, and frequency patterns. "
                "The analysis found nominal visual cues and natural sensor noise consistent with an authentic photograph."
            )
        elif composite_score >= settings.IMAGE_FAKE_THRESHOLD:
            user_verdict = "Possibly Fake"
            verdict_label = "fake"
            confidence_val = round(fusion_res.confidence * 100, 1)
            confidence_percentage = fusion_res.confidence_percentage
            confidence_status = "Uncalibrated fusion score; not a probability."
            what_this_means = (
                "DeepGuard AI detected elevated anomaly signals in facial boundary continuity, surface textures, "
                "or frequency spectrum characteristics consistent with AI synthesis or manipulation."
            )
        else:
            user_verdict = "Inconclusive"
            verdict_label = "inconclusive"
            confidence_val = None
            confidence_percentage = "Inconclusive"
            confidence_status = "Uncalibrated fusion score; not a probability."
            what_this_means = (
                "DeepGuard AI evaluated visual features and frequency patterns. "
                f"The detection score sits within the uncertainty margin "
                f"({settings.IMAGE_AUTHENTIC_THRESHOLD:.4f}–{settings.IMAGE_FAKE_THRESHOLD:.4f}). "
                "There is not enough definitive evidence to make a reliable decision. Caution is advised."
            )

        logger.info(
            "image_inference_result=%s",
            json.dumps(
                {
                    "request_id": request_id,
                    "face_detection_count": len(faces),
                    "face_crop_dimensions": list(crop_to_analyze.shape),
                    "model_input_dimensions": list(image_rgb.shape),
                    "raw_logits": spatial_res.raw_logits,
                    "raw_probability": spatial_res.raw_probability,
                    "temperature_scaled_probability": spatial_res.deep_score,
                    "spatial_score": spatial_res.spatial_score,
                    "frequency_score": freq_res.frequency_score,
                    "composite_score": composite_score,
                    "fake_threshold": settings.IMAGE_FAKE_THRESHOLD,
                    "real_threshold": settings.IMAGE_AUTHENTIC_THRESHOLD,
                    "prediction": user_verdict,
                },
                sort_keys=True,
            ),
        )

        # Plain language explanations
        visual_status = "Unusual patterns detected" if spatial_res.spatial_score > 0.45 else "Nominal visual patterns"
        pattern_status = "Unusual spectral patterns" if freq_res.frequency_score > 0.45 else "Standard frequency decay"

        if stability_res is None:
            stability_explanation = "Stability analysis was unavailable because a transformed image did not yield a reliable face."
        elif stability_res.status == "STABLE":
            stability_explanation = "The result stayed consistent after small modifications to the file (resizing, compression)."
        elif stability_res.status == "MODERATELY STABLE":
            stability_explanation = "The result showed minor variations under file changes, but remained generally consistent."
        else:
            stability_explanation = "The result changed noticeably after small file modifications; this result should be treated with more caution."

        face_meta = primary_face.metadata if hasattr(primary_face, "metadata") else {}

        return {
            "job_id": job_id,
            "request_id": request_id,
            "media_name": media_name,
            "media_type": "image",
            "prediction": user_verdict,
            "label": verdict_label,
            "confidence": confidence_val,
            "confidence_percentage": confidence_percentage,
            "raw_score": round(composite_score, 4),
            "calibrated_confidence": None,
            "score_type": "uncalibrated_anomaly_score",
            "confidence_status": confidence_status,
            "decision_category": user_verdict,
            "sub_category": ("AI-GENERATED / SYNTHETIC" if freq_res.frequency_score > spatial_res.spatial_score else "MORPHED / MANIPULATED") if verdict_label == "fake" else None,
            # User-Facing Structured Checks
            "checks": {
                "visual": {
                    "name": "Visual Check",
                    "status": visual_status,
                    "score": round(spatial_res.spatial_score, 3),
                    "summary": f"Analyzed facial boundaries and texture continuity (score: {spatial_res.spatial_score:.2f}).",
                },
                "pattern": {
                    "name": "Image Pattern Check",
                    "status": pattern_status,
                    "score": round(freq_res.frequency_score, 3),
                    "summary": f"Azimuthal 2D FFT spectral decay and periodic grid inspection (score: {freq_res.frequency_score:.2f}).",
                },
                "movement": {
                    "name": "Movement Check",
                    "status": "Not applicable — image input",
                    "score": None,
                    "summary": "Movement analysis is performed on multi-frame video files.",
                },
            },
            "analysis": {
                "spatial": round(spatial_res.spatial_score, 4),
                "temporal": None,
                "frequency": round(freq_res.frequency_score, 4),
                "composite": round(composite_score, 4),
            },
            "stability": {
                "status": stability_res.status if stability_res else "NOT AVAILABLE",
                "score_variance": stability_res.score_variance if stability_res else None,
                "max_delta": stability_res.max_delta if stability_res else None,
                "recommendation": stability_res.recommendation if stability_res else stability_explanation,
                "explanation": stability_explanation,
                "method": stability_res.method if stability_res else None,
                "thresholds": stability_res.thresholds if stability_res else None,
                "variants": [
                    {
                        "variant": v.variant_name,
                        "score": round(v.composite_score, 3),
                        "prediction": v.prediction,
                        "confidence": v.confidence,
                    }
                    for v in stability_res.variants
                ] if stability_res else [],
            },
            "evidence": {
                "media_type": "image",
                "face_detected": evidence.face_detected,
                "is_fallback_face": evidence.is_fallback_face,
                "bounding_box": evidence.primary_bbox,
                "key_findings": evidence.key_findings,
                "suspicious_frames": [],
                "timeline": [],
            },
            "summary_explanation": fusion_res.summary_explanation,
            "what_this_means": what_this_means,
            "processing_time_seconds": round(time.perf_counter() - started_at, 4),
            "explanation_method": "Grad-CAM for the fake-class logit",
            "technical_details": {
                "face_detector_used": face_meta.get("detector_used", "Central ROI Fallback" if primary_face.is_fallback else "OpenCV Haar"),
                "face_detection_confidence": primary_face.confidence,
                "face_bounding_box": list(primary_face.bbox),
                "face_alignment_status": face_meta.get("alignment_status", "Standard margin"),
                "face_detection_count": len(faces),
                "face_crop_dimensions": list(crop_to_analyze.shape),
                "model_input_dimensions": list(image_rgb.shape),
                "head_tilt_angle_deg": face_meta.get("tilt_angle", 0.0),
                "spatial_boundary_score": round(spatial_res.boundary_score, 4),
                "spatial_texture_score": round(spatial_res.texture_score, 4),
                "spatial_chroma_score": round(spatial_res.chroma_score, 4),
                "spatial_model_diagnostics": {
                    "raw_logits": spatial_res.raw_logits,
                    "raw_probability": spatial_res.raw_probability,
                    "temperature_scaled_probability": spatial_res.deep_score,
                    "temperature": self.spatial_detector.temperature,
                    "tensor_shape": list(spatial_res.tensor_shape) if spatial_res.tensor_shape else None,
                    "tensor_min": spatial_res.tensor_min,
                    "tensor_max": spatial_res.tensor_max,
                    "tensor_mean": spatial_res.tensor_mean,
                    "tensor_std": spatial_res.tensor_std,
                    "tensor_sha256": spatial_res.tensor_sha256,
                },
                "frequency_high_freq_ratio": freq_res.high_freq_ratio,
                "frequency_grid_score": round(freq_res.grid_artifact_score, 4),
                "frequency_slope": round(freq_res.spectral_slope, 4),
                "resolution_analyzed": f"{w}x{h}",
                "weights_used": {
                    "spatial": settings.IMAGE_SPATIAL_WEIGHT,
                    "frequency": settings.IMAGE_FREQUENCY_WEIGHT,
                },
                "decision_thresholds": {
                    "authentic": settings.IMAGE_AUTHENTIC_THRESHOLD,
                    "fake": settings.IMAGE_FAKE_THRESHOLD,
                },
            },
            # In-memory visualization assets (converted to base64 for API delivery)
            "vis_assets": {
                "boxed_image": boxed_image,
                "face_crop": crop_to_analyze,
                "heatmap_crop": heatmap_crop,
                "magnitude_spectrum": freq_res.magnitude_spectrum,
                "radial_profile": freq_res.radial_profile,
            },
        }
