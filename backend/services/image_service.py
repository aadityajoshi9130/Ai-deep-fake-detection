"""End-to-end Image Analysis Service for DeepGuard AI.
Coordinates face detection, visual check, image pattern check, evidence synthesis, and stability verification.
"""

from typing import Any, Callable, Dict, Optional, Tuple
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


class ImageAnalysisService:
    """Orchestrates end-to-end image deepfake detection, explainability, and stability testing."""

    def __init__(self):
        self.face_detector = FaceDetector(target_size=(224, 224))
        self.spatial_detector = SpatialDetector()
        self.frequency_detector = FrequencyDetector()
        self.fusion_engine = TriViewFusionEngine()

    def analyze_image(
        self,
        image_rgb: np.ndarray,
        job_id: str = "img_job",
        media_name: str = "image.jpg",
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Execute complete image analysis pipeline with real stage progress updates."""
        def update_progress(pct: int, msg: str):
            if progress_callback:
                progress_callback(pct, msg)

        # Stage 1: File Preparation & Dimensions
        update_progress(15, "Preparing file & standardizing image representation...")
        h, w = image_rgb.shape[:2]

        # Stage 2: Face Detection & Alignment
        update_progress(35, "Checking visual patterns: localizing face & alignment...")
        faces = self.face_detector.detect_faces(image_rgb, max_faces=1)
        primary_face: FaceDetectionResult = faces[0]
        crop_to_analyze = primary_face.aligned_crop

        # Stage 3: Visual Check (Spatial Boundary & Texture)
        update_progress(55, "Checking visual patterns: boundary seams & skin texture...")
        spatial_res: SpatialResult = self.spatial_detector.analyze_crop(crop_to_analyze)

        # Stage 4: Image Pattern Check (2D FFT Frequency Spectrum & Sensor Noise)
        update_progress(75, "Checking image patterns: 2D FFT spectral decay & sensor noise...")
        freq_res: FrequencyResult = self.frequency_detector.analyze_crop(crop_to_analyze, full_frame=image_rgb)

        # Stage 5: Evidence Fusion (Calibrated weights from Step 10 validation)
        update_progress(88, "Combining results from all checks...")
        composite_score = (
            settings.IMAGE_SPATIAL_WEIGHT * spatial_res.spatial_score +
            settings.IMAGE_FREQUENCY_WEIGHT * freq_res.frequency_score
        )
        composite_score = float(np.clip(composite_score, 0.01, 0.99))
        fusion_res: FusionResult = self.fusion_engine.fuse(
            spatial_score=spatial_res.spatial_score,
            frequency_score=freq_res.frequency_score,
            temporal_score=None,
            is_video=False,
        )

        # Visual Explainability (Heatmap and Bounding Box)
        heatmap_crop = HeatmapGenerator.create_overlay(
            image_rgb=crop_to_analyze,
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
            sub_crop = sub_faces[0].aligned_crop
            sub_s = self.spatial_detector.analyze_crop(sub_crop).spatial_score
            sub_f = self.frequency_detector.analyze_crop(sub_crop, full_frame=img).frequency_score
            sub_composite = settings.IMAGE_SPATIAL_WEIGHT * sub_s + settings.IMAGE_FREQUENCY_WEIGHT * sub_f
            sub_fuse = self.fusion_engine.fuse(sub_s, sub_f, is_video=False)
            return {
                "composite_score": round(sub_composite, 4),
                "prediction": sub_fuse.prediction,
                "confidence": sub_fuse.confidence,
            }

        stability_res: StabilityResult = StabilityService.evaluate_image_stability(
            image_rgb=image_rgb,
            predict_fn=predict_variant,
        )

        update_progress(100, "Analysis complete")

        # Map to 3 standard understandable states: LIKELY REAL, POSSIBLY FAKE, INCONCLUSIVE
        if composite_score <= settings.AUTHENTIC_THRESHOLD:
            user_verdict = "Likely Real"
            verdict_label = "real"
            confidence_val = round((1.0 - composite_score) * 100, 1)
            confidence_percentage = f"{confidence_val}%"
            confidence_status = "Calibrated probability (temperature-scaled on validation split)"
            what_this_means = (
                "DeepGuard AI checked visual facial features, boundary seams, and frequency patterns. "
                "The analysis found nominal visual cues and natural sensor noise consistent with an authentic photograph."
            )
        elif composite_score >= settings.FAKE_THRESHOLD:
            user_verdict = "Possibly Fake"
            verdict_label = "fake"
            confidence_val = round(composite_score * 100, 1)
            confidence_percentage = f"{confidence_val}%"
            confidence_status = "Calibrated probability (temperature-scaled on validation split)"
            what_this_means = (
                "DeepGuard AI detected elevated anomaly signals in facial boundary continuity, surface textures, "
                "or frequency spectrum characteristics consistent with AI synthesis or manipulation."
            )
        else:
            user_verdict = "Inconclusive"
            verdict_label = "inconclusive"
            confidence_val = None
            confidence_percentage = "Inconclusive"
            confidence_status = "Inconclusive (model score sits in uncertainty margin 0.38 - 0.62)"
            what_this_means = (
                "DeepGuard AI evaluated visual features and frequency patterns. "
                "The detection score sits within the uncertainty margin (0.38–0.62). "
                "There is not enough definitive evidence to make a reliable decision. Caution is advised."
            )

        # Plain language explanations
        visual_status = "Unusual patterns detected" if spatial_res.spatial_score > 0.45 else "Nominal visual patterns"
        pattern_status = "Unusual spectral patterns" if freq_res.frequency_score > 0.45 else "Standard frequency decay"

        if stability_res.status == "STABLE":
            stability_explanation = "The result stayed consistent after small modifications to the file (resizing, compression)."
        elif stability_res.status == "MODERATELY STABLE":
            stability_explanation = "The result showed minor variations under file changes, but remained generally consistent."
        else:
            stability_explanation = "The result changed noticeably after small file modifications; this result should be treated with more caution."

        face_meta = primary_face.metadata if hasattr(primary_face, "metadata") else {}

        return {
            "job_id": job_id,
            "media_name": media_name,
            "media_type": "image",
            "prediction": user_verdict,
            "label": verdict_label,
            "confidence": confidence_val,
            "confidence_percentage": confidence_percentage,
            "raw_score": round(composite_score, 4),
            "calibrated_confidence": confidence_val,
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
                "status": stability_res.status,
                "score_variance": stability_res.score_variance,
                "max_delta": stability_res.max_delta,
                "recommendation": stability_res.recommendation,
                "explanation": stability_explanation,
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
            "technical_details": {
                "face_detector_used": face_meta.get("detector_used", "Central ROI Fallback" if primary_face.is_fallback else "OpenCV Haar"),
                "face_alignment_status": face_meta.get("alignment_status", "Standard margin"),
                "head_tilt_angle_deg": face_meta.get("tilt_angle", 0.0),
                "spatial_boundary_score": round(spatial_res.boundary_score, 4),
                "spatial_texture_score": round(spatial_res.texture_score, 4),
                "frequency_grid_score": round(freq_res.grid_artifact_score, 4),
                "frequency_slope": round(freq_res.spectral_slope, 4),
                "resolution_analyzed": f"{w}x{h}",
                "weights_used": {
                    "spatial": settings.IMAGE_SPATIAL_WEIGHT,
                    "frequency": settings.IMAGE_FREQUENCY_WEIGHT,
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
