"""End-to-end Image Analysis Service for DeepGuard AI."""

from typing import Any, Dict, Optional, Tuple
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
    ) -> Dict[str, Any]:
        """Execute complete image analysis pipeline."""
        # 1. Face detection
        faces = self.face_detector.detect_faces(image_rgb, max_faces=1)
        primary_face: FaceDetectionResult = faces[0]

        crop_to_analyze = primary_face.aligned_crop

        # 2. Spatial Analysis
        spatial_res: SpatialResult = self.spatial_detector.analyze_crop(crop_to_analyze)

        # 3. Frequency Analysis
        freq_res: FrequencyResult = self.frequency_detector.analyze_crop(crop_to_analyze)

        # 4. Feature Fusion
        fusion_res: FusionResult = self.fusion_engine.fuse(
            spatial_score=spatial_res.spatial_score,
            frequency_score=freq_res.frequency_score,
            temporal_score=None,
            is_video=False,
        )

        # 5. Visual Explainability (Heatmap and Bounding Box)
        # Create heatmap overlaid on aligned crop
        heatmap_crop = HeatmapGenerator.create_overlay(
            image_rgb=crop_to_analyze,
            activation_map=spatial_res.activation_map,
            alpha=0.45,
        )

        # Full image with bounding box
        boxed_image = HeatmapGenerator.draw_bounding_box(
            image_rgb=image_rgb,
            bbox=primary_face.bbox,
            label="Analyzed Face",
            score=primary_face.confidence,
        )

        # 6. Forensic Evidence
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

        # 7. Stability Analysis (Perturbation under resize and JPEG compression)
        def predict_variant(img: np.ndarray) -> Dict[str, float]:
            sub_faces = self.face_detector.detect_faces(img, max_faces=1)
            sub_crop = sub_faces[0].aligned_crop
            sub_s = self.spatial_detector.analyze_crop(sub_crop).spatial_score
            sub_f = self.frequency_detector.analyze_crop(sub_crop).frequency_score
            sub_fuse = self.fusion_engine.fuse(sub_s, sub_f, is_video=False)
            return {
                "composite_score": sub_fuse.composite_score,
                "prediction": sub_fuse.prediction,
                "confidence": sub_fuse.confidence,
            }

        stability_res: StabilityResult = StabilityService.evaluate_image_stability(
            image_rgb=image_rgb,
            predict_fn=predict_variant,
        )

        return {
            "job_id": job_id,
            "media_name": media_name,
            "media_type": "image",
            "prediction": fusion_res.prediction,
            "label": fusion_res.label,
            "confidence": fusion_res.confidence,
            "confidence_percentage": fusion_res.confidence_percentage,
            "analysis": {
                "spatial": fusion_res.spatial_score,
                "temporal": None,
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
                "media_type": "image",
                "face_detected": evidence.face_detected,
                "is_fallback_face": evidence.is_fallback_face,
                "bounding_box": evidence.primary_bbox,
                "key_findings": evidence.key_findings,
                "suspicious_frames": [],
                "timeline": [],
            },
            "summary_explanation": fusion_res.summary_explanation,
            # In-memory visualization assets (used directly by Streamlit UI)
            "vis_assets": {
                "boxed_image": boxed_image,
                "face_crop": crop_to_analyze,
                "heatmap_crop": heatmap_crop,
                "magnitude_spectrum": freq_res.magnitude_spectrum,
                "radial_profile": freq_res.radial_profile,
            },
        }
