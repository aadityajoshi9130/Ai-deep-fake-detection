"""Stability Verification and Perturbation Robustness Engine for DeepGuard AI."""

import json
import os
from typing import Any, Callable, Dict, List, Optional
import cv2
import numpy as np


class StabilityVerificationEngine:
    """Evaluates prediction sensitivity and category consistency across controlled image perturbations."""

    @staticmethod
    def generate_controlled_variants(image_rgb: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate the standardized 5 perturbation variants:
        1. Original
        2. Resize (0.6x downscale)
        3. Downscale / Upscale (0.5x bicubic decimation then restored)
        4. JPEG Compression (Q=50)
        5. Mild Blur (Gaussian 5x5)
        """
        h, w = image_rgb.shape[:2]
        variants: Dict[str, np.ndarray] = {"original": image_rgb.copy()}

        # 2. Resize (0.6x downscale)
        new_w, new_h = max(32, int(w * 0.6)), max(32, int(h * 0.6))
        variants["resize_0.6x"] = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 3. Downscale / Upscale (0.5x downscale and restored to original resolution)
        half_w, half_h = max(32, int(w * 0.5)), max(32, int(h * 0.5))
        downscaled = cv2.resize(image_rgb, (half_w, half_h), interpolation=cv2.INTER_AREA)
        variants["downscale_upscale"] = cv2.resize(downscaled, (w, h), interpolation=cv2.INTER_CUBIC)

        # 4. JPEG Compression (Q=50)
        img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        _, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        variants["jpeg_q50"] = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

        # 5. Mild Blur (Gaussian 5x5)
        variants["mild_blur"] = cv2.GaussianBlur(image_rgb, (5, 5), 1.0)

        return variants

    @classmethod
    def evaluate_stability(
        cls,
        image_rgb: np.ndarray,
        predict_fn: Callable[[np.ndarray], Dict[str, Any]],
        output_report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run perturbation test and generate standardized stability analysis report.
        
        Args:
            image_rgb: Original RGB image.
            predict_fn: Inference function returning dict with keys:
                        {"final_score", "prediction", "spatial_score", "frequency_score"}.
            output_report_path: Optional path to save stability_report.json.
            
        Returns:
            Dictionary payload matching stability_report.json schema.
        """
        variants = cls.generate_controlled_variants(image_rgb)
        base_pred = predict_fn(variants["original"])
        base_score = float(base_pred.get("final_score", 0.5))
        base_category = str(base_pred.get("prediction", "INCONCLUSIVE"))

        variant_reports: List[Dict[str, Any]] = []
        all_scores: List[float] = [base_score]
        any_category_changed = False

        for name, img in variants.items():
            if name == "original":
                res = base_pred
            else:
                res = predict_fn(img)

            score = float(res.get("final_score", 0.5))
            pred = str(res.get("prediction", "INCONCLUSIVE"))
            all_scores.append(score)

            delta = abs(score - base_score)
            changed = pred != base_category
            if changed:
                any_category_changed = True

            variant_reports.append({
                "transformation": name,
                "score": round(score, 4),
                "prediction": pred,
                "score_delta": round(delta, 4),
                "category_changed": changed,
                "spatial_score": round(float(res.get("spatial_score", 0.0)), 4),
                "frequency_score": round(float(res.get("frequency_score", 0.0)), 4),
            })

        max_delta = float(np.max(all_scores) - np.min(all_scores))
        score_variance = float(np.var(all_scores))

        # Classification Resilience Verdict
        if any_category_changed or max_delta >= 0.22:
            status = "UNSTABLE"
            recommendation = (
                "Prediction changed significantly after transformation (compression / resizing). "
                "Forensic cues are sensitive to encoding artifacts. Manual review strongly recommended."
            )
        elif max_delta >= 0.12:
            status = "MODERATELY_STABLE"
            recommendation = (
                "Minor score fluctuations detected across transformations, but overall category remains consistent."
            )
        else:
            status = "STABLE"
            recommendation = (
                "High perturbation resilience: Predictions remain virtually identical across transformations."
            )

        report = {
            "status": status,
            "max_delta": round(max_delta, 4),
            "score_variance": round(score_variance, 6),
            "baseline_score": round(base_score, 4),
            "baseline_category": base_category,
            "category_flipped": any_category_changed,
            "recommendation": recommendation,
            "disclaimer": (
                "Prototype stability evaluation. Thresholds (0.12 / 0.22) are engineering defaults, "
                "not scientifically validated limits."
            ),
            "variants": variant_reports,
        }

        if output_report_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_report_path)), exist_ok=True)
            with open(output_report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)

        return report
