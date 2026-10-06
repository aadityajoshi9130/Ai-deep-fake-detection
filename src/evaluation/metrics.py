"""Evaluation Metrics Engine for DeepGuard AI."""

from typing import Any, Dict, List, Optional
import numpy as np
from .calibration import ExpectedCalibrationError


class ForensicMetrics:
    """Calculates comprehensive deepfake evaluation metrics without fabrication."""

    @staticmethod
    def calculate_metrics(
        y_true: np.ndarray,
        y_pred_prob: np.ndarray,
        threshold: float = 0.50,
    ) -> Dict[str, Any]:
        """Compute complete forensic evaluation metrics.
        
        Args:
            y_true: Binary ground truth labels (0 = Authentic, 1 = Non-Authentic).
            y_pred_prob: Predicted continuous probabilities (0.0 to 1.0).
            threshold: Decision boundary threshold.
            
        Returns:
            Dictionary with all computed scientific metrics.
        """
        y_true = np.asarray(y_true, dtype=np.int32).ravel()
        y_pred_prob = np.asarray(y_pred_prob, dtype=np.float64).ravel()

        if len(y_true) == 0:
            return {
                "accuracy": "NOT AVAILABLE — REQUIRES LABELED TEST DATA",
                "balanced_accuracy": "NOT AVAILABLE",
                "precision": "NOT AVAILABLE",
                "recall": "NOT AVAILABLE",
                "f1": "NOT AVAILABLE",
                "fpr": "NOT AVAILABLE",
                "fnr": "NOT AVAILABLE",
                "ece": "NOT AVAILABLE",
            }

        y_pred = (y_pred_prob >= threshold).astype(np.int32)

        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))

        acc = (tp + tn) / max(len(y_true), 1)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        balanced_acc = (recall + specificity) / 2.0
        f1 = (2 * precision * recall) / max(precision + recall, 1e-6)

        fpr = fp / max(fp + tn, 1)  # False Positive Rate (Real flagged as Fake)
        fnr = fn / max(fn + tp, 1)  # False Negative Rate (Fake missed as Real)

        # Exact ROC-AUC calculation via Mann-Whitney U rank statistic
        roc_auc = None
        if len(np.unique(y_true)) > 1:
            try:
                n_pos = int(np.sum(y_true == 1))
                n_neg = int(np.sum(y_true == 0))
                if n_pos > 0 and n_neg > 0:
                    ranks = np.argsort(np.argsort(y_pred_prob)) + 1
                    u_stat = np.sum(ranks[y_true == 1]) - (n_pos * (n_pos + 1)) / 2.0
                    roc_auc = float(u_stat / (n_pos * n_neg))
            except Exception:
                roc_auc = None

        ece_stats = ExpectedCalibrationError.compute_ece(y_pred_prob, y_true)

        return {
            "total_samples": len(y_true),
            "threshold_used": round(threshold, 4),
            "accuracy": round(float(acc), 4),
            "balanced_accuracy": round(float(balanced_acc), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "specificity": round(float(specificity), 4),
            "f1": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else "N/A",
            "false_positive_rate": round(float(fpr), 4),
            "false_negative_rate": round(float(fnr), 4),
            "expected_calibration_error": ece_stats["ece"],
            "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        }
