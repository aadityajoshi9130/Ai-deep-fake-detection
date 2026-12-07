"""Forensic Probability Calibration and Expected Calibration Error (ECE) Evaluation."""

from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ExpectedCalibrationError:
    """Computes Expected Calibration Error (ECE) and reliability diagram statistics."""

    @staticmethod
    def compute_ece(
        probs: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """Compute ECE and bin statistics.
        
        Args:
            probs: Predicted probabilities (0.0 to 1.0) of being class 1.
            labels: Ground truth binary labels (0 or 1).
            n_bins: Number of confidence bins (default 10).
            
        Returns:
            Dictionary with ece, mce, bin_accuracies, bin_confidences, and bin_counts.
        """
        probs = np.asarray(probs, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)

        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        mce = 0.0

        bin_accs: List[float] = []
        bin_confs: List[float] = []
        bin_counts: List[int] = []

        total_samples = len(probs)
        if total_samples == 0:
            return {"ece": 0.0, "mce": 0.0, "bin_accuracies": [], "bin_confidences": [], "bin_counts": []}

        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = (probs >= bin_lower) & (probs < bin_upper) if i < n_bins - 1 else (probs >= bin_lower) & (probs <= bin_upper)
            bin_count = int(np.sum(in_bin))
            bin_counts.append(bin_count)

            if bin_count > 0:
                bin_acc = float(np.mean(labels[in_bin]))
                bin_conf = float(np.mean(probs[in_bin]))
                abs_diff = abs(bin_acc - bin_conf)

                bin_accs.append(round(bin_acc, 4))
                bin_confs.append(round(bin_conf, 4))

                ece += (bin_count / total_samples) * abs_diff
                mce = max(mce, abs_diff)
            else:
                bin_accs.append(0.0)
                bin_confs.append(round((bin_lower + bin_upper) / 2.0, 4))

        return {
            "ece": round(float(ece), 4),
            "mce": round(float(mce), 4),
            "bin_accuracies": bin_accs,
            "bin_confidences": bin_confs,
            "bin_counts": bin_counts,
        }


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling on validation set to calibrate logits."""

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by temperature."""
        temperature = self.temperature.clamp(min=0.01)
        return logits / temperature

    def calibrate(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 50) -> float:
        """Tune temperature on validation split to minimize Negative Log Likelihood.
        
        Args:
            val_logits: Tensor of raw model logits.
            val_labels: Tensor of binary targets.
            max_iter: L-BFGS optimizer iterations.
            
        Returns:
            Optimal temperature scalar.
        """
        bce_criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iter)

        def eval_step():
            optimizer.zero_grad()
            scaled_logits = self.forward(val_logits)
            loss = bce_criterion(scaled_logits.view(-1), val_labels.view(-1))
            loss.backward()
            return loss

        optimizer.step(eval_step)
        opt_temp = float(self.temperature.item())
        if not np.isfinite(opt_temp):
            raise ValueError("Temperature calibration produced a non-finite value")
        opt_temp = max(0.01, opt_temp)
        return round(opt_temp, 4)
