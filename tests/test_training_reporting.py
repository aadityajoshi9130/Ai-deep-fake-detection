import json

import numpy as np
import pytest
import torch

from src.evaluation.calibration import TemperatureScaler
from training.reporting import save_training_artifacts
from training.train_backbone import _validation_thresholds, train_model


def test_training_report_writes_metrics_and_visual_artifacts(tmp_path):
    report_path = save_training_artifacts(
        output_dir=tmp_path,
        model_name="test-model",
        checkpoint_path=tmp_path / "best.pt",
        history=[
            {"epoch": 1, "train_loss": 0.8, "val_loss": 0.7, "val_auc": None},
            {"epoch": 2, "train_loss": 0.4, "val_loss": 0.5, "val_auc": 0.8},
        ],
        split_counts={"train": 10, "validation": 4, "test": 4},
        test_metrics={
            "accuracy": 0.75,
            "confusion_matrix": {"TN": 2, "FP": 0, "FN": 1, "TP": 1},
        },
        fusion_metrics={"accuracy": 0.5},
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["dataset_size"] == 18
    assert report["test_metrics"]["accuracy"] == 0.75
    assert report["fusion_metrics"]["accuracy"] == 0.5
    assert (tmp_path / "training_history.csv").is_file()
    assert (tmp_path / "training_loss.png").is_file()
    assert (tmp_path / "confusion_matrix.png").is_file()


def test_image_training_refuses_incomplete_splits_before_creating_run(tmp_path):
    output_dir = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="Demo image splits are incomplete"):
        train_model(epochs=1, split_dir=str(tmp_path), checkpoint_dir=str(output_dir))
    assert not output_dir.exists()


def test_validation_thresholds_keep_an_inconclusive_band_when_validation_separates_classes():
    calibration = _validation_thresholds(
        np.array([0, 0, 1, 1]),
        np.array([0.10, 0.20, 0.80, 0.90]),
    )

    assert calibration["real_threshold"] < calibration["fake_threshold"]
    assert calibration["inconclusive_reason"] is None


def test_validation_thresholds_abstain_when_class_score_ranges_overlap():
    calibration = _validation_thresholds(
        np.array([0, 0, 1, 1]),
        np.array([0.30, 0.70, 0.40, 0.60]),
    )

    assert calibration["real_threshold"] == 0.0
    assert calibration["fake_threshold"] == 1.0
    assert "overlap" in calibration["inconclusive_reason"]


def test_temperature_calibration_returns_the_positive_temperature_used_by_forward(monkeypatch):
    class NegativeTemperatureOptimizer:
        def __init__(self, parameters, **kwargs):
            self.parameter = next(iter(parameters))

        def step(self, closure):
            self.parameter.data.fill_(-1.0)

    monkeypatch.setattr("src.evaluation.calibration.optim.LBFGS", NegativeTemperatureOptimizer)
    temperature = TemperatureScaler().calibrate(
        torch.tensor([-1.0, 1.0]),
        torch.tensor([0.0, 1.0]),
    )

    assert temperature == 0.01
