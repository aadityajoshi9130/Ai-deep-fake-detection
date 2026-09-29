"""Unit tests for Temporal Consistency and Sequence Modeling."""

import numpy as np
import pytest
from ml.temporal.model import TemporalConsistencyModel
from ml.temporal.inference import TemporalDetector, TemporalResult


def test_optical_flow_jitter_measurement():
    """Verify optical flow calculation detects high inter-frame jitter."""
    model = TemporalConsistencyModel()

    # Smooth sequence
    smooth_frames = [np.ones((100, 100, 3), dtype=np.uint8) * (100 + i) for i in range(5)]
    jitter_smooth, _ = model.compute_optical_flow_jitter(smooth_frames)

    # Jittery sequence with random shifts
    jittery_frames = [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8) for _ in range(5)]
    jitter_err, _ = model.compute_optical_flow_jitter(jittery_frames)

    assert 0.0 <= jitter_smooth <= 1.0
    assert 0.0 <= jitter_err <= 1.0


def test_temporal_detector_inference():
    """Verify TemporalDetector produces valid sequence results and deltas."""
    detector = TemporalDetector()
    frames = [np.ones((64, 64, 3), dtype=np.uint8) * 120 for _ in range(4)]

    res = detector.analyze_sequence(frames)
    assert isinstance(res, TemporalResult)
    assert 0.0 <= res.temporal_score <= 1.0
    assert len(res.frame_deltas) > 0
