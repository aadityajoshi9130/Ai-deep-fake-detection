"""Unit tests for 2D FFT Frequency Analysis Stream."""

import numpy as np
import pytest
from ml.frequency.fft import FFTAnalyzer
from ml.frequency.inference import FrequencyDetector, FrequencyResult


def test_fft_2d_computation():
    """Verify 2D FFT and magnitude spectrum output dimensions and value ranges."""
    gray = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
    fshift, mag = FFTAnalyzer.compute_2d_fft(gray)

    assert fshift.shape == (128, 128)
    assert mag.shape == (128, 128)
    assert np.all(mag >= 0)


def test_azimuthal_average():
    """Verify radial profile extraction produces valid 1D power curve."""
    mag = np.ones((100, 100), dtype=np.float32) * 10.0
    profile = FFTAnalyzer.azimuthal_average(mag)

    assert len(profile) == 50
    assert np.allclose(profile, 10.0)


def test_frequency_detector_synthetic_vs_natural():
    """Verify detector produces higher anomaly score on synthetic periodic pattern."""
    detector = FrequencyDetector()

    # Natural smooth gradient
    y, x = np.mgrid[0:128, 0:128]
    natural = (np.sin(x / 30.0) * 50 + 128).astype(np.uint8)
    natural_rgb = np.dstack([natural, natural, natural])
    res_nat = detector.analyze_crop(natural_rgb)

    # Synthetic checkerboard pattern (high frequency grid)
    synth = ((np.sin(x * np.pi / 4.0) * np.sin(y * np.pi / 4.0)) * 100 + 128).astype(np.uint8)
    synth_rgb = np.dstack([synth, synth, synth])
    res_syn = detector.analyze_crop(synth_rgb)

    assert isinstance(res_nat, FrequencyResult)
    assert isinstance(res_syn, FrequencyResult)
    assert res_syn.grid_artifact_score >= res_nat.grid_artifact_score
