"""Tests for 2D FFT, Azimuthal Radial Integration, and Decibel Scaling."""

import numpy as np
import pytest
from ml.frequency.fft import FFTAnalyzer


def test_fft_computation_and_base10_decibels():
    """Verify 2D FFT returns correct shape and decibel scaling is non-negative and finite."""
    img = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
    fshift, mag_db = FFTAnalyzer.compute_2d_fft(img)

    assert fshift.shape == (128, 128)
    assert mag_db.shape == (128, 128)
    assert np.all(mag_db >= 0.0)
    assert np.all(np.isfinite(mag_db))


def test_azimuthal_average_decay():
    """Verify radial profile computes continuous 1D power profile from center."""
    size = 100
    y, x = np.ogrid[:size, :size]
    # Smooth radial decay simulation
    cy, cx = size // 2, size // 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    synthetic_mag = np.maximum(100.0 - r, 0.0)

    profile = FFTAnalyzer.azimuthal_average(synthetic_mag)
    assert len(profile) == size // 2
    assert profile[0] > profile[-1]  # Monotonic decay from center outwards


def test_peak_prominence_detection():
    """Verify periodic synthetic grid produces elevated peak prominence over smooth pattern."""
    size = 256
    y, x = np.mgrid[0:size, 0:size]
    # Smooth image
    smooth = (np.sin(x / 30.0) * 50 + 128).astype(np.uint8)
    res_smooth = FFTAnalyzer.analyze_frequency_anomalies(smooth)

    # Checkerboard image with high-frequency periodic lattice
    checker = ((np.sin(x * np.pi / 4.0) * np.sin(y * np.pi / 4.0)) * 60 + 128).astype(np.uint8)
    res_checker = FFTAnalyzer.analyze_frequency_anomalies(checker)

    assert res_checker["grid_artifact_score"] >= res_smooth["grid_artifact_score"]
    assert "anomaly_score" in res_checker
    assert "magnitude_spectrum_vis" in res_checker
