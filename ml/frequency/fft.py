"""2D Fast Fourier Transform and Azimuthal Radial Integration for synthetic artifact detection."""

from typing import Tuple
import cv2
import numpy as np


class FFTAnalyzer:
    """Performs 2D FFT and spectral profile analysis on image patches/faces."""

    @staticmethod
    def compute_2d_fft(image_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute centered 2D Fast Fourier Transform and log magnitude spectrum.
        
        Args:
            image_gray: 2D uint8 or float grayscale image.
            
        Returns:
            fshift: Centered complex Fourier transform.
            magnitude_spectrum: Log-scaled magnitude spectrum in dB: 20 * log(1 + |F|).
        """
        if len(image_gray.shape) == 3:
            image_gray = cv2.cvtColor(image_gray, cv2.COLOR_RGB2GRAY)

        img_float = np.float32(image_gray)
        # Apply Hanning window to reduce spectral leakage at borders
        h, w = img_float.shape
        window_y = np.hanning(h)
        window_x = np.hanning(w)
        window_2d = np.outer(window_y, window_x)
        windowed = (img_float - np.mean(img_float)) * window_2d

        f = np.fft.fft2(windowed)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1.0)
        return fshift, magnitude_spectrum

    @staticmethod
    def azimuthal_average(magnitude_spectrum: np.ndarray) -> np.ndarray:
        """Compute the 1D radial average of the 2D power spectrum from center outward.
        
        Args:
            magnitude_spectrum: 2D centered magnitude spectrum.
            
        Returns:
            1D array of radially averaged energy values for each radius r.
        """
        h, w = magnitude_spectrum.shape
        cy, cx = h // 2, w // 2

        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)

        max_radius = min(cx, cy)
        # Sum of magnitude values per radius bin
        radial_sum = np.bincount(r.ravel(), weights=magnitude_spectrum.ravel())
        radial_count = np.bincount(r.ravel())

        # Avoid divide-by-zero
        radial_profile = radial_sum[:max_radius] / np.maximum(radial_count[:max_radius], 1)
        return radial_profile

    @classmethod
    def analyze_frequency_anomalies(cls, image_gray: np.ndarray) -> dict:
        """Analyze frequency spectrum for deepfake / GAN / diffusion anomalies:
        
        1. Radial power slope (deviations from natural 1/f^alpha curve).
        2. High-frequency abnormal residue / attenuation.
        3. Periodic synthetic grid spikes (transposed conv checkerboard artifacts).
        """
        fshift, mag = cls.compute_2d_fft(image_gray)
        radial_profile = cls.azimuthal_average(mag)

        # Normalize magnitude spectrum to 0-255 for visualization
        norm_mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        norm_mag_uint8 = np.uint8(norm_mag)

        if len(radial_profile) < 10:
            return {
                "anomaly_score": 0.20,
                "high_freq_ratio": 0.20,
                "grid_artifact_score": 0.10,
                "radial_profile": radial_profile.tolist(),
                "magnitude_spectrum_vis": norm_mag_uint8,
            }

        # Analyze low-freq vs high-freq energy distribution
        n_bins = len(radial_profile)
        low_band = radial_profile[1 : int(n_bins * 0.3)]
        mid_band = radial_profile[int(n_bins * 0.3) : int(n_bins * 0.7)]
        high_band = radial_profile[int(n_bins * 0.7) :]

        low_energy = np.mean(low_band) if len(low_band) > 0 else 1.0
        high_energy = np.mean(high_band) if len(high_band) > 0 else 0.1

        # In natural images, high_energy / low_energy is smooth and low.
        # Synthetics often have either abnormal high-frequency noise or unnatural over-smoothing.
        energy_ratio = float(high_energy / max(low_energy, 1e-4))

        # Check for periodic grid / checkerboard peaks in mid-to-high frequencies
        # (Standard deviation of radial second derivative indicates anomalous spectral peaks)
        if len(radial_profile) > 5:
            d2 = np.diff(radial_profile, n=2)
            grid_artifact_score = float(min(1.0, np.std(d2) * 1.5))
        else:
            grid_artifact_score = 0.1

        # Measure deviation from natural 1/f log-linear decay
        x_log = np.log(np.arange(1, len(radial_profile) + 1))
        y_log = np.log(np.maximum(radial_profile, 1e-4))
        # Fit linear regression y = a*x + b
        poly = np.polyfit(x_log, y_log, 1)
        slope = poly[0]
        # Natural photographic slope typically is around -1.2 to -1.8
        slope_deviation = abs(slope - (-1.5))
        slope_anomaly = min(1.0, slope_deviation / 1.5)

        # Composite frequency anomaly score (0.0 to 1.0)
        composite_score = (
            0.45 * slope_anomaly +
            0.35 * grid_artifact_score +
            0.20 * min(1.0, abs(energy_ratio - 0.25) * 3.0)
        )
        composite_score = float(np.clip(composite_score, 0.02, 0.98))

        return {
            "anomaly_score": composite_score,
            "high_freq_ratio": float(energy_ratio),
            "grid_artifact_score": float(grid_artifact_score),
            "spectral_slope": float(slope),
            "radial_profile": radial_profile.tolist(),
            "magnitude_spectrum_vis": norm_mag_uint8,
        }
