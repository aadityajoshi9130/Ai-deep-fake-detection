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
        h, w = img_float.shape[:2]
        window_y = np.hanning(h)
        window_x = np.hanning(w)
        window_2d = np.outer(window_y, window_x)
        windowed = (img_float - np.mean(img_float)) * window_2d

        f = np.fft.fft2(windowed)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log10(np.abs(fshift) + 1.0)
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
                "anomaly_score": 0.15,
                "high_freq_ratio": 0.15,
                "grid_artifact_score": 0.10,
                "spectral_slope": -1.55,
                "radial_profile": radial_profile.tolist(),
                "magnitude_spectrum_vis": norm_mag_uint8,
            }

        n_bins = len(radial_profile)
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        r_2d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        # 1. 2D Periodic Peak Prominence (Checkerboard / GAN Grid Detector)
        # Transposed convolutions and GAN lattices produce isolated periodic spikes in 2D spectrum
        dilated = cv2.dilate(mag, np.ones((5, 5), dtype=np.uint8))
        local_peaks = (mag == dilated) & (mag > 30.0)
        local_peaks[r_2d < 25] = False

        blurred_mag = cv2.GaussianBlur(mag, (15, 15), 3.0)
        prominence = mag - blurred_mag
        peak_proms = prominence[local_peaks]
        top_prom = float(np.mean(np.sort(peak_proms)[-5:])) if len(peak_proms) >= 5 else 0.0

        if top_prom <= 14.0:
            grid_artifact_score = float(0.08 + 0.12 * (max(0.0, top_prom - 8.0) / 6.0))
        else:
            grid_artifact_score = float(np.clip(0.20 + (top_prom - 14.0) / 12.0 * 0.75, 0.20, 0.95))

        # 2. Linear Spectral Decay Slope (1/f natural photographic law)
        linear_mag = np.abs(fshift)
        radial_linear = cls.azimuthal_average(linear_mag)

        fit_start = max(2, int(n_bins * 0.05))
        fit_end = int(n_bins * 0.80)
        if fit_end > fit_start + 3:
            r_fit = np.arange(fit_start, fit_end)
            lin_fit = np.maximum(radial_linear[fit_start:fit_end], 1e-4)
            poly = np.polyfit(np.log10(r_fit), np.log10(lin_fit), 1)
            slope = float(poly[0])

            # Natural photographic decay slope typically falls in [-2.2, -1.1]
            if -2.2 <= slope <= -1.1:
                slope_anomaly = float(0.10 + 0.12 * (abs(slope - (-1.55)) / 0.65))
            elif slope > -1.1:
                slope_anomaly = float(np.clip(0.22 + (slope - (-1.1)) * 0.70, 0.22, 0.95))
            else:
                slope_anomaly = float(np.clip(0.22 + ((-2.2) - slope) * 0.60, 0.22, 0.95))
        else:
            slope = -1.55
            slope_anomaly = 0.15

        # 3. High to low energy ratio
        low_e = np.mean(radial_linear[1 : max(2, int(n_bins * 0.25))])
        high_e = np.mean(radial_linear[int(n_bins * 0.75) :])
        linear_ratio = float(high_e / max(low_e, 1e-6))
        ratio_anomaly = float(np.clip(linear_ratio * 40.0, 0.05, 0.95))

        # 4. High-frequency sensor noise non-Gaussianity (Kurtosis anomaly)
        # Natural sensor shot noise follows Gaussian distribution (kurtosis around 3 to 150 across natural scenes).
        # Generative diffusion models exhibit extreme heavy-tailed kurtosis (>300) due to localized over-smoothing mixed with sharp boundary tokens.
        uint8_gray = np.uint8(np.clip(image_gray if len(image_gray.shape) == 2 else cv2.cvtColor(image_gray, cv2.COLOR_RGB2GRAY), 0, 255))
        blurred = cv2.medianBlur(uint8_gray, 3).astype(np.float32)
        noise_res = uint8_gray.astype(np.float32) - blurred
        n_std = float(np.std(noise_res))
        if n_std > 1e-4:
            kurt = float(np.mean(((noise_res - np.mean(noise_res)) / n_std) ** 4))
            if kurt > 350.0:
                noise_anomaly = float(np.clip(0.35 + (kurt - 350.0) / 600.0 * 0.55, 0.35, 0.92))
            elif kurt < 4.0:
                noise_anomaly = 0.65  # Completely flat cartoon/unnatural
            else:
                noise_anomaly = float(np.clip(0.08 + (kurt / 350.0) * 0.20, 0.08, 0.28))
        else:
            noise_anomaly = 0.70

        # Composite calibrated frequency anomaly score (0.0 to 1.0)
        composite_score = (
            0.35 * grid_artifact_score +
            0.25 * slope_anomaly +
            0.15 * ratio_anomaly +
            0.25 * noise_anomaly
        )
        composite_score = float(np.clip(composite_score, 0.05, 0.95))

        return {
            "anomaly_score": round(composite_score, 4),
            "high_freq_ratio": round(linear_ratio, 5),
            "grid_artifact_score": round(grid_artifact_score, 4),
            "spectral_slope": round(slope, 3),
            "noise_kurtosis_anomaly": round(noise_anomaly, 4),
            "radial_profile": radial_profile.tolist(),
            "magnitude_spectrum_vis": norm_mag_uint8,
        }
