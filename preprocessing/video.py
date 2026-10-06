"""Video metadata extraction and smart frame decimation for DeepGuard AI."""

import os
from dataclasses import dataclass
from typing import Generator, List, Optional, Tuple
import cv2
import numpy as np

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_VIDEO_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB


@dataclass
class VideoMetadata:
    """Stores video stream metadata."""
    file_path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    file_size_mb: float
    codec: str


@dataclass
class SampledFrame:
    """Stores an extracted frame alongside its timestamp and index."""
    frame_index: int
    timestamp_sec: float
    image_rgb: np.ndarray


class VideoPreprocessor:
    """Extracts metadata and samples representative frames uniformly across video duration."""

    @staticmethod
    def validate_file(file_path: str) -> Tuple[bool, str]:
        """Validate video file existence, extension, and non-empty status."""
        if not os.path.exists(file_path):
            return False, f"File not found: {file_path}"

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            return False, f"Unsupported video extension '{ext}'. Allowed: {ALLOWED_VIDEO_EXTENSIONS}"

        size = os.path.getsize(file_path)
        if size == 0:
            return False, "Video file is empty (0 bytes)."
        if size > MAX_VIDEO_SIZE_BYTES:
            return False, f"Video exceeds maximum size of 500MB ({size / (1024*1024):.1f}MB)."

        return True, "Valid"

    @staticmethod
    def extract_metadata(file_path: str) -> VideoMetadata:
        """Inspect video stream and extract structural metadata."""
        valid, msg = VideoPreprocessor.validate_file(file_path)
        if not valid:
            raise ValueError(msg)

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise ValueError(f"OpenCV failed to open video file: {file_path}")

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0:
                fps = 30.0  # Safe default fallback

            duration = total_frames / fps if total_frames > 0 else 0.0
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)

            # Codec fourcc
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])

            return VideoMetadata(
                file_path=file_path,
                width=width,
                height=height,
                fps=round(fps, 2),
                total_frames=total_frames,
                duration_seconds=round(duration, 2),
                file_size_mb=round(file_size_mb, 2),
                codec=codec,
            )
        finally:
            cap.release()

    @staticmethod
    def sample_frames(
        file_path: str,
        target_fps: float = 3.0,
        max_frames: int = 40,
        min_frames: int = 8,
    ) -> List[SampledFrame]:
        """Sample representative frames at target_fps, capped between min_frames and max_frames.
        
        This prevents analyzing thousands of frames on long videos while guaranteeing uniform temporal coverage.
        """
        valid, msg = VideoPreprocessor.validate_file(file_path)
        if not valid:
            raise ValueError(msg)

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {file_path}")

        frames: List[SampledFrame] = []
        try:
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if video_fps <= 0:
                video_fps = 30.0

            if total_frames <= 0:
                # If frame count is unknown, read frame-by-frame
                idx = 0
                step = max(1, int(video_fps / target_fps))
                while len(frames) < max_frames:
                    ret, frame_bgr = cap.read()
                    if not ret:
                        break
                    if idx % step == 0:
                        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        frames.append(SampledFrame(frame_index=idx, timestamp_sec=round(idx / video_fps, 2), image_rgb=rgb))
                    idx += 1
                return frames

            # Calculate frame indices to sample uniformly
            desired_samples = int(total_frames / max(1.0, video_fps / target_fps))
            num_samples = max(min_frames, min(max_frames, desired_samples))
            num_samples = min(num_samples, total_frames)

            indices = np.linspace(0, total_frames - 1, num_samples, dtype=int)
            indices = np.unique(indices)

            for target_idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idx))
                ret, frame_bgr = cap.read()
                if ret and frame_bgr is not None:
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    timestamp = target_idx / video_fps
                    frames.append(
                        SampledFrame(
                            frame_index=int(target_idx),
                            timestamp_sec=round(timestamp, 2),
                            image_rgb=rgb,
                        )
                    )
        finally:
            cap.release()

        return frames

    @staticmethod
    def sample_temporal_bursts(
        file_path: str,
        num_bursts: int = 3,
        burst_len: int = 10,
    ) -> List[List[SampledFrame]]:
        """Sample consecutive bursts of adjacent frames at native video FPS.
        
        Evaluates true inter-frame physical motion without time-skip distortion across video cuts.
        """
        valid, msg = VideoPreprocessor.validate_file(file_path)
        if not valid:
            raise ValueError(msg)

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {file_path}")

        bursts: List[List[SampledFrame]] = []
        try:
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if video_fps <= 0:
                video_fps = 30.0

            if total_frames <= burst_len:
                # Video is short: sample all frames in a single burst
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                single_burst: List[SampledFrame] = []
                idx = 0
                while True:
                    ret, frame_bgr = cap.read()
                    if not ret:
                        break
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    single_burst.append(
                        SampledFrame(frame_index=idx, timestamp_sec=round(idx / video_fps, 2), image_rgb=rgb)
                    )
                    idx += 1
                if len(single_burst) >= 2:
                    bursts.append(single_burst)
                return bursts

            # Calculate burst starting points (e.g. 15%, 50%, 80% through video)
            start_ratios = [0.20, 0.50, 0.80] if num_bursts == 3 else np.linspace(0.15, 0.85, num_bursts)
            start_indices = [int(total_frames * r) for r in start_ratios]

            for s_idx in start_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
                b_frames: List[SampledFrame] = []
                for step in range(burst_len):
                    curr_idx = s_idx + step
                    if curr_idx >= total_frames:
                        break
                    ret, frame_bgr = cap.read()
                    if not ret or frame_bgr is None:
                        break
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    b_frames.append(
                        SampledFrame(
                            frame_index=curr_idx,
                            timestamp_sec=round(curr_idx / video_fps, 2),
                            image_rgb=rgb,
                        )
                    )
                if len(b_frames) >= 2:
                    bursts.append(b_frames)
        finally:
            cap.release()

        return bursts
