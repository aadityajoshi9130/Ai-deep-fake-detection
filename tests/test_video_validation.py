"""Unit tests for dataset validation and leakage detection."""

import os
import tempfile
import cv2
import numpy as np
import pandas as pd
import pytest

from scripts.validate_video_dataset import (
    compute_file_hash,
    inspect_video_stream,
    validate_splits_and_leakage,
    validate_dataset,
)


def create_dummy_mp4(filepath: str, frames: int = 10, fps: int = 24, size: tuple = (128, 128)):
    """Create a minimal real decodable MP4 file for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(filepath, fourcc, fps, size)
    for i in range(frames):
        img = np.full((size[1], size[0], 3), (i * 20) % 255, dtype=np.uint8)
        out.write(img)
    out.release()


def test_inspect_video_stream():
    temp_dir = tempfile.mkdtemp()
    vid_path = os.path.join(temp_dir, "test.mp4")
    create_dummy_mp4(vid_path, frames=24, fps=24, size=(128, 128))

    info = inspect_video_stream(vid_path)
    assert info["valid"] is True
    assert info["width"] == 128
    assert info["height"] == 128
    assert info["frame_count"] == 24
    assert info["fps"] == 24.0
    assert abs(info["duration"] - 1.0) < 0.1


def test_leakage_detection_path_and_identity():
    temp_dir = tempfile.mkdtemp()
    splits_dir = os.path.join(temp_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)

    # Train split has id1 and id2
    train_df = pd.DataFrame([
        {"video_path": "data/v1.mp4", "label": 0, "identity_id": "id1"},
        {"video_path": "data/v2.mp4", "label": 1, "identity_id": "id2"},
    ])
    train_df.to_csv(os.path.join(splits_dir, "train.csv"), index=False)

    # Val split has leak of id1 (Identity Leakage!)
    val_df = pd.DataFrame([
        {"video_path": "data/v3.mp4", "label": 0, "identity_id": "id1"},
    ])
    val_df.to_csv(os.path.join(splits_dir, "val.csv"), index=False)

    test_df = pd.DataFrame([
        {"video_path": "data/v4.mp4", "label": 1, "identity_id": "id3"},
    ])
    test_df.to_csv(os.path.join(splits_dir, "test.csv"), index=False)

    leak_free, issues, stats = validate_splits_and_leakage(splits_dir)
    assert leak_free is False
    assert any("IDENTITY LEAKAGE" in issue for issue in issues)


def test_empty_dataset_readiness():
    temp_dir = tempfile.mkdtemp()
    real_dir = os.path.join(temp_dir, "real")
    fake_dir = os.path.join(temp_dir, "fake")
    splits_dir = os.path.join(temp_dir, "splits")
    rep_path = os.path.join(temp_dir, "report.md")

    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)
    os.makedirs(splits_dir, exist_ok=True)

    res = validate_dataset(real_dir=real_dir, fake_dir=fake_dir, splits_dir=splits_dir, report_output=rep_path)
    assert res["status"] == "TRAINING NOT READY"
    assert res["total_videos"] == 0
    assert os.path.exists(rep_path)
