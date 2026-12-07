"""Unit and integration tests for video deepfake detection model and training pipeline."""

import os
import shutil
import tempfile
import pandas as pd
import pytest
import torch

from src.models.video_detector import VideoDeepfakeDetector, TemporalAttention
from src.data.video_dataset import VideoSequenceDataset
from scripts.prepare_video_splits import prepare_video_splits
from training.train_video_model import run_training


def test_video_detector_architecture_and_output_shapes():
    """Verify that VideoDeepfakeDetector processes [B, T, C, H, W] tensors and yields valid outputs."""
    model = VideoDeepfakeDetector(pretrained_backbone_path=None, feature_dim=64, hidden_dim=32)
    model.eval()

    batch_size = 2
    seq_len = 6
    x = torch.randn(batch_size, seq_len, 3, 224, 224)

    with torch.no_grad():
        logits, probs, attn_weights = model(x)

    assert logits.shape == (batch_size, 1)
    assert probs.shape == (batch_size, 1)
    assert attn_weights.shape == (batch_size, seq_len)
    assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
    # Attention weights must sum to 1.0 along sequence dimension
    assert torch.allclose(attn_weights.sum(dim=-1), torch.ones(batch_size), atol=1e-5)


def test_temporal_attention_mechanism():
    """Verify TemporalAttention computes valid weights across sequence frames."""
    attn = TemporalAttention(feature_dim=64)
    x = torch.randn(3, 10, 64)
    pooled, weights = attn(x)

    assert pooled.shape == (3, 64)
    assert weights.shape == (3, 10)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_video_dataset_fails_on_missing_media_instead_of_using_black_frames(tmp_path):
    split = tmp_path / "train.csv"
    pd.DataFrame([{"video_path": str(tmp_path / "missing.mp4"), "label": "real"}]).to_csv(
        split, index=False
    )
    dataset = VideoSequenceDataset(str(split), sequence_length=3)
    with pytest.raises(FileNotFoundError, match="missing"):
        dataset[0]


def test_video_training_refuses_incomplete_splits_before_creating_run(tmp_path):
    output_dir = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="Demo video splits are incomplete"):
        run_training(split_dir=str(tmp_path), output_dir=str(output_dir))
    assert not output_dir.exists()


def test_prepare_video_splits_identity_grouping_and_exclusion():
    """Verify that video splitter prevents identity leakage and excludes user test videos."""
    temp_dir = tempfile.mkdtemp()
    try:
        real_dir = os.path.join(temp_dir, "real")
        fake_dir = os.path.join(temp_dir, "fake")
        splits_dir = os.path.join(temp_dir, "splits")
        os.makedirs(real_dir, exist_ok=True)
        os.makedirs(fake_dir, exist_ok=True)

        # Create dummy video files
        open(os.path.join(real_dir, "id1_video1.mp4"), "w").close()
        open(os.path.join(real_dir, "id1_video2.mp4"), "w").close()
        open(os.path.join(real_dir, "id2_video1.mp4"), "w").close()
        # Excluded video
        open(os.path.join(real_dir, "WhatsApp Video 2026-10-03 at 3.17.57 PM.mp4"), "w").close()

        open(os.path.join(fake_dir, "id3_fake1.mp4"), "w").close()
        open(os.path.join(fake_dir, "id4_fake1.mp4"), "w").close()

        summary = prepare_video_splits(
            real_dir=real_dir,
            fake_dir=fake_dir,
            output_dir=splits_dir,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            seed=42,
        )

        assert summary["total_videos"] == 5  # 6 total - 1 excluded WhatsApp video = 5
        train_df = pd.read_csv(os.path.join(splits_dir, "train.csv"))
        val_df = pd.read_csv(os.path.join(splits_dir, "val.csv"))
        test_df = pd.read_csv(os.path.join(splits_dir, "test.csv"))

        # Verify no WhatsApp test video in any split
        for df in [train_df, val_df, test_df]:
            if not df.empty:
                for p in df["video_path"]:
                    assert "WhatsApp Video 2026-10-03 at 3.17.57 PM" not in p

        # Verify id1 is never split across train and test (leakage check)
        train_ids = set(train_df["identity_id"]) if not train_df.empty else set()
        test_ids = set(test_df["identity_id"]) if not test_df.empty else set()
        assert train_ids.isdisjoint(test_ids)

    finally:
        shutil.rmtree(temp_dir)
