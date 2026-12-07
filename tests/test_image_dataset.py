import cv2
import numpy as np
import pandas as pd
import torch

from src.training.dataset import DeepfakeDataset


def test_training_transform_runs_before_imagenet_normalization(tmp_path):
    image = np.full((224, 224, 3), 128, dtype=np.uint8)
    image_path = tmp_path / "sample.jpg"
    assert cv2.imwrite(str(image_path), image)

    dataset = DeepfakeDataset(
        pd.DataFrame([{"filepath": "sample.jpg", "label": "real"}]),
        image_dir=str(tmp_path),
        transform=lambda tensor: tensor + 0.1,
        is_training=True,
    )
    transformed = dataset[0]["image"]
    expected = ((128 / 255.0 + 0.1) - 0.485) / 0.229

    assert torch.isclose(transformed[0, 0, 0], torch.tensor(expected), atol=1e-5)
