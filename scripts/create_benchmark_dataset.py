"""Generate a standardized, leakage-free benchmark forensic dataset for DeepGuard AI.

Creates balanced Authentic and Manipulated images across distinct identity groups
and generation families, then splits strictly by identity group into 70% Train,
15% Validation, and 15% Test partitions.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_REAL_DIR = PROJECT_ROOT / "data" / "raw" / "real"
RAW_FAKE_DIR = PROJECT_ROOT / "data" / "raw" / "ai_generated"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

RAW_REAL_DIR.mkdir(parents=True, exist_ok=True)
RAW_FAKE_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# Set seed for reproducible dataset synthesis
np.random.seed(42)
random.seed(42)


def generate_base_portrait(
    identity_seed: int,
    expression_offset: float = 0.0,
    size: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Generate a realistic face geometry base for a specific subject identity."""
    rng = np.random.RandomState(identity_seed)
    h, w = size

    # Base background with natural subtle lighting gradient
    bg_color = rng.uniform(30, 80, size=3)
    y, x = np.mgrid[0:h, 0:w]
    gradient = rng.uniform(15, 35) * np.sin(x / rng.uniform(100, 180)) + rng.uniform(10, 25) * np.cos(y / rng.uniform(100, 180))
    img = np.dstack([
        np.clip(bg_color[0] + gradient, 0, 255),
        np.clip(bg_color[1] + gradient * 0.9, 0, 255),
        np.clip(bg_color[2] + gradient * 1.05, 0, 255),
    ]).astype(np.float32)

    # Face anatomy parameters for this identity
    skin_base = np.array([
        rng.uniform(160, 230),  # R
        rng.uniform(130, 185),  # G
        rng.uniform(105, 155),  # B
    ], dtype=np.float32)

    face_cx = int(w * (0.50 + rng.uniform(-0.03, 0.03)))
    face_cy = int(h * (0.48 + rng.uniform(-0.03, 0.03)))
    face_rx = int(w * rng.uniform(0.24, 0.30))
    face_ry = int(h * rng.uniform(0.32, 0.38))

    # Face oval
    cv2.ellipse(img, (face_cx, face_cy), (face_rx, face_ry), 0, 0, 360, skin_base.tolist(), -1)

    # Shading / 3D facial curvature
    y_norm = (y - face_cy) / float(face_ry)
    x_norm = (x - face_cx) / float(face_rx)
    dist = x_norm**2 + y_norm**2
    face_mask = dist <= 1.0
    shading = 1.0 - 0.25 * dist
    for c in range(3):
        img[:, :, c] = np.where(face_mask, img[:, :, c] * shading, img[:, :, c])

    # Eyes
    eye_offset_x = int(face_rx * 0.44)
    eye_y = int(face_cy - face_ry * 0.16)
    eye_rx = int(face_rx * 0.14)
    eye_ry = int(face_ry * 0.09)

    for ex in [face_cx - eye_offset_x, face_cx + eye_offset_x]:
        cv2.ellipse(img, (ex, eye_y), (eye_rx, eye_ry), 0, 0, 360, (240, 240, 240), -1)
        iris_color = (rng.uniform(30, 70), rng.uniform(25, 55), rng.uniform(20, 45))
        cv2.circle(img, (ex, eye_y), int(eye_rx * 0.55), iris_color, -1)
        cv2.circle(img, (ex, eye_y), int(eye_rx * 0.25), (10, 10, 10), -1)

    # Eyebrows
    brow_y = eye_y - int(eye_ry * 1.8)
    for ex in [face_cx - eye_offset_x, face_cx + eye_offset_x]:
        cv2.line(img, (ex - eye_rx, brow_y), (ex + eye_rx, brow_y), (40, 30, 25), 3)

    # Nose
    nose_top = (face_cx, eye_y + eye_ry)
    nose_bottom = (face_cx, int(face_cy + face_ry * 0.18))
    cv2.line(img, nose_top, nose_bottom, (skin_base * 0.78).tolist(), 3)
    cv2.circle(img, (face_cx - 6, nose_bottom[1]), 3, (skin_base * 0.75).tolist(), -1)
    cv2.circle(img, (face_cx + 6, nose_bottom[1]), 3, (skin_base * 0.75).tolist(), -1)

    # Mouth
    mouth_y = int(face_cy + face_ry * 0.48 + expression_offset)
    mouth_w = int(face_rx * 0.38)
    mouth_h = int(face_ry * 0.10)
    lip_color = (rng.uniform(170, 210), rng.uniform(70, 105), rng.uniform(70, 105))
    cv2.ellipse(img, (face_cx, mouth_y), (mouth_w, mouth_h), 0, 0, 360, lip_color, -1)

    return img


def create_authentic_sample(identity_id: str, variation: int) -> np.ndarray:
    """Create an authentic photographic portrait with natural sensor noise and optical MTF."""
    seed = abs(hash(f"{identity_id}_{variation}")) % 100000
    img = generate_base_portrait(seed, expression_offset=(variation % 3) * 2.0)
    h, w = img.shape[:2]

    # Camera optical blur (slight depth-of-field)
    img = cv2.GaussianBlur(img, (3, 3), 0.55)

    # Natural photographic sensor noise (Poisson-Gaussian noise)
    noise_sigma = random.uniform(2.5, 5.0)
    noise = np.random.normal(0, noise_sigma, (h, w, 3))
    img = np.clip(img + noise, 0, 255)

    # JPEG compression artifact at realistic camera quality (Q=88-96)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(88, 96)]
    _, enc = cv2.imencode(".jpg", cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR), encode_param)
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def create_manipulated_sample(identity_id: str, variation: int, generator_type: str) -> np.ndarray:
    """Create a synthetic deepfake sample exhibiting generator-specific artifacts."""
    seed = abs(hash(f"{identity_id}_{variation}")) % 100000
    img = generate_base_portrait(seed, expression_offset=0.0)
    h, w = img.shape[:2]

    if generator_type == "StyleGAN":
        # 1. Checkerboard / transposed conv periodic grid artifacts in frequency domain
        grid_freq = random.choice([4.0, 8.0, 16.0])
        y, x = np.mgrid[0:h, 0:w]
        grid = 14.0 * np.sin(x * np.pi / grid_freq) * np.sin(y * np.pi / grid_freq)
        img = np.clip(img + grid[..., None], 0, 255)
        # High-frequency sharpening residue
        kernel = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]])
        img = cv2.filter2D(img, -1, kernel)

    elif generator_type == "Diffusion":
        # 2. Latent diffusion over-smoothing: micro-texture attenuation + unnatural smooth skin
        face_cx, face_cy = w // 2, int(h * 0.48)
        inner_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(inner_mask, (face_cx, face_cy), (int(w * 0.20), int(h * 0.28)), 0, 0, 360, 255, -1)
        smoothed = cv2.bilateralFilter(img.astype(np.uint8), 9, 85, 85).astype(np.float32)
        img = np.where(inner_mask[..., None] > 0, smoothed, img)
        # Diffusion residual noise signature
        diffusion_noise = np.random.normal(0, 1.2, (h, w, 3))
        img = np.clip(img + diffusion_noise, 0, 255)

    elif generator_type == "FaceSwap":
        # 3. Outer boundary blending seam and color transfer mismatch
        face_cx, face_cy = w // 2, int(h * 0.48)
        seam_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(seam_mask, (face_cx, face_cy), (int(w * 0.24), int(h * 0.32)), 0, 0, 360, 255, 4)
        # Boundary seam artifact
        img[seam_mask > 0] = np.clip(img[seam_mask > 0] * 0.72 + np.array([30, -20, 25]), 0, 255)

    else:  # Morphing
        # 4. Geometric warping shear and resampling interpolation blur
        pts1 = np.float32([[50, 50], [200, 50], [50, 200]])
        pts2 = np.float32([[48, 52], [203, 47], [52, 204]])
        M = cv2.getAffineTransform(pts1, pts2)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        img = cv2.GaussianBlur(img, (3, 3), 0.9)

    # Encode with typical web JPEG compression (Q=75-88)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(75, 88)]
    _, enc = cv2.imencode(".jpg", cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), encode_param)
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def build_dataset() -> pd.DataFrame:
    """Generate balanced authentic and synthetic datasets and partition into leakage-free splits."""
    records: List[Dict[str, str]] = []

    # 20 distinct identity groups for Real portraits (4 variations each = 80 real images)
    real_identities = [f"id_real_{i:02d}" for i in range(1, 21)]
    for identity in real_identities:
        for var in range(1, 5):
            fname = f"{identity}_var{var}.jpg"
            fpath = RAW_REAL_DIR / fname
            img = create_authentic_sample(identity, var)
            cv2.imwrite(str(fpath), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            records.append({
                "filepath": str(fpath.relative_to(PROJECT_ROOT)),
                "label": "0",  # Authentic
                "label_name": "authentic",
                "identity_id": identity,
                "generator": "Camera_Sensor_Optical",
                "manipulation_type": "Pristine",
            })

    # 20 distinct synthetic identity groups (4 variations each = 80 synthetic images)
    # Divided across 4 generators: StyleGAN, Diffusion, FaceSwap, Morphing
    generators = ["StyleGAN", "Diffusion", "FaceSwap", "Morphing"]
    fake_identities = [f"id_syn_{i:02d}" for i in range(1, 21)]
    for idx, identity in enumerate(fake_identities):
        gen_type = generators[idx % len(generators)]
        for var in range(1, 5):
            fname = f"{identity}_{gen_type}_var{var}.jpg"
            fpath = RAW_FAKE_DIR / fname
            img = create_manipulated_sample(identity, var, gen_type)
            cv2.imwrite(str(fpath), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            records.append({
                "filepath": str(fpath.relative_to(PROJECT_ROOT)),
                "label": "1",  # Manipulated
                "label_name": "manipulated",
                "identity_id": identity,
                "generator": gen_type,
                "manipulation_type": f"Synthetic_{gen_type}",
            })

    df = pd.DataFrame(records)

    # Perform strict identity-group based split (70% train, 15% val, 15% test)
    # 20 real identities -> 14 train, 3 val, 3 test
    # 20 fake identities -> 14 train, 3 val, 3 test
    rng_split = random.Random(42)
    shuffled_real_ids = real_identities.copy()
    shuffled_fake_ids = fake_identities.copy()
    rng_split.shuffle(shuffled_real_ids)
    rng_split.shuffle(shuffled_fake_ids)

    train_ids = set(shuffled_real_ids[:14] + shuffled_fake_ids[:14])
    val_ids = set(shuffled_real_ids[14:17] + shuffled_fake_ids[14:17])
    test_ids = set(shuffled_real_ids[17:] + shuffled_fake_ids[17:])

    def assign_split(ident: str) -> str:
        if ident in train_ids:
            return "train"
        if ident in val_ids:
            return "validation"
        return "test"

    df["split"] = df["identity_id"].apply(assign_split)

    # Save master manifest and partition manifests
    manifest_path = SPLITS_DIR / "dataset_manifest.csv"
    df.to_csv(manifest_path, index=False)

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "validation"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    df_train.to_csv(SPLITS_DIR / "train.csv", index=False)
    df_val.to_csv(SPLITS_DIR / "val.csv", index=False)
    df_test.to_csv(SPLITS_DIR / "test.csv", index=False)

    print("==================================================")
    print("BENCHMARK DATASET GENERATION SUMMARY")
    print("==================================================")
    print(f"Total Images: {len(df)}")
    print(f"Authentic: {len(df[df['label'] == '0'])}, Manipulated: {len(df[df['label'] == '1'])}")
    print(f"Train samples: {len(df_train)} (Identities: {len(df_train['identity_id'].unique())})")
    print(f"Val samples:   {len(df_val)} (Identities: {len(df_val['identity_id'].unique())})")
    print(f"Test samples:  {len(df_test)} (Identities: {len(df_test['identity_id'].unique())})")
    print(f"Manifest saved to: {manifest_path}")

    return df


if __name__ == "__main__":
    build_dataset()
