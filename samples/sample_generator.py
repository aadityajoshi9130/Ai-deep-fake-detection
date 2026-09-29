"""Generates authentic and synthetic test media fixtures for demonstrations and testing."""

import os
import cv2
import numpy as np

SAMPLES_DIR = os.path.dirname(__file__)
os.makedirs(SAMPLES_DIR, exist_ok=True)


def generate_sample_authentic_image() -> str:
    """Generate a high-quality authentic portrait fixture with natural skin texture and continuous gradients."""
    file_path = os.path.join(SAMPLES_DIR, "sample_authentic.jpg")
    if os.path.exists(file_path):
        return file_path

    w, h = 512, 512
    # Base photographic background with subtle gradient
    y, x = np.mgrid[0:h, 0:w]
    bg = 40 + 30 * np.sin(x / 150.0) + 20 * np.cos(y / 150.0)
    img = np.dstack([bg, bg * 0.95, bg * 1.1])

    # Head oval
    cv2.ellipse(img, (256, 250), (140, 180), 0, 0, 360, (190, 150, 130), -1)
    # Eyes
    cv2.circle(img, (205, 220), 16, (240, 240, 240), -1)
    cv2.circle(img, (307, 220), 16, (240, 240, 240), -1)
    cv2.circle(img, (205, 220), 8, (60, 45, 30), -1)
    cv2.circle(img, (307, 220), 8, (60, 45, 30), -1)
    # Nose
    cv2.line(img, (256, 225), (256, 275), (150, 110, 95), 4)
    # Mouth
    cv2.ellipse(img, (256, 330), (45, 18), 0, 0, 180, (170, 75, 75), -1)

    # Add natural photographic micro-texture and fine film grain
    grain = np.random.normal(0, 3.5, (h, w, 3))
    img = np.clip(img + grain, 0, 255).astype(np.uint8)

    # Soft subtle blur for natural camera optics
    img = cv2.GaussianBlur(img, (3, 3), 0.6)

    cv2.imwrite(file_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return file_path


def generate_sample_synthetic_image() -> str:
    """Generate a synthetic manipulated portrait with boundary seam artifacts, plastic over-smoothing, and periodic grid noise."""
    file_path = os.path.join(SAMPLES_DIR, "sample_synthetic.jpg")
    if os.path.exists(file_path):
        return file_path

    w, h = 512, 512
    # Base background
    img = np.ones((h, w, 3), dtype=np.float32) * 50.0

    # Face background
    cv2.ellipse(img, (256, 250), (140, 180), 0, 0, 360, (200, 160, 140), -1)

    # Deepfake artifact 1: Plastic over-smoothed skin mask inside face
    inner_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(inner_mask, (256, 250), (110, 140), 0, 0, 360, 255, -1)
    img[inner_mask > 0] = (220, 175, 155)  # Perfectly uniform plastic skin

    # Eyes & Mouth (slightly misaligned)
    cv2.circle(img, (205, 220), 16, (250, 250, 250), -1)
    cv2.circle(img, (307, 218), 16, (250, 250, 250), -1)
    cv2.circle(img, (205, 220), 8, (20, 20, 20), -1)
    cv2.circle(img, (307, 218), 8, (20, 20, 20), -1)
    cv2.line(img, (256, 225), (256, 275), (140, 90, 80), 4)
    cv2.ellipse(img, (256, 335), (48, 16), 0, 0, 180, (180, 50, 50), -1)

    # Deepfake artifact 2: Sharp blending boundary seam around face swap contour
    seam_contour = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(seam_contour, (256, 250), (120, 155), 0, 0, 360, 255, 3)
    img[seam_contour > 0] = (120, 80, 70)  # Dark discoloration seam

    # Deepfake artifact 3: GAN/diffusion checkerboard periodic frequency artifact
    y, x = np.mgrid[0:h, 0:w]
    checkerboard = 12.0 * np.sin(x * np.pi / 4.0) * np.sin(y * np.pi / 4.0)
    img = np.clip(img + checkerboard[..., None], 0, 255).astype(np.uint8)

    cv2.imwrite(file_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return file_path


def generate_sample_video() -> str:
    """Generate a sample video test fixture exhibiting intermittent inter-frame motion jitter and artifacts."""
    file_path = os.path.join(SAMPLES_DIR, "sample_video.mp4")
    if os.path.exists(file_path):
        return file_path

    w, h = 320, 320
    fps = 15
    duration_sec = 2
    total_frames = fps * duration_sec

    # OpenCV VideoWriter with mp4v
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(file_path, fourcc, fps, (w, h))

    try:
        for i in range(total_frames):
            frame = np.ones((h, w, 3), dtype=np.uint8) * 45

            # Subtle head movement
            offset_x = int(12 * np.sin(i * 0.4))
            offset_y = int(6 * np.cos(i * 0.3))

            # Introduce intentional jitter / deepfake flicker on frames 14 to 18
            is_suspicious_frame = 14 <= i <= 18
            if is_suspicious_frame:
                offset_x += int(np.random.choice([-15, 15]))
                color_face = (180, 130, 120)  # Color flicker
            else:
                color_face = (205, 160, 140)

            cx = 160 + offset_x
            cy = 150 + offset_y

            cv2.ellipse(frame, (cx, cy), (80, 110), 0, 0, 360, color_face, -1)
            cv2.circle(frame, (cx - 30, cy - 20), 10, (245, 245, 245), -1)
            cv2.circle(frame, (cx + 30, cy - 20), 10, (245, 245, 245), -1)
            cv2.circle(frame, (cx - 30, cy - 20), 5, (30, 30, 30), -1)
            cv2.circle(frame, (cx + 30, cy - 20), 5, (30, 30, 30), -1)
            cv2.ellipse(frame, (cx, cy + 45), (25, 10), 0, 0, 180, (160, 60, 60), -1)

            if is_suspicious_frame:
                # Add synthetic noise artifact to suspicious frames
                noise = np.random.randint(0, 30, (h, w, 3), dtype=np.uint8)
                frame = cv2.add(frame, noise)

            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        out.release()

    return file_path


if __name__ == "__main__":
    p_auth = generate_sample_authentic_image()
    p_syn = generate_sample_synthetic_image()
    p_vid = generate_sample_video()
    print(f"Generated samples: {p_auth}, {p_syn}, {p_vid}")
