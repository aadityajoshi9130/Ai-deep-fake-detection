
import torch
from src.inference.video_detector import VideoDetector

torch.set_num_threads(2)

video_path = r"data\video\raw\fake\gemini.mp4"

print("Loading DeepGuard AI...")
detector = VideoDetector(
    checkpoint_path="models/video/best_model.pt",
    device="cpu"
)

print("Analyzing video locally...")

result = detector.analyze_video(video_path)

print("\n========== DEEPGUARD AI RESULT ==========")
for key, value in result.items():
    if key != "segments":
        print(f"{key}: {value}")

print("\nFrame analysis:")
for segment in result["segments"]:
    print(segment)

print("\n========== ANALYSIS COMPLETE ==========")
