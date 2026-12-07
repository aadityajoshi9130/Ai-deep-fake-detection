
from pathlib import Path
import pandas as pd

root = Path("data")

print("\n========== DATASET DIAGNOSTIC ==========")

# Find video files throughout the data directory
extensions = {".mp4", ".avi", ".mov", ".mkv"}

videos = [
    p for p in root.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

print("\nVIDEO FILES")
print("Total videos found:", len(videos))

for video in videos[:20]:
    print(video)

# Find existing manifests
print("\nMANIFEST FILES")

manifests = list(root.rglob("dataset_manifest.csv"))

if not manifests:
    print("No dataset_manifest.csv found.")
else:
    for manifest in manifests:
        print("\nManifest:", manifest)

        df = pd.read_csv(manifest, dtype=str)
        print("Records:", len(df))
        print("Columns:", list(df.columns))

        if "video_path" in df.columns:
            existing = sum(
                Path(p).is_file()
                for p in df["video_path"].dropna()
            )
            print("Existing paths:", existing)
            print("Missing paths:", len(df) - existing)

# Folder summary
print("\nFOLDER SUMMARY")

for folder in ["raw", "processed", "splits", "video", "external"]:
    path = root / folder
    if path.exists():
        count = sum(1 for p in path.rglob("*") if p.is_file())
        print(f"{folder}: {count} files")

print("\n========== CHECK COMPLETE ==========")
