
from pathlib import Path
import pandas as pd

root = Path.cwd()
manifest_path = root / "data/splits/dataset_manifest.csv"

df = pd.read_csv(manifest_path, dtype=str)

print("\n========== MAIN MANIFEST ==========")
print("Total records:", len(df))
print("\nColumns:", list(df.columns))

# Label distribution
print("\nLABEL DISTRIBUTION")
print(df["label_name"].value_counts(dropna=False))

# Split distribution
print("\nSPLIT DISTRIBUTION")
print(df["split"].value_counts(dropna=False))

# Label and split combination
print("\nLABEL BY SPLIT")
print(pd.crosstab(df["split"], df["label_name"]))

# Verify file paths
def resolve_path(value):
    p = Path(value)
    return p if p.is_absolute() else root / p

paths = df["filepath"].dropna().apply(resolve_path)
exists = paths.apply(lambda p: p.is_file())

print("\nPATH VALIDATION")
print("Existing files:", exists.sum())
print("Missing files:", (~exists).sum())

print("\nEXISTING PATH EXAMPLES")
for p in paths[exists].head(10):
    print(p)

print("\nMISSING PATH EXAMPLES")
for p in paths[~exists].head(10):
    print(p)

# Show raw folder structure
print("\nRAW FOLDER STRUCTURE")

raw = root / "data/video/raw"

if raw.exists():
    for folder in raw.iterdir():
        if folder.is_dir():
            count = sum(1 for p in folder.rglob("*") if p.is_file())
            print(folder.name, ":", count, "files")
else:
    print("Raw folder not found.")

print("\n========== INSPECTION COMPLETE ==========")
