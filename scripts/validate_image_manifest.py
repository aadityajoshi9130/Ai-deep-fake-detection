
from pathlib import Path
from collections import defaultdict
import hashlib
import pandas as pd
from PIL import Image

ROOT = Path.cwd()
MANIFEST = ROOT / "data/splits/dataset_manifest.csv"

df = pd.read_csv(MANIFEST, dtype=str)

print("\n========== IMAGE DATASET VALIDATION ==========")

valid_images = 0
invalid_images = []
hash_map = defaultdict(list)

for _, row in df.iterrows():
    path = Path(row["filepath"])

    if not path.is_absolute():
        path = ROOT / path

    if not path.is_file():
        invalid_images.append((str(path), "Missing"))
        continue

    try:
        with Image.open(path) as img:
            img.verify()

        valid_images += 1

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_map[digest].append(str(path))

    except Exception as e:
        invalid_images.append((str(path), str(e)))

print("Total manifest records:", len(df))
print("Valid images:", valid_images)
print("Invalid/missing images:", len(invalid_images))

print("\nLABEL DISTRIBUTION")
print(df["label_name"].value_counts())

print("\nSPLIT DISTRIBUTION")
print(pd.crosstab(df["split"], df["label_name"]))

print("\nEXACT DUPLICATE IMAGES")
duplicates = [paths for paths in hash_map.values() if len(paths) > 1]
print("Duplicate groups:", len(duplicates))

for group in duplicates[:10]:
    print(group)

print("\nIDENTITY LEAKAGE CHECK")
identity_splits = defaultdict(set)

for _, row in df.iterrows():
    identity_splits[row["identity_id"]].add(row["split"])

leakage = {
    identity: sorted(splits)
    for identity, splits in identity_splits.items()
    if len(splits) > 1
}

print("Identities across multiple splits:", len(leakage))

for identity, splits in list(leakage.items())[:20]:
    print(identity, "->", splits)

print("\nCORRUPTED OR MISSING FILES")
for item in invalid_images[:20]:
    print(item)

print("\n========== VALIDATION COMPLETE ==========")
