"""Acquire an authorized, provenance-preserving DeepGuard demo dataset."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_downloader import acquire_demo_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="Verified source manifest CSV")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "demo")
    parser.add_argument("--samples-per-class", type=int, default=20)
    args = parser.parse_args()

    report = acquire_demo_dataset(
        catalog_path=args.catalog,
        output_root=args.output,
        samples_per_class=args.samples_per_class,
        progress_callback=lambda pct, message: print(f"[{pct:3d}%] {message}"),
    )
    print(json.dumps(report.__dict__, indent=2))
    return 0 if report.complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
