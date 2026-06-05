#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.preprocess import reproject_dataset_from_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build raster6_rgb BWFormer data from an existing processed dataset's meta files.")
    parser.add_argument("--source-processed", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = reproject_dataset_from_meta(
        source_processed=Path(args.source_processed),
        output_dir=Path(args.output_dir),
        raster_mode="raster6_rgb",
        image_size=args.image_size,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
