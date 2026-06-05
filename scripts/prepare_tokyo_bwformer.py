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

from bwproject.preprocess import PrepareOptions, prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Tokyo BuildingWorld data for BWFormer.")
    parser.add_argument("--xyz-dir", required=True)
    parser.add_argument("--wireframe-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-list-in", default="")
    parser.add_argument("--test-list-in", default="")
    parser.add_argument("--shot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=3472 / 33324)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--save-jpg-quality", type=int, default=95)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allowed-stem-file", default="")
    parser.add_argument("--raster-mode", choices=["height", "raster6_rgb"], default="height")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    allowed_stems = None
    if args.allowed_stem_file:
        allowed_stems = {line.strip() for line in Path(args.allowed_stem_file).read_text(encoding="utf-8").splitlines() if line.strip()}

    summary = prepare_dataset(
        PrepareOptions(
            xyz_dir=Path(args.xyz_dir),
            wireframe_dir=Path(args.wireframe_dir),
            output_dir=Path(args.output_dir),
            train_list_in=Path(args.train_list_in) if args.train_list_in else None,
            test_list_in=Path(args.test_list_in) if args.test_list_in else None,
            shot=args.shot,
            seed=args.seed,
            test_ratio=args.test_ratio,
            image_size=args.image_size,
            save_jpg_quality=args.save_jpg_quality,
            force=args.force,
            allowed_stems=allowed_stems,
            raster_mode=args.raster_mode,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
