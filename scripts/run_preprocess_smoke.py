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

from bwproject.env import load_settings
from bwproject.preprocess import PrepareOptions, prepare_dataset
from bwproject.wireframe_analysis import analyze_wireframes


def parse_args() -> argparse.Namespace:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Run a valid-only preprocess smoke test.")
    parser.add_argument("--xyz-dir", required=True)
    parser.add_argument("--wireframe-dir", required=True)
    parser.add_argument("--output-dir", default=str(settings.processed_root / f"{settings.city_name.lower()}_smoke"))
    parser.add_argument("--sample-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis = analyze_wireframes(Path(args.wireframe_dir).resolve())
    allowed_stems = set(analysis.usable_stems[: args.sample_size])
    summary = prepare_dataset(
        PrepareOptions(
            xyz_dir=Path(args.xyz_dir),
            wireframe_dir=Path(args.wireframe_dir),
            output_dir=Path(args.output_dir),
            shot=args.sample_size,
            seed=args.seed,
            image_size=args.image_size,
            force=args.force,
            allowed_stems=allowed_stems,
        )
    )
    print(
        json.dumps(
            {
                "usable_stems_considered": len(analysis.usable_stems),
                "sampled_stems": sorted(allowed_stems),
                "prepare_summary": summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
