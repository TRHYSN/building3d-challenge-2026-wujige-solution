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

from bwproject.buildingworld_challenge import prepare_challenge_test_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Prepare BuildingWorld challenge test xyz for BWFormer inference")
    parser.add_argument("--pc-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_challenge_test_dataset(
        args.pc_root,
        args.out,
        image_size=args.image_size,
        limit=args.limit,
        force=args.force,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
