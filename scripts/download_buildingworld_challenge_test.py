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

from bwproject.buildingworld_challenge import DEFAULT_CHALLENGE_XYZ_URL, download_challenge_xyz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Download BuildingWorld challenge xyz.zip")
    parser.add_argument("--out", required=True)
    parser.add_argument("--url", default=DEFAULT_CHALLENGE_XYZ_URL)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = download_challenge_xyz(args.out, url=args.url, dry_run=args.dry_run)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
