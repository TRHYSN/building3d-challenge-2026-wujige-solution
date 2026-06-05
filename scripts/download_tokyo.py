#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.env import load_settings
from bwproject.hf_download import build_download_plan, snapshot_download_with_plan


def parse_args() -> argparse.Namespace:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Download BuildingWorld Tokyo subset from Hugging Face.")
    parser.add_argument("--repo-id", default="BuildingWorld/BuildingWorld")
    parser.add_argument("--city-name", default=settings.city_name)
    parser.add_argument("--target-dir", default=str(settings.external_root / settings.city_name))
    parser.add_argument("--allow-pattern", action="append", default=None, help="Can be repeated. Defaults to <city>/*.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = build_download_plan(
        repo_id=args.repo_id,
        local_dir=Path(args.target_dir),
        city_name=args.city_name,
        allow_patterns=args.allow_pattern,
        dry_run=args.dry_run,
    )
    print(plan.to_json())
    snapshot_download_with_plan(plan)


if __name__ == "__main__":
    main()
