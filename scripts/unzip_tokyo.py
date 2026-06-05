#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.env import load_settings


def parse_args() -> argparse.Namespace:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Extract downloaded zip files into the external data directory.")
    parser.add_argument("--source-dir", default=str(settings.external_root / settings.city_name))
    parser.add_argument("--target-dir", default=str(settings.external_root / settings.city_name))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir).resolve()
    target_dir = Path(args.target_dir).resolve()
    archives = sorted(source_dir.rglob("*.zip"))
    summary = {"source_dir": str(source_dir), "target_dir": str(target_dir), "archives": [str(path) for path in archives], "dry_run": args.dry_run}
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        with zipfile.ZipFile(archive, "r") as handle:
            handle.extractall(target_dir / archive.stem)


if __name__ == "__main__":
    main()
