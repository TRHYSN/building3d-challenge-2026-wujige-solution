#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.env import load_settings


def parse_args() -> argparse.Namespace:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Count dataset files by extension.")
    parser.add_argument("--data-dir", default=str(settings.external_root / settings.city_name))
    parser.add_argument("--out-json", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    counts = Counter(path.suffix.lower() or "<no_ext>" for path in data_dir.rglob("*") if path.is_file())
    payload = {
        "data_dir": str(data_dir),
        "total_files": sum(counts.values()),
        "counts_by_extension": dict(sorted(counts.items())),
    }
    print(json.dumps(payload, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
