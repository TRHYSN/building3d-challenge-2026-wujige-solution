#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.buildingworld_submission import create_submission_zip, read_id_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Export BuildingWorld mesh submission zip")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--required-list", default="")
    parser.add_argument("--layout", choices=["flat", "folder"], default="flat")
    parser.add_argument("--manifest", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    required_ids = read_id_file(args.required_list) if args.required_list else []
    manifest = create_submission_zip(args.pred_dir, args.out, required_ids=required_ids, layout=args.layout)
    manifest_path = args.manifest or f"{args.out}.manifest.json"
    write_json(manifest_path, manifest)
    print(f"Created {args.out} with {manifest['num_obj']} OBJ files; ok={manifest['ok']}")


if __name__ == "__main__":
    main()
