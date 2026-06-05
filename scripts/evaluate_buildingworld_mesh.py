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

from bwproject.buildingworld_mesh_eval import evaluate_mesh_directory, write_eval_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Evaluate BuildingWorld mesh predictions against a GT mesh directory")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--list-file", required=True)
    parser.add_argument("--out-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_mesh_directory(args.pred_dir, args.gt_dir, args.list_file)
    write_eval_json(args.out_json, report)
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
