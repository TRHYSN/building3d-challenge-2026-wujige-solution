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
from bwproject.wireframe_analysis import analyze_wireframes, write_analysis_reports


def parse_args() -> argparse.Namespace:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Analyze BuildingWorld wireframe quality and emit CSV summaries.")
    parser.add_argument("--wireframe-dir", required=True, help="Directory containing OBJ wireframes.")
    parser.add_argument("--output-dir", default=str(settings.reports_root / "dataset" / "wireframe_analysis"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = analyze_wireframes(Path(args.wireframe_dir).resolve())
    paths = write_analysis_reports(summary, Path(args.output_dir).resolve())
    print(
        json.dumps(
            {
                "total_files": summary.total_files,
                "valid_files": summary.valid_files,
                "invalid_files": summary.invalid_files,
                "reason_counts": summary.reason_counts,
                "reports": {name: str(path) for name, path in paths.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
