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

from bwproject.prediction_counts import analyze_prediction_counts, load_name_list, write_prediction_count_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare predicted OBJ vertex/edge counts against GT counts.")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--list-file", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = load_name_list(Path(args.list_file))
    summary = analyze_prediction_counts(Path(args.pred_dir), Path(args.gt_dir), names)
    paths = write_prediction_count_reports(summary, Path(args.output_dir))
    print(
        json.dumps(
            {
                "num_samples": summary.num_samples,
                "mean_pred_vertices": summary.mean_pred_vertices,
                "mean_pred_edges": summary.mean_pred_edges,
                "mean_gt_vertices": summary.mean_gt_vertices,
                "mean_gt_edges": summary.mean_gt_edges,
                "mean_vertex_ratio": summary.mean_vertex_ratio,
                "mean_edge_ratio": summary.mean_edge_ratio,
                "reports": {name: str(path) for name, path in paths.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
