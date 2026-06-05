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

from bwproject.buildingworld_submission import read_id_file
from bwproject.pointcloud_mesh import write_pointcloud_fallback_mesh
from bwproject.preprocess import load_point_cloud, scan_point_clouds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Create fallback BuildingWorld mesh OBJ files from point clouds")
    parser.add_argument("--pc-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ids", default="")
    parser.add_argument("--summary", default="")
    parser.add_argument("--strategy", choices=["convex_hull", "tin", "concave_tin"], default="convex_hull")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pc_root = Path(args.pc_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    point_clouds = scan_point_clouds(pc_root)
    ids = read_id_file(args.ids) if args.ids else sorted(point_clouds)

    rows = []
    for sample_id in ids:
        path = point_clouds.get(sample_id)
        if path is None:
            rows.append({"id": sample_id, "error": "missing point cloud"})
            continue
        try:
            row = write_pointcloud_fallback_mesh(load_point_cloud(path), out_dir / f"{sample_id}.obj", strategy=args.strategy)
            row.update({"id": sample_id, "source": str(path)})
            rows.append(row)
        except Exception as exc:
            rows.append({"id": sample_id, "source": str(path), "error": str(exc)})

    summary = {
        "pc_root": str(pc_root),
        "output_dir": str(out_dir),
        "strategy": args.strategy,
        "num_inputs": len(ids),
        "num_ok": sum(1 for row in rows if "error" not in row),
        "num_failed": sum(1 for row in rows if "error" in row),
        "rows": rows,
    }
    summary_path = Path(args.summary) if args.summary else out_dir / "fallback_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ["num_inputs", "num_ok", "num_failed"]}, indent=2))


if __name__ == "__main__":
    main()
