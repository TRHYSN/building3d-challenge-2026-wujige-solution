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

from bwproject.buildingworld_mesh import convert_wireframe_file
from bwproject.preprocess import load_point_cloud, scan_point_clouds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Convert BWFormer wireframe OBJ predictions to BuildingWorld mesh OBJ files")
    parser.add_argument("--wireframe-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pc-root", default="")
    parser.add_argument("--add-bottom", choices=["auto", "yes", "no", "true", "false", "1", "0"], default="auto")
    parser.add_argument("--ground-mode", choices=["pc_p02", "pred_p02", "pred_min", "min"], default="pc_p02")
    parser.add_argument("--summary", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wireframe_dir = Path(args.wireframe_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    point_clouds = scan_point_clouds(Path(args.pc_root)) if args.pc_root else {}
    rows = []
    for path in sorted(wireframe_dir.rglob("*.obj")):
        target = out_dir / path.name
        pc_path = point_clouds.get(path.stem)
        point_cloud = load_point_cloud(pc_path) if pc_path is not None else None
        try:
            rows.append(
                convert_wireframe_file(
                    path,
                    target,
                    add_bottom=args.add_bottom,
                    point_cloud=point_cloud,
                    ground_mode=args.ground_mode,
                )
            )
        except Exception as exc:
            rows.append({"input": str(path), "output": str(target), "error": str(exc)})
    summary = {
        "wireframe_dir": str(wireframe_dir),
        "output_dir": str(out_dir),
        "num_inputs": len(rows),
        "num_ok": sum(1 for row in rows if "error" not in row),
        "num_failed": sum(1 for row in rows if "error" in row),
        "rows": rows,
    }
    summary_path = Path(args.summary) if args.summary else out_dir / "mesh_convert_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["num_inputs", "num_ok", "num_failed"]}, indent=2))


if __name__ == "__main__":
    main()
