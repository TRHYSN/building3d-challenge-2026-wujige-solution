#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.buildingworld_mesh_eval import pointcloud_mesh_proxy, read_name_list  # noqa: E402
from bwproject.mesh_quality import mesh_quality_report  # noqa: E402
from bwproject.preprocess import load_point_cloud, scan_point_clouds  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Evaluate point-cloud-to-mesh proxy metrics")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--pc-root", required=True)
    parser.add_argument("--list-file", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--max-pc-points", type=int, default=2048)
    parser.add_argument("--max-surface-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _mean(rows: list[dict[str, object]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else float("nan")


def main() -> int:
    args = parse_args()
    pred_dir = Path(args.pred_dir)
    pc_index = scan_point_clouds(Path(args.pc_root))
    rows: list[dict[str, object]] = []
    missing_pred: list[str] = []
    missing_pc: list[str] = []
    for sample_id in read_name_list(args.list_file):
        sample_id = Path(sample_id).stem
        mesh_path = pred_dir / f"{sample_id}.obj"
        pc_path = pc_index.get(sample_id)
        if not mesh_path.exists():
            missing_pred.append(sample_id)
            continue
        if pc_path is None:
            missing_pc.append(sample_id)
            continue
        proxy = pointcloud_mesh_proxy(
            mesh_path,
            load_point_cloud(pc_path),
            max_pc_points=args.max_pc_points,
            max_surface_points=args.max_surface_points,
            seed=args.seed,
        )
        quality = mesh_quality_report(mesh_path)
        rows.append({"id": sample_id, **proxy, "quality_ok": bool(quality["ok"])})

    summary = {
        "num_samples": len(read_name_list(args.list_file)),
        "num_evaluated": len(rows),
        "missing_pred": missing_pred,
        "missing_pc": missing_pc,
        "metrics": {
            key: _mean(rows, key)
            for key in ["pc_to_mesh_mean", "pc_to_mesh_p95", "mesh_to_pc_mean", "mesh_to_pc_p95", "proxy_chamfer"]
        },
        "num_quality_failed": sum(1 for row in rows if not row["quality_ok"]),
        "worst_proxy_chamfer": sorted(rows, key=lambda row: float(row["proxy_chamfer"]), reverse=True)[:25],
        "rows": rows,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["num_samples", "num_evaluated", "metrics", "num_quality_failed"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
