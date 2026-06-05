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

from bwproject.mesh_io import load_mesh_obj, save_mesh_obj  # noqa: E402
from bwproject.mesh_quality import mesh_quality_report, sanitize_mesh  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Sanitize BuildingWorld mesh OBJ faces")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--summary", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(pred_dir.glob("*.obj")):
        vertices, faces = load_mesh_obj(path)
        fixed_vertices, fixed_faces = sanitize_mesh(vertices, faces)
        out = out_dir / path.name
        save_mesh_obj(out, fixed_vertices, fixed_faces)
        report = mesh_quality_report(out)
        rows.append({"id": path.stem, "num_faces": len(faces), "num_fixed_faces": len(fixed_faces), "ok": bool(report["ok"])})
    summary = {
        "input_dir": str(pred_dir),
        "output_dir": str(out_dir),
        "num_inputs": len(rows),
        "num_ok": sum(1 for row in rows if row["ok"]),
        "num_failed": sum(1 for row in rows if not row["ok"]),
        "rows": rows,
    }
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["num_inputs", "num_ok", "num_failed"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
