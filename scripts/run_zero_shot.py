#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.inference import run_script


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zero-shot BWFormer inference through the standardized wrapper.")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--roof-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--infer-times", type=int, default=3)
    parser.add_argument("--corner-thresh", type=float, default=0.01)
    parser.add_argument("--edge-thresh", type=float, default=0.0)
    parser.add_argument("--pc-ext", default=".xyz")
    parser.add_argument("--max-failure-rate", type=float, default=0.0)
    parser.add_argument("--backbone-weight-policy", choices=["require-cache", "allow-download"], default="require-cache")
    parser.add_argument("--torch-home", default="")
    return parser.parse_args()


def validate_paths(checkpoint_path: Path, data_path: Path, roof_dir: Path) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint path not found: {checkpoint_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"data path not found: {data_path}")
    if not roof_dir.exists():
        raise FileNotFoundError(f"roof dir not found: {roof_dir}")


def main() -> None:
    args = parse_args()
    validate_paths(Path(args.checkpoint_path), Path(args.data_path), Path(args.roof_dir))
    script_args = [
        "--checkpoint_path",
        args.checkpoint_path,
        "--data_path",
        args.data_path,
        "--roof_dir",
        args.roof_dir,
        "--result_dir",
        args.result_dir,
        "--image_size",
        str(args.image_size),
        "--infer_times",
        str(args.infer_times),
        "--corner_thresh",
        str(args.corner_thresh),
        "--edge_thresh",
        str(args.edge_thresh),
        "--pc_ext",
        args.pc_ext,
        "--max_failure_rate",
        str(args.max_failure_rate),
        "--backbone_weight_policy",
        args.backbone_weight_policy,
    ]
    if args.torch_home:
        script_args.extend(["--torch_home", args.torch_home])
    exit_code = run_script(ROOT / "scripts" / "infer_tokyo.py", script_args, cwd=ROOT)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
