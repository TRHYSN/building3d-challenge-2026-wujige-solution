#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.training import run_training_wrapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BWFormer finetuning through the standardized wrapper.")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--log-dir", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument("--backbone-weight-policy", choices=["require-cache", "allow-download"], default="require-cache")
    parser.add_argument("--torch-home", default="")
    args, extra_args = parser.parse_known_args()
    args.extra_args = extra_args
    return args


def validate_paths(data_path: Path, pretrained: Path | None = None) -> None:
    if not data_path.exists():
        raise FileNotFoundError(f"data path not found: {data_path}")
    if pretrained and not pretrained.exists():
        raise FileNotFoundError(f"pretrained checkpoint not found: {pretrained}")


def main() -> None:
    args = parse_args()
    validate_paths(Path(args.data_path), Path(args.pretrained) if args.pretrained else None)
    script_args = [
        "--data_path",
        args.data_path,
        "--output_dir",
        args.output_dir,
        "--seed",
        str(args.seed),
        "--save_every",
        str(args.save_every),
        "--backbone_weight_policy",
        args.backbone_weight_policy,
    ]
    if args.pretrained:
        script_args.extend(["--pretrained", args.pretrained])
    if args.log_dir:
        script_args.extend(["--log_dir", args.log_dir])
    if args.torch_home:
        script_args.extend(["--torch_home", args.torch_home])
    script_args.extend(args.extra_args)
    exit_code = run_training_wrapper(
        ROOT / "scripts" / "train_single_gpu.py",
        script_args,
        cwd=ROOT,
        nproc_per_node=args.nproc_per_node,
        master_port=args.master_port,
    )
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
