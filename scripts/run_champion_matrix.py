#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwformer_plus.experiments import build_training_invocations, write_training_shell_script


def parse_gpus(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a medium-length BWFormer++ champion experiment matrix runner.")
    parser.add_argument("--data-root", required=True, help="Directory containing height/ and raster6_rgb/ prepared datasets.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--gpus", default="4,5,6")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--script-out", required=True)
    parser.add_argument("--bwformer-root", default="")
    parser.add_argument("--torch-home", default="")
    parser.add_argument("--lr-drop", type=int, default=4)
    parser.add_argument("--no-freeze-backbone", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Enable AMP. Off by default because BWFormer MSDeformAttn may not support Half.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    invocations = build_training_invocations(
        project_root=ROOT,
        data_root=Path(args.data_root),
        output_root=Path(args.output_root),
        pretrained=Path(args.pretrained) if args.pretrained else None,
        gpus=parse_gpus(args.gpus),
        epochs=args.epochs,
        nproc_per_node=args.nproc_per_node,
        bwformer_root=Path(args.bwformer_root) if args.bwformer_root else None,
        torch_home=Path(args.torch_home) if args.torch_home else None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr_drop=args.lr_drop,
        freeze_backbone=not args.no_freeze_backbone,
        amp=args.amp,
    )
    script_out = Path(args.script_out)
    script_out.parent.mkdir(parents=True, exist_ok=True)
    write_training_shell_script(script_out, invocations)
    for invocation in invocations:
        print(f"{invocation.stage.name}: gpu={invocation.gpu} data={invocation.data_path} out={invocation.output_dir}")
    print(f"wrote {script_out}")


if __name__ == "__main__":
    main()
