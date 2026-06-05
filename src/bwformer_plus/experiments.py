from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Stage:
    name: str
    data_variant: str
    max_corner_num: int
    corner_to_edge_multiplier: int
    edge_pos_weight: float = 1.0
    edge_focal_gamma: float = 0.0


@dataclass(frozen=True)
class TrainingInvocation:
    stage: Stage
    gpu: int
    data_path: Path
    output_dir: Path
    command: str


DEFAULT_MEDIUM_STAGES = (
    Stage("B0_height_baseline", "height", max_corner_num=150, corner_to_edge_multiplier=3),
    Stage("B1_m0_recall", "height", max_corner_num=180, corner_to_edge_multiplier=4),
    Stage("B3_raster6_rgb", "raster6_rgb", max_corner_num=180, corner_to_edge_multiplier=4),
    Stage(
        "B4_raster6_edge_focal",
        "raster6_rgb",
        max_corner_num=220,
        corner_to_edge_multiplier=5,
        edge_pos_weight=4.0,
        edge_focal_gamma=2.0,
    ),
)


def _quote_args(parts: Iterable[str | Path | int | float]) -> str:
    return " ".join(shlex.quote(_stringify_arg(part)) for part in parts)


def _stringify_arg(part: str | Path | int | float) -> str:
    text = str(part)
    if isinstance(part, Path):
        text = text.replace("\\", "/")
        if len(text) >= 2 and text[1] == ":":
            text = text[2:]
    return text


def build_training_invocations(
    project_root: Path,
    data_root: Path,
    output_root: Path,
    pretrained: Path | None,
    gpus: list[int],
    epochs: int,
    nproc_per_node: int,
    stages: Iterable[Stage] = DEFAULT_MEDIUM_STAGES,
    bwformer_root: Path | None = None,
    torch_home: Path | None = None,
    batch_size: int = 4,
    lr: float = 5e-5,
    lr_drop: int = 4,
    save_every: int = 2,
    num_workers: int = 4,
    freeze_backbone: bool = True,
    amp: bool = False,
) -> list[TrainingInvocation]:
    if not gpus:
        raise ValueError("at least one GPU id is required")

    invocations: list[TrainingInvocation] = []
    for index, stage in enumerate(stages):
        gpu = gpus[index % len(gpus)]
        data_path = data_root / stage.data_variant
        output_dir = output_root / stage.name
        args: list[str | Path | int | float] = [
            "python",
            "scripts/run_finetune.py",
            "--data-path",
            data_path,
            "--output-dir",
            output_dir,
            "--log-dir",
            output_dir / "tensorboard",
            "--nproc-per-node",
            nproc_per_node,
            "--save-every",
            save_every,
        ]
        if pretrained is not None:
            args.extend(["--pretrained", pretrained])
        if bwformer_root is not None:
            args.extend(["--bwformer-root", bwformer_root])
        if torch_home is not None:
            args.extend(["--torch-home", torch_home])
        args.extend(
            [
                "--epochs",
                epochs,
                "--lr",
                lr,
                "--lr_drop",
                lr_drop,
                "--batch_size",
                batch_size,
                "--num_workers",
                num_workers,
                "--max_corner_num",
                stage.max_corner_num,
                "--corner_to_edge_multiplier",
                stage.corner_to_edge_multiplier,
                "--no-cudnn-benchmark",
                "--edge-pos-weight",
                stage.edge_pos_weight,
                "--edge-focal-gamma",
                stage.edge_focal_gamma,
            ]
        )
        if freeze_backbone:
            args.append("--freeze_backbone")
        if amp:
            args.append("--amp")
        command = f"CUDA_VISIBLE_DEVICES={gpu} " + _quote_args(args)
        invocations.append(
            TrainingInvocation(
                stage=stage,
                gpu=gpu,
                data_path=data_path,
                output_dir=output_dir,
                command=command,
            )
        )
    return invocations


def write_training_shell_script(path: Path, invocations: Iterable[TrainingInvocation]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
    ]
    for invocation in invocations:
        lines.extend(
            [
                f"echo '[{invocation.stage.name}] starting on GPU {invocation.gpu}'",
                f"mkdir -p {shlex.quote(str(invocation.output_dir))}",
                f"({invocation.command}) > {shlex.quote(str(invocation.output_dir / 'train.log'))} 2>&1 &",
                "",
            ]
        )
    lines.extend(["wait", "echo '[matrix] all training jobs finished'", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
