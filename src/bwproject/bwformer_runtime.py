from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch


BACKBONE_WEIGHT_POLICIES = ("require-cache", "allow-download")


@dataclass(frozen=True)
class DistributedContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def get_distributed_context(env: Mapping[str, str] | None = None) -> DistributedContext:
    source = os.environ if env is None else env
    return DistributedContext(
        rank=int(source.get("RANK", "0")),
        local_rank=int(source.get("LOCAL_RANK", "0")),
        world_size=int(source.get("WORLD_SIZE", "1")),
    )


def resolve_torch_checkpoints_dir(torch_home: str | Path | None = None) -> Path:
    if torch_home:
        torch_home_path = Path(torch_home).expanduser().resolve()
        return torch_home_path / "hub" / "checkpoints"
    return Path(torch.hub.get_dir()).resolve() / "checkpoints"


def preflight_backbone_weights(policy: str, torch_home: str | Path | None = None) -> Path:
    if policy not in BACKBONE_WEIGHT_POLICIES:
        raise ValueError(f"unsupported backbone weight policy: {policy}")

    checkpoints_dir = resolve_torch_checkpoints_dir(torch_home)
    has_resnet50 = checkpoints_dir.exists() and any(checkpoints_dir.glob("resnet50-*.pth"))
    if has_resnet50 or policy == "allow-download":
        return checkpoints_dir

    raise FileNotFoundError(
        "missing cached torchvision resnet50 weights under "
        f"{checkpoints_dir}. Pre-download them or rerun with "
        "--backbone-weight-policy allow-download."
    )


def validate_train_loader_length(num_batches: int, dataset_size: int, batch_size: int, drop_last: bool) -> None:
    if num_batches > 0:
        return
    raise ValueError(
        "train loader has no training batches; "
        f"dataset_size={dataset_size}, batch_size={batch_size}, drop_last={drop_last}"
    )


def should_fail_inference_run(num_failures: int, num_samples: int, max_failure_rate: float) -> bool:
    if num_samples <= 0:
        return True
    if num_failures >= num_samples:
        return True
    return (num_failures / num_samples) > max_failure_rate
