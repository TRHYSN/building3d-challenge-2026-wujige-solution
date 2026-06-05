from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def build_training_command(
    script_path: Path,
    args: list[str],
    nproc_per_node: int = 1,
    master_port: int | None = None,
) -> list[str]:
    if nproc_per_node <= 1:
        return [sys.executable, str(script_path), *args]

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(nproc_per_node),
    ]
    if master_port is not None:
        command.extend(["--master_port", str(master_port)])
    command.extend([str(script_path), *args])
    return command


def run_training_wrapper(
    script_path: Path,
    args: list[str],
    cwd: Path | None = None,
    nproc_per_node: int = 1,
    master_port: int | None = None,
) -> int:
    command = build_training_command(
        script_path,
        args,
        nproc_per_node=nproc_per_node,
        master_port=master_port,
    )
    return subprocess.run(command, cwd=str(cwd) if cwd else None, check=False, env=os.environ.copy()).returncode
