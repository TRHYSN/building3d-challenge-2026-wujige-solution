from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def resolve_bwformer_root(project_root: Path, override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    return (project_root / "third_party" / "BWformer").resolve()


def run_script(script_path: Path, args: list[str], cwd: Path | None = None) -> int:
    command = [sys.executable, str(script_path), *args]
    return subprocess.run(command, cwd=str(cwd) if cwd else None, check=False, env=os.environ.copy()).returncode
