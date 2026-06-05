from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from .buildingworld_submission import read_id_file, scan_mesh_predictions, validate_mesh_obj, write_json


def fallback_strict_from_quality_gate(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"", "off", "false", "0", "none"}:
        return False
    if normalized == "strict":
        return True
    raise ValueError(f"unknown quality gate mode: {value!r}")


def find_mesh_ids_requiring_fallback(mesh_dir: str | Path, required_ids: Sequence[str], strict: bool = False) -> list[str]:
    predictions = scan_mesh_predictions(mesh_dir)
    fallback_ids: list[str] = []
    for sample_id in required_ids:
        path = predictions.get(sample_id)
        if path is None:
            fallback_ids.append(sample_id)
            continue
        if not validate_mesh_obj(path, strict=strict)["ok"]:
            fallback_ids.append(sample_id)
    return fallback_ids


def has_complete_obj_set(pred_dir: str | Path, required_ids: Sequence[str]) -> bool:
    root = Path(pred_dir)
    existing = {path.stem for path in root.glob("*.obj") if path.is_file()}
    return all(sample_id in existing for sample_id in required_ids)


def run_command(cmd: Sequence[str], log_path: str | Path, cwd: str | Path | None = None, env: dict[str, str] | None = None) -> int:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(cmd) + "\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, text=True, check=False)
        handle.write(f"\nexit_code={proc.returncode}\n")
        return int(proc.returncode)


def load_env_file(path: str | Path) -> None:
    env_path = Path(path)
    if not env_path.exists():
        raise FileNotFoundError(env_path)
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)


def write_ids_file(path: str | Path, ids: Sequence[str]) -> None:
    Path(path).write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")


def read_required_ids(path: str | Path) -> list[str]:
    return read_id_file(path)


def copy_fallback_meshes(fallback_dir: str | Path, mesh_dir: str | Path, ids: Sequence[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fallback_root = Path(fallback_dir)
    mesh_root = Path(mesh_dir)
    for sample_id in ids:
        source = fallback_root / f"{sample_id}.obj"
        target = mesh_root / f"{sample_id}.obj"
        if not source.exists():
            rows.append({"id": sample_id, "source": str(source), "target": str(target), "copied": False})
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        rows.append({"id": sample_id, "source": str(source), "target": str(target), "copied": True})
    return rows


def extra_args_from_json(value: str) -> list[str]:
    if not value:
        return []
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError("--infer-extra-args-json must decode to a JSON string array")
    return list(parsed)


def default_python() -> str:
    return sys.executable
