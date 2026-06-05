from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _resolve_path(value: str | None, default: Path) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    return default.resolve()


@dataclass(frozen=True)
class WorkspaceSettings:
    project_root: Path
    data_root: Path
    raw_root: Path
    external_root: Path
    processed_root: Path
    runs_root: Path
    reports_root: Path
    hf_home: Path | None
    city_name: str
    profile: str
    device: str
    hf_token_present: bool


def load_settings() -> WorkspaceSettings:
    project_root = _resolve_path(os.getenv("BW_PROJECT_ROOT"), Path.cwd())
    data_root = _resolve_path(os.getenv("BW_DATA_ROOT"), project_root / "data")
    return WorkspaceSettings(
        project_root=project_root,
        data_root=data_root,
        raw_root=_resolve_path(os.getenv("BW_RAW_ROOT"), data_root / "raw"),
        external_root=_resolve_path(os.getenv("BW_EXTERNAL_ROOT"), data_root / "external"),
        processed_root=_resolve_path(os.getenv("BW_PROCESSED_ROOT"), data_root / "processed"),
        runs_root=_resolve_path(os.getenv("BW_RUNS_ROOT"), project_root / "runs"),
        reports_root=_resolve_path(os.getenv("BW_REPORTS_ROOT"), project_root / "reports"),
        hf_home=Path(os.environ["HF_HOME"]).expanduser().resolve() if os.getenv("HF_HOME") else None,
        city_name=os.getenv("BW_CITY_NAME", "Tokyo"),
        profile=os.getenv("BW_PROFILE", "local"),
        device=os.getenv("BW_DEVICE", "cpu"),
        hf_token_present=bool(os.getenv("HF_TOKEN")),
    )
