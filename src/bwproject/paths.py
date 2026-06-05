from __future__ import annotations

from pathlib import Path

from .env import WorkspaceSettings, load_settings


def workspace_paths(settings: WorkspaceSettings | None = None) -> dict[str, Path]:
    config = settings or load_settings()
    return {
        "project_root": config.project_root,
        "data_root": config.data_root,
        "raw_root": config.raw_root,
        "external_root": config.external_root,
        "processed_root": config.processed_root,
        "runs_root": config.runs_root,
        "reports_root": config.reports_root,
    }
