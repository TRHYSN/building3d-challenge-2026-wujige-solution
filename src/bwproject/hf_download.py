from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DownloadPlan:
    repo_id: str
    local_dir: Path
    allow_patterns: list[str]
    hf_token_present: bool
    dry_run: bool

    def to_json(self) -> str:
        payload = asdict(self)
        payload["local_dir"] = str(self.local_dir)
        return json.dumps(payload, indent=2)


def build_download_plan(
    repo_id: str,
    local_dir: Path,
    city_name: str = "Tokyo",
    allow_patterns: list[str] | None = None,
    dry_run: bool = False,
) -> DownloadPlan:
    return DownloadPlan(
        repo_id=repo_id,
        local_dir=local_dir.resolve(),
        allow_patterns=allow_patterns or [f"{city_name}/*"],
        hf_token_present=bool(os.getenv("HF_TOKEN")),
        dry_run=dry_run,
    )


def snapshot_download_with_plan(plan: DownloadPlan) -> Path:
    plan.local_dir.mkdir(parents=True, exist_ok=True)
    if plan.dry_run:
        return plan.local_dir
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for download_tokyo.py. Install requirements/base.txt first.") from exc

    snapshot_download(
        repo_id=plan.repo_id,
        repo_type="dataset",
        local_dir=str(plan.local_dir),
        allow_patterns=plan.allow_patterns,
        token=os.getenv("HF_TOKEN") or None,
        local_dir_use_symlinks=False,
    )
    return plan.local_dir
