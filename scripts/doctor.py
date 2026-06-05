#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.env import load_settings


def main() -> None:
    settings = load_settings()
    checks = {
        "python_version": sys.version.split()[0],
        "project_root_exists": settings.project_root.exists(),
        "data_root_exists": settings.data_root.exists(),
        "raw_root_exists": settings.raw_root.exists(),
        "external_root_exists": settings.external_root.exists(),
        "processed_root_exists": settings.processed_root.exists(),
        "runs_root_exists": settings.runs_root.exists(),
        "reports_root_exists": settings.reports_root.exists(),
        "hf_token_present": settings.hf_token_present,
        "profile": settings.profile,
        "device": settings.device,
    }
    try:
        import torch

        checks["torch_available"] = True
        checks["cuda_available"] = torch.cuda.is_available()
    except Exception:
        checks["torch_available"] = False
        checks["cuda_available"] = False
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
