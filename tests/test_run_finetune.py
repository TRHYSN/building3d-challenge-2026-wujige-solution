import importlib.util
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_finetune.py"
SPEC = importlib.util.spec_from_file_location("run_finetune_script", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_parse_args_forwards_unknown_training_flags(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_finetune.py",
            "--data-path",
            "/tmp/data",
            "--output-dir",
            "/tmp/out",
            "--pretrained",
            "/tmp/ckpt.pth",
            "--epochs",
            "2",
            "--batch_size",
            "1",
        ],
    )

    args = MODULE.parse_args()

    assert args.data_path == "/tmp/data"
    assert args.output_dir == "/tmp/out"
    assert args.pretrained == "/tmp/ckpt.pth"
    assert args.extra_args == ["--epochs", "2", "--batch_size", "1"]


def test_parse_args_keeps_ddp_wrapper_flags_out_of_forwarded_training_args(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_finetune.py",
            "--data-path",
            "/tmp/data",
            "--output-dir",
            "/tmp/out",
            "--nproc-per-node",
            "4",
            "--master-port",
            "29517",
            "--epochs",
            "2",
        ],
    )

    args = MODULE.parse_args()

    assert args.nproc_per_node == 4
    assert args.master_port == 29517
    assert args.extra_args == ["--epochs", "2"]


def test_parse_args_forwards_freeze_backbone_to_training_args(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_finetune.py",
            "--data-path",
            "/tmp/data",
            "--output-dir",
            "/tmp/out",
            "--freeze-backbone",
        ],
    )

    args = MODULE.parse_args()

    assert args.extra_args == ["--freeze-backbone"]


def test_validate_paths_raises_when_pretrained_missing(tmp_path):
    data_path = tmp_path / "processed"
    data_path.mkdir()

    with pytest.raises(FileNotFoundError, match="pretrained"):
        MODULE.validate_paths(
            data_path=data_path,
            pretrained=tmp_path / "missing.pth",
        )


def test_validate_paths_accepts_existing_inputs(tmp_path):
    data_path = tmp_path / "processed"
    pretrained = tmp_path / "checkpoint.pth"
    data_path.mkdir()
    pretrained.write_text("stub", encoding="utf-8")

    MODULE.validate_paths(
        data_path=data_path,
        pretrained=pretrained,
    )
