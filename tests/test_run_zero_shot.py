import importlib.util
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_zero_shot.py"
SPEC = importlib.util.spec_from_file_location("run_zero_shot_script", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_validate_paths_raises_when_checkpoint_missing(tmp_path):
    data_path = tmp_path / "processed"
    roof_dir = tmp_path / "roof"
    data_path.mkdir()
    roof_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="checkpoint"):
        MODULE.validate_paths(
            checkpoint_path=tmp_path / "missing.pth",
            data_path=data_path,
            roof_dir=roof_dir,
        )


def test_validate_paths_accepts_existing_inputs(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    data_path = tmp_path / "processed"
    roof_dir = tmp_path / "roof"

    checkpoint_path.write_text("stub", encoding="utf-8")
    data_path.mkdir()
    roof_dir.mkdir()

    MODULE.validate_paths(
        checkpoint_path=checkpoint_path,
        data_path=data_path,
        roof_dir=roof_dir,
    )


def test_main_forwards_corner_thresh_to_infer_tokyo(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "checkpoint_epoch_1.pth"
    data_path = tmp_path / "processed"
    roof_dir = tmp_path / "roof"
    result_dir = tmp_path / "predictions"
    checkpoint_path.write_text("stub", encoding="utf-8")
    data_path.mkdir()
    roof_dir.mkdir()

    captured = {}

    def fake_run_script(script_path, script_args, cwd):
        captured["script_path"] = script_path
        captured["script_args"] = script_args
        captured["cwd"] = cwd
        return 0

    monkeypatch.setattr(MODULE, "run_script", fake_run_script)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_zero_shot.py",
            "--checkpoint-path",
            str(checkpoint_path),
            "--data-path",
            str(data_path),
            "--roof-dir",
            str(roof_dir),
            "--result-dir",
            str(result_dir),
            "--corner-thresh",
            "0.05",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        MODULE.main()

    assert exc.value.code == 0
    assert captured["script_path"] == PROJECT_ROOT / "scripts" / "infer_tokyo.py"
    assert captured["cwd"] == PROJECT_ROOT
    corner_index = captured["script_args"].index("--corner_thresh")
    assert captured["script_args"][corner_index + 1] == "0.05"


def test_main_forwards_edge_thresh_to_infer_tokyo(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "checkpoint_epoch_1.pth"
    data_path = tmp_path / "processed"
    roof_dir = tmp_path / "roof"
    result_dir = tmp_path / "predictions"
    checkpoint_path.write_text("stub", encoding="utf-8")
    data_path.mkdir()
    roof_dir.mkdir()

    captured = {}

    def fake_run_script(script_path, script_args, cwd):
        captured["script_args"] = script_args
        return 0

    monkeypatch.setattr(MODULE, "run_script", fake_run_script)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_zero_shot.py",
            "--checkpoint-path",
            str(checkpoint_path),
            "--data-path",
            str(data_path),
            "--roof-dir",
            str(roof_dir),
            "--result-dir",
            str(result_dir),
            "--edge-thresh",
            "0.8",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        MODULE.main()

    assert exc.value.code == 0
    edge_index = captured["script_args"].index("--edge_thresh")
    assert captured["script_args"][edge_index + 1] == "0.8"
