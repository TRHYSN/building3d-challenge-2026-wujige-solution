from __future__ import annotations

import sys

import numpy as np

from scripts.run_buildingworld_challenge_submission import parse_args
from bwproject.buildingworld_challenge_pipeline import (
    fallback_strict_from_quality_gate,
    find_mesh_ids_requiring_fallback,
    has_complete_obj_set,
)
from bwproject.mesh_io import save_mesh_obj


def test_find_mesh_ids_requiring_fallback_reports_missing_and_invalid_meshes(tmp_path):
    mesh_dir = tmp_path / "mesh"
    mesh_dir.mkdir()
    save_mesh_obj(
        mesh_dir / "ok.obj",
        np.asarray([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float),
        [[0, 1, 2]],
    )
    save_mesh_obj(
        mesh_dir / "empty.obj",
        np.asarray([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float),
        [],
    )

    ids = find_mesh_ids_requiring_fallback(mesh_dir, ["ok", "empty", "missing"])

    assert ids == ["empty", "missing"]


def test_find_mesh_ids_requiring_fallback_strict_reports_bad_geometry(tmp_path):
    mesh_dir = tmp_path / "mesh"
    mesh_dir.mkdir()
    save_mesh_obj(
        mesh_dir / "bad.obj",
        np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float),
        [[0, 1, 2]],
    )

    ids = find_mesh_ids_requiring_fallback(mesh_dir, ["bad"], strict=True)

    assert ids == ["bad"]


def test_fallback_strict_from_quality_gate_parses_strict_mode():
    assert fallback_strict_from_quality_gate("strict") is True
    assert fallback_strict_from_quality_gate("off") is False


def test_challenge_submission_cli_accepts_concave_tin_fallback(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_buildingworld_challenge_submission.py",
            "--run-id",
            "smoke",
            "--checkpoint",
            "checkpoint.pth",
            "--infer-script",
            "infer.py",
            "--hub-model",
            "user/model",
            "--fallback-strategy",
            "concave_tin",
        ],
    )

    args = parse_args()

    assert args.fallback_strategy == "concave_tin"


def test_has_complete_obj_set_accepts_all_required_outputs(tmp_path):
    pred_dir = tmp_path / "wireframes"
    pred_dir.mkdir()
    (pred_dir / "a.obj").write_text("v 0 0 0\n", encoding="utf-8")
    (pred_dir / "b.obj").write_text("v 0 0 0\n", encoding="utf-8")

    assert has_complete_obj_set(pred_dir, ["a", "b"]) is True
    assert has_complete_obj_set(pred_dir, ["a", "b", "c"]) is False
