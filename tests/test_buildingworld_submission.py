from __future__ import annotations

import zipfile

import numpy as np
import pytest

from bwproject.buildingworld_submission import (
    create_submission_zip,
    validate_mesh_obj,
    validate_submission_zip,
)
from bwproject.mesh_io import save_mesh_obj


def _write_mesh(path, *, faces=True):
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    save_mesh_obj(path, vertices, [[0, 1, 2]] if faces else [])


def test_validate_mesh_obj_rejects_files_without_faces(tmp_path):
    mesh = tmp_path / "empty.obj"
    _write_mesh(mesh, faces=False)

    report = validate_mesh_obj(mesh)

    assert report["ok"] is False
    assert report["num_vertices"] == 3
    assert report["num_faces"] == 0


def test_create_submission_zip_writes_flat_root_obj_files(tmp_path):
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    _write_mesh(pred_dir / "a.obj")
    _write_mesh(pred_dir / "b.obj")
    out_zip = tmp_path / "submission.zip"

    manifest = create_submission_zip(pred_dir, out_zip, required_ids=["a", "b"])

    assert manifest["ok"] is True
    assert manifest["num_files"] == 2
    with zipfile.ZipFile(out_zip) as archive:
        assert archive.namelist() == ["a.obj", "b.obj"]


def test_create_submission_zip_rejects_missing_required_ids(tmp_path):
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    _write_mesh(pred_dir / "a.obj")

    with pytest.raises(ValueError, match="missing required mesh predictions"):
        create_submission_zip(pred_dir, tmp_path / "submission.zip", required_ids=["a", "b"])


def test_validate_submission_zip_detects_nested_paths_and_missing_ids(tmp_path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("nested/a.obj", "v 0 0 0\n")
        archive.writestr("readme.txt", "bad")

    report = validate_submission_zip(zip_path, required_ids=["a", "b"])

    assert report["ok"] is False
    assert report["nested_paths"] == ["nested/a.obj"]
    assert report["non_obj_entries"] == ["readme.txt"]
    assert report["missing_ids"] == ["b"]
