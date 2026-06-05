from __future__ import annotations

import numpy as np

from bwproject.buildingworld_submission import validate_mesh_obj
from bwproject.mesh_quality import sanitize_mesh
from bwproject.mesh_io import save_mesh_obj


def test_validate_mesh_obj_strict_rejects_non_planar_roof_face(tmp_path):
    mesh = tmp_path / "nonplanar.obj"
    vertices = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 3.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    save_mesh_obj(mesh, vertices, [[0, 1, 2, 3]])

    report = validate_mesh_obj(mesh, strict=True)

    assert report["ok"] is False
    assert report["num_non_planar_faces"] == 1


def test_validate_mesh_obj_strict_rejects_zero_area_faces(tmp_path):
    mesh = tmp_path / "zero_area.obj"
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    save_mesh_obj(mesh, vertices, [[0, 1, 2]])

    report = validate_mesh_obj(mesh, strict=True)

    assert report["ok"] is False
    assert report["num_zero_area_faces"] == 1


def test_sanitize_mesh_triangulates_non_planar_and_drops_zero_area_faces(tmp_path):
    mesh = tmp_path / "bad.obj"
    vertices = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 3.0],
            [0.0, 1.0, 2.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = [[0, 1, 2, 3], [4, 5, 6]]
    save_mesh_obj(mesh, vertices, faces)

    fixed_vertices, fixed_faces = sanitize_mesh(vertices, faces)
    fixed = tmp_path / "fixed.obj"
    save_mesh_obj(fixed, fixed_vertices, fixed_faces)

    report = validate_mesh_obj(fixed, strict=True)
    assert report["ok"] is True
    assert len(fixed_faces) == 2
