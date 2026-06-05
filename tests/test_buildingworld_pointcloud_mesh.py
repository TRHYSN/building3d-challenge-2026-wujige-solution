from __future__ import annotations

import numpy as np
import subprocess
import sys

from bwproject.mesh_io import load_mesh_obj
from bwproject.mesh_quality import mesh_quality_report
from bwproject.pointcloud_mesh import pointcloud_to_lod2_mesh


def test_pointcloud_to_lod2_mesh_uses_xy_boundary_and_bottom_face():
    points = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.5],
            [1.0, 1.0, 3.0],
            [0.0, 1.0, 2.25],
            [0.5, 0.5, 4.0],
        ],
        dtype=np.float64,
    )

    vertices, faces = pointcloud_to_lod2_mesh(points)

    assert vertices.shape == (8, 3)
    assert len(faces) == 6
    assert np.allclose(vertices[4:, 2], np.percentile(points[:, 2], 2))
    assert faces[0] == [0, 1, 2, 3]


def test_pointcloud_to_lod2_mesh_can_generate_tin_roof_fallback():
    points = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [2.0, 2.0, 2.0],
            [0.0, 2.0, 2.0],
            [1.0, 1.0, 3.0],
        ],
        dtype=np.float64,
    )

    _, faces = pointcloud_to_lod2_mesh(points, strategy="tin")

    roof_faces = [face for face in faces if len(face) == 3]
    assert len(roof_faces) >= 4


def test_pointcloud_to_lod2_mesh_can_generate_concave_tin():
    points = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [0.0, 1.0, 2.0],
            [1.0, 1.0, 2.4],
            [0.0, 2.0, 2.0],
            [1.0, 2.0, 2.0],
        ],
        dtype=np.float64,
    )

    vertices, faces = pointcloud_to_lod2_mesh(points, strategy="concave_tin")

    assert vertices.shape[0] > 8
    assert sum(1 for face in faces if len(face) == 3) >= 2


def test_pointcloud_to_lod2_mesh_handles_single_xy_column(tmp_path):
    points = np.asarray(
        [
            [3.0, 4.0, -1.0],
            [3.0, 4.0, 1.0],
            [3.0, 4.0, 2.0],
        ],
        dtype=np.float64,
    )

    vertices, faces = pointcloud_to_lod2_mesh(points, strategy="tin")
    out = tmp_path / "mesh.obj"
    from bwproject.mesh_io import save_mesh_obj

    save_mesh_obj(out, vertices, faces)

    report = mesh_quality_report(out)
    assert report["ok"]
    assert report["num_zero_area_faces"] == 0


def test_create_pointcloud_fallback_cli_accepts_concave_tin_strategy(tmp_path):
    pc_root = tmp_path / "pc"
    pc_root.mkdir()
    (pc_root / "sample.xyz").write_text(
        "\n".join(
            [
                "0 0 2",
                "2 0 2",
                "2 2 2",
                "0 2 2",
                "1 1 3",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "mesh"

    subprocess.run(
        [
            sys.executable,
            "scripts/create_buildingworld_mesh_fallback.py",
            "--pc-root",
            str(pc_root),
            "--out",
            str(out_dir),
            "--strategy",
            "concave_tin",
        ],
        check=True,
    )

    _, faces = load_mesh_obj(out_dir / "sample.obj")
    assert sum(1 for face in faces if len(face) == 3) >= 2
