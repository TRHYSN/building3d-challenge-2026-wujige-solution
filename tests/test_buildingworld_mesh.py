from __future__ import annotations

import numpy as np
import subprocess
import sys

from bwproject.buildingworld_mesh import convert_wireframe_file, wireframe_to_lod2_mesh
from bwproject.mesh_quality import mesh_quality_report
from bwproject.mesh_io import load_mesh_obj, load_wireframe_obj, save_mesh_obj


def test_load_wireframe_obj_accepts_lines_and_faces(tmp_path):
    wireframe = tmp_path / "roof.obj"
    wireframe.write_text(
        "\n".join(
            [
                "v 0 0 2",
                "v 1 0 2",
                "v 1 1 2",
                "v 0 1 2",
                "l 1 2 3",
                "f 1 3 4",
            ]
        ),
        encoding="utf-8",
    )

    vertices, edges = load_wireframe_obj(wireframe)

    assert vertices.shape == (4, 3)
    assert sorted(map(tuple, edges.tolist())) == [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)]


def test_wireframe_to_lod2_mesh_adds_roof_walls_and_bottom():
    vertices = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    edges = np.asarray([(0, 1), (1, 2), (2, 3), (0, 3)], dtype=np.int64)

    mesh_vertices, faces = wireframe_to_lod2_mesh(vertices, edges, add_bottom="auto")

    assert mesh_vertices.shape == (8, 3)
    assert len(faces) == 6
    assert all(len(face) >= 3 for face in faces)
    assert np.allclose(mesh_vertices[4:, 2], 2.0)


def test_wireframe_to_lod2_mesh_uses_point_cloud_ground_percentile():
    vertices = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    edges = np.asarray([(0, 1), (1, 2), (2, 3), (0, 3)], dtype=np.int64)
    point_cloud = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )

    mesh_vertices, _ = wireframe_to_lod2_mesh(vertices, edges, point_cloud=point_cloud)

    assert np.allclose(mesh_vertices[4:, 2], np.percentile(point_cloud[:, 2], 2))
    assert np.all(mesh_vertices[:4, 2] > mesh_vertices[4:, 2])


def test_wireframe_to_lod2_mesh_uses_edges_to_extract_roof_patches():
    vertices = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [2.0, 2.0, 2.0],
            [0.0, 2.0, 2.0],
            [1.0, 1.0, 3.0],
        ],
        dtype=np.float64,
    )
    edges = np.asarray(
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (0, 3),
            (0, 4),
            (1, 4),
            (2, 4),
            (3, 4),
        ],
        dtype=np.int64,
    )

    _, faces = wireframe_to_lod2_mesh(vertices, edges, add_bottom="no")

    assert len(faces) == 4
    assert sorted(len(face) for face in faces) == [3, 3, 3, 3]
    assert all(set(face) != set(range(5)) for face in faces)


def test_wireframe_to_lod2_mesh_ignores_duplicate_xy_edges_for_walls(tmp_path):
    vertices = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 3.0],
            [1.0, 0.0, 3.0],
            [1.0, 1.0, 3.0],
            [0.0, 1.0, 3.0],
        ],
        dtype=np.float64,
    )
    edges = np.asarray(
        [
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ],
        dtype=np.int64,
    )

    mesh_vertices, faces = wireframe_to_lod2_mesh(vertices, edges, point_cloud=np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]))
    out = tmp_path / "mesh.obj"
    save_mesh_obj(out, mesh_vertices, faces)

    report = mesh_quality_report(out)
    assert report["ok"]
    assert report["num_zero_area_faces"] == 0


def test_wireframe_to_lod2_mesh_triangulates_non_planar_roof_patches(tmp_path):
    vertices = np.asarray(
        [
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.2],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.3],
        ],
        dtype=np.float64,
    )
    edges = np.asarray([(0, 1), (1, 2), (2, 3), (3, 0)], dtype=np.int64)

    mesh_vertices, faces = wireframe_to_lod2_mesh(vertices, edges, point_cloud=np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]))
    out = tmp_path / "mesh.obj"
    save_mesh_obj(out, mesh_vertices, faces)

    report = mesh_quality_report(out)
    assert report["ok"]
    assert report["num_non_planar_faces"] == 0


def test_convert_wireframe_file_writes_face_obj(tmp_path):
    wireframe = tmp_path / "sample.obj"
    wireframe.write_text(
        "\n".join(
            [
                "v 0 0 3",
                "v 2 0 3",
                "v 2 1 3",
                "v 0 1 3",
                "l 1 2",
                "l 2 3",
                "l 3 4",
                "l 4 1",
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "mesh.obj"

    summary = convert_wireframe_file(wireframe, out)
    mesh_vertices, mesh_faces = load_mesh_obj(out)

    assert summary["num_faces"] == 6
    assert mesh_vertices.shape == (8, 3)
    assert len(mesh_faces) == 6


def test_save_and_load_mesh_obj_round_trip(tmp_path):
    out = tmp_path / "mesh.obj"
    vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = [[0, 1, 2]]

    save_mesh_obj(out, vertices, faces)
    loaded_vertices, loaded_faces = load_mesh_obj(out)

    assert np.allclose(loaded_vertices, vertices)
    assert loaded_faces == faces


def test_convert_wireframe_to_mesh_cli_converts_directory(tmp_path):
    wireframe_dir = tmp_path / "wireframes"
    wireframe_dir.mkdir()
    (wireframe_dir / "sample.obj").write_text(
        "\n".join(
            [
                "v 0 0 3",
                "v 1 0 3",
                "v 1 1 3",
                "v 0 1 3",
                "l 1 2",
                "l 2 3",
                "l 3 4",
                "l 4 1",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "mesh"

    subprocess.run(
        [
            sys.executable,
            "scripts/convert_buildingworld_wireframe_to_mesh.py",
            "--wireframe-dir",
            str(wireframe_dir),
            "--out",
            str(out_dir),
        ],
        check=True,
    )

    _, faces = load_mesh_obj(out_dir / "sample.obj")
    assert len(faces) == 6


def test_convert_wireframe_to_mesh_cli_uses_point_cloud_ground(tmp_path):
    wireframe_dir = tmp_path / "wireframes"
    wireframe_dir.mkdir()
    (wireframe_dir / "sample.obj").write_text(
        "\n".join(
            [
                "v 0 0 3",
                "v 1 0 3",
                "v 1 1 3",
                "v 0 1 3",
                "l 1 2",
                "l 2 3",
                "l 3 4",
                "l 4 1",
            ]
        ),
        encoding="utf-8",
    )
    pc_root = tmp_path / "pc"
    pc_root.mkdir()
    (pc_root / "sample.xyz").write_text("0 0 0\n1 0 0\n1 1 3\n0 1 3\n", encoding="utf-8")
    out_dir = tmp_path / "mesh"

    subprocess.run(
        [
            sys.executable,
            "scripts/convert_buildingworld_wireframe_to_mesh.py",
            "--wireframe-dir",
            str(wireframe_dir),
            "--out",
            str(out_dir),
            "--pc-root",
            str(pc_root),
        ],
        check=True,
    )

    vertices, _ = load_mesh_obj(out_dir / "sample.obj")
    assert np.allclose(vertices[4:, 2], np.percentile([0.0, 0.0, 3.0, 3.0], 2))
