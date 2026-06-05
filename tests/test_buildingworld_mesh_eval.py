from __future__ import annotations

import subprocess
import sys

import numpy as np

from bwproject.buildingworld_mesh_eval import evaluate_mesh_directory, evaluate_mesh_pair, pointcloud_mesh_proxy
from bwproject.mesh_io import save_mesh_obj


def _write_triangle(path, scale=1.0):
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [scale, 0.0, 0.0],
            [0.0, scale, 0.0],
        ],
        dtype=np.float64,
    )
    save_mesh_obj(path, vertices, [[0, 1, 2]])


def test_evaluate_mesh_pair_reports_zero_vertex_chamfer_for_identical_meshes(tmp_path):
    pred = tmp_path / "pred.obj"
    gt = tmp_path / "gt.obj"
    _write_triangle(pred)
    _write_triangle(gt)

    metrics = evaluate_mesh_pair(pred, gt)

    assert metrics["vertex_chamfer"] == 0.0
    assert metrics["V_Ratio"] == 1.0
    assert metrics["F_Ratio"] == 1.0


def test_evaluate_mesh_directory_uses_list_file_and_tracks_missing(tmp_path):
    pred_dir = tmp_path / "pred"
    gt_dir = tmp_path / "gt"
    pred_dir.mkdir()
    gt_dir.mkdir()
    _write_triangle(pred_dir / "a.obj")
    _write_triangle(gt_dir / "a.obj")
    _write_triangle(gt_dir / "b.obj")
    list_file = tmp_path / "ids.txt"
    list_file.write_text("a\nb\n", encoding="utf-8")

    report = evaluate_mesh_directory(pred_dir, gt_dir, list_file)

    assert report["num_samples"] == 2
    assert report["num_evaluated"] == 1
    assert report["missing_pred"] == ["b"]
    assert report["metrics"]["vertex_chamfer"] == 0.0


def test_evaluate_mesh_cli_writes_json(tmp_path):
    pred_dir = tmp_path / "pred"
    gt_dir = tmp_path / "gt"
    pred_dir.mkdir()
    gt_dir.mkdir()
    _write_triangle(pred_dir / "a.obj")
    _write_triangle(gt_dir / "a.obj")
    list_file = tmp_path / "ids.txt"
    list_file.write_text("a\n", encoding="utf-8")
    out_json = tmp_path / "eval.json"

    subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_buildingworld_mesh.py",
            "--pred-dir",
            str(pred_dir),
            "--gt-dir",
            str(gt_dir),
            "--list-file",
            str(list_file),
            "--out-json",
            str(out_json),
        ],
        check=True,
    )

    assert out_json.exists()


def test_pointcloud_mesh_proxy_ranks_shifted_mesh_worse(tmp_path):
    good = tmp_path / "good.obj"
    shifted = tmp_path / "shifted.obj"
    save_mesh_obj(
        good,
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        [[0, 1, 2]],
    )
    save_mesh_obj(
        shifted,
        np.asarray([[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0]], dtype=np.float64),
        [[0, 1, 2]],
    )
    point_cloud = np.asarray([[0.2, 0.2, 0.0], [0.6, 0.2, 0.0], [0.2, 0.6, 0.0]], dtype=np.float64)

    good_proxy = pointcloud_mesh_proxy(good, point_cloud, max_surface_points=128, seed=7)
    shifted_proxy = pointcloud_mesh_proxy(shifted, point_cloud, max_surface_points=128, seed=7)

    assert good_proxy["proxy_chamfer"] < shifted_proxy["proxy_chamfer"]
    assert good_proxy["pc_to_mesh_p95"] < 0.2


def test_evaluate_mesh_proxy_cli_writes_json(tmp_path):
    pred_dir = tmp_path / "pred"
    pc_root = tmp_path / "pc"
    pred_dir.mkdir()
    pc_root.mkdir()
    _write_triangle(pred_dir / "a.obj")
    (pc_root / "a.xyz").write_text("0.1 0.1 0\n0.5 0.1 0\n0.1 0.5 0\n", encoding="utf-8")
    list_file = tmp_path / "ids.txt"
    list_file.write_text("a\n", encoding="utf-8")
    out_json = tmp_path / "proxy.json"

    subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_buildingworld_mesh_proxy.py",
            "--pred-dir",
            str(pred_dir),
            "--pc-root",
            str(pc_root),
            "--list-file",
            str(list_file),
            "--out-json",
            str(out_json),
            "--max-pc-points",
            "16",
            "--max-surface-points",
            "64",
        ],
        check=True,
    )

    assert out_json.exists()
