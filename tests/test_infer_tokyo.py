import importlib.util
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "infer_tokyo.py"
SPEC = importlib.util.spec_from_file_location("infer_tokyo_script", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
find_pc_file = MODULE.find_pc_file
filter_edges_by_confidence = MODULE.filter_edges_by_confidence


def test_find_pc_file_resolves_nested_point_cloud_by_stem(tmp_path):
    root = tmp_path / "simulated_pc"
    nested = root / "district_a" / "xyz"
    nested.mkdir(parents=True)
    point_cloud = nested / "sample.xyz"
    point_cloud.write_text("0 0 0\n", encoding="utf-8")

    resolved = find_pc_file(root, "sample", ".xyz")

    assert resolved == point_cloud


def test_parse_args_accepts_corner_thresh(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer_tokyo.py",
            "--checkpoint_path",
            "checkpoint_epoch_1.pth",
            "--data_path",
            "processed",
            "--roof_dir",
            "roof",
            "--result_dir",
            "predictions",
            "--corner_thresh",
            "0.05",
        ],
    )

    args = MODULE.parse_args()

    assert args.corner_thresh == 0.05


def test_parse_args_accepts_edge_thresh(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer_tokyo.py",
            "--checkpoint_path",
            "checkpoint_epoch_1.pth",
            "--data_path",
            "processed",
            "--roof_dir",
            "roof",
            "--result_dir",
            "predictions",
            "--edge_thresh",
            "0.8",
        ],
    )

    args = MODULE.parse_args()

    assert args.edge_thresh == 0.8


def test_filter_edges_by_confidence_keeps_edges_at_or_above_threshold():
    pos_edges = np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    edge_confs = np.asarray([0.49, 0.8, 0.95], dtype=np.float64)

    filtered_edges, filtered_confs = filter_edges_by_confidence(pos_edges, edge_confs, 0.8)

    np.testing.assert_array_equal(filtered_edges, np.asarray([[1, 2], [2, 3]], dtype=np.int64))
    np.testing.assert_array_equal(filtered_confs, np.asarray([0.8, 0.95], dtype=np.float64))
