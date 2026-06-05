import importlib.util
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATCH_SCRIPT = PROJECT_ROOT / "scripts" / "patch_bwformer_plus_m0.py"


def load_patch_module():
    spec = importlib.util.spec_from_file_location("patch_bwformer_plus_m0", PATCH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_select_corner_topk_keeps_highest_scores_deterministically():
    from bwformer_plus.candidates import select_corner_topk

    corners = np.asarray([[1, 1], [2, 2], [3, 3], [4, 4]], dtype=np.float64)
    scores = np.asarray([0.10, 0.95, 0.40, 0.95], dtype=np.float64)

    selected_corners, selected_scores = select_corner_topk(corners, scores, max_corners=2)

    np.testing.assert_array_equal(selected_corners, np.asarray([[2, 2], [4, 4]], dtype=np.float64))
    np.testing.assert_array_equal(selected_scores, np.asarray([0.95, 0.95], dtype=np.float64))


def test_candidate_edge_recall_reports_surviving_ground_truth_edges():
    from bwformer_plus.edge_diagnostics import candidate_edge_recall

    gt_edges = np.asarray([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    candidate_edges = np.asarray([[3, 2], [0, 1], [7, 8]], dtype=np.int64)

    result = candidate_edge_recall(candidate_edges, gt_edges)

    assert result["matched"] == 2
    assert result["total"] == 3
    assert result["recall"] == 2 / 3


def test_patch_edge_candidate_multiplier_honors_max_candidates():
    module = load_patch_module()
    source = (
        "            num_candidates = corner_nums[b_i] * 3\n"
        "            ids = sorted_ids[b_i, :max_candidates[b_i]]\n"
        "            filtered_hs.append(hs[b_i][ids])\n"
        "            new_mask = key_padding_mask[b_i][ids]\n"
        "            new_mask[num_candidates:] = True\n"
    )

    patched = module.patch_edge_candidate_multiplier_text(source)

    assert "corner_nums[b_i] * 3" not in patched
    assert "int(max_candidates[b_i].item())" in patched
    assert module.M0_EDGE_CANDIDATE_MARKER in patched
    assert module.patch_edge_candidate_multiplier_text(patched) == patched


def test_patch_corner_random_choice_uses_score_topk():
    module = load_patch_module()
    source = (
        "    if pred_corners.shape[0] > max_corner_num:\n"
        "        indices = np.random.choice(pred_corners.shape[0], max_corner_num, replace=False)\n"
        "        pred_corners = pred_corners[indices]\n"
    )

    patched = module.patch_corner_random_choice_text(source)

    assert "np.random.choice" not in patched
    assert "np.argsort(-scores, kind='stable')" in patched
    assert module.M0_CORNER_TOPK_MARKER in patched
    assert module.patch_corner_random_choice_text(patched) == patched


def test_patch_bwformer_tree_updates_expected_files(tmp_path):
    module = load_patch_module()
    root = tmp_path / "BWformer"
    edge_path = root / "models" / "edge_models.py"
    train_path = root / "train.py"
    infer_path = root / "infer.py"
    edge_path.parent.mkdir(parents=True)
    edge_path.write_text(
        "            num_candidates = corner_nums[b_i] * 3\n"
        "            ids = sorted_ids[b_i, :max_candidates[b_i]]\n"
        "            filtered_hs.append(hs[b_i][ids])\n"
        "            new_mask = key_padding_mask[b_i][ids]\n"
        "            new_mask[num_candidates:] = True\n",
        encoding="utf-8",
    )
    corner_source = (
        "    if pred_corners.shape[0] > max_corner_num:\n"
        "        indices = np.random.choice(pred_corners.shape[0], max_corner_num, replace=False)\n"
        "        pred_corners = pred_corners[indices]\n"
    )
    train_path.write_text(corner_source, encoding="utf-8")
    infer_path.write_text(corner_source, encoding="utf-8")

    changed = module.patch_bwformer_tree(root)

    assert changed == [edge_path, train_path, infer_path]
    assert module.M0_EDGE_CANDIDATE_MARKER in edge_path.read_text(encoding="utf-8")
    assert module.M0_CORNER_TOPK_MARKER in train_path.read_text(encoding="utf-8")
    assert module.M0_CORNER_TOPK_MARKER in infer_path.read_text(encoding="utf-8")


def test_rasterize_xyz_outputs_six_buildingworld_channels():
    from bwformer_plus.rasterize import rasterize_xyz

    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 2.0],
            [1.0, 1.0, 3.0],
        ],
        dtype=np.float64,
    )

    raster, meta = rasterize_xyz(points, image_size=8)

    assert raster.shape == (8, 8, 6)
    assert meta.channels == ["z_max", "z_min", "z_mean", "z_std", "log_density", "valid_mask"]
    assert float(raster[:, :, -1].sum()) > 0


def test_focal_cross_entropy_downweights_easy_examples():
    import torch
    from bwformer_plus.losses import focal_cross_entropy

    logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0]])
    targets = torch.tensor([0, 1])

    focal = focal_cross_entropy(logits, targets, gamma=2.0)
    ce_like = focal_cross_entropy(logits, targets, gamma=0.0)

    assert focal.item() < ce_like.item()


def test_tta_inverse_transform_restores_points():
    from bwformer_plus.tta import inverse_transform_xy, transform_xy

    xy = np.asarray([[2.0, 3.0], [7.0, 11.0]], dtype=np.float64)

    transformed = transform_xy(xy, image_size=16, rotation=90, flip_x=True)
    restored = inverse_transform_xy(transformed, image_size=16, rotation=90, flip_x=True)

    np.testing.assert_allclose(restored, xy)
