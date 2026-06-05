#!/usr/bin/env python3
"""Workspace inference wrapper migrated from Colab.

This script still depends on an official BWFormer checkout under `third_party/BWformer`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.bwformer_runtime import preflight_backbone_weights, should_fail_inference_run
from bwproject.checkpointing import load_state_dict_compatible
from bwproject.inference import resolve_bwformer_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("BWFormer Tokyo inference")
    parser.add_argument("--bwformer-root", default="")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--roof_dir", type=str, required=True)
    parser.add_argument("--result_dir", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--infer_times", type=int, default=3)
    parser.add_argument("--corner_thresh", "--corner-thresh", type=float, default=0.01)
    parser.add_argument("--edge_thresh", "--edge-thresh", type=float, default=0.0)
    parser.add_argument("--pc_ext", type=str, default=".xyz")
    parser.add_argument("--max_failure_rate", type=float, default=0.0)
    parser.add_argument("--backbone_weight_policy", type=str, choices=["require-cache", "allow-download"], default="require-cache")
    parser.add_argument("--torch_home", type=str, default="")
    return parser.parse_args()


def prepare_imports(bwformer_root: Path) -> None:
    if not bwformer_root.exists():
        raise FileNotFoundError(f"BWFormer repo not found at {bwformer_root}. Clone it into third_party/BWformer first.")
    if str(bwformer_root) not in sys.path:
        sys.path.insert(0, str(bwformer_root))


def scan_point_clouds(root: Path) -> dict[str, Path]:
    supported = {".xyz", ".txt", ".pts"}
    return {path.stem: path for path in sorted(root.rglob("*")) if path.is_file() and path.suffix.lower() in supported}


def find_pc_file(root: Path, name: str, preferred_ext: str = ".xyz", index: dict[str, Path] | None = None) -> Path:
    candidates = [
        root / f"{name}{preferred_ext}",
        root / "xyz" / f"{name}{preferred_ext}",
        root / f"{name}.xyz",
        root / "xyz" / f"{name}.xyz",
        root / f"{name}.txt",
        root / "xyz" / f"{name}.txt",
        root / f"{name}.pts",
        root / "xyz" / f"{name}.pts",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if index is None:
        index = scan_point_clouds(root)
    if index is not None and name in index:
        return index[name]
    raise FileNotFoundError(f"Cannot find point cloud for {name} under {root}")


def load_xyz_like(path: Path) -> np.ndarray:
    point_cloud = np.loadtxt(path, dtype=np.float64)
    if point_cloud.ndim == 1:
        point_cloud = point_cloud[None, :]
    if point_cloud.shape[1] < 3:
        raise ValueError(f"{path} has <3 columns")
    return point_cloud[:, :3]


def filter_edges_by_confidence(pos_edges: np.ndarray, edge_confs: np.ndarray, edge_thresh: float) -> tuple[np.ndarray, np.ndarray]:
    if edge_thresh <= 0.0 or len(pos_edges) == 0:
        return pos_edges, edge_confs
    if len(edge_confs) != len(pos_edges):
        raise ValueError(f"edge_confs length {len(edge_confs)} does not match pos_edges length {len(pos_edges)}")
    keep = edge_confs >= edge_thresh
    return pos_edges[keep], edge_confs[keep]


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Please enable a CUDA runtime before running zero-shot inference.")
    if not 0.0 <= args.max_failure_rate <= 1.0:
        raise ValueError(f"max_failure_rate must be within [0, 1], got {args.max_failure_rate}")

    bwformer_root = resolve_bwformer_root(ROOT, args.bwformer_root)
    prepare_imports(bwformer_root)

    from datasets.data_utils import collate_fn, get_pixel_features
    from datasets.test_outdoor_buildings import testOutdoorBuildingDataset
    from infer import get_results, postprocess_preds, save_wireframe
    from models.corner_models import HeatCorner
    from models.corner_models_3d import HeatCorner3d
    from models.edge_models import HeatEdge
    from models.resnet import ResNetBackbone

    preflight_backbone_weights(args.backbone_weight_policy, args.torch_home or None)
    try:
        checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.checkpoint_path, map_location="cpu")
    checkpoint_args = checkpoint["args"]
    test_dataset = testOutdoorBuildingDataset(
        data_path=args.data_path,
        det_path=None,
        phase="test",
        image_size=args.image_size,
        rand_aug=False,
        inference=True,
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    backbone = nn.DataParallel(ResNetBackbone()).cuda().eval()
    strides = backbone.module.strides
    num_channels = backbone.module.num_channels
    corner_model = nn.DataParallel(
        HeatCorner(
            input_dim=128,
            hidden_dim=256,
            num_feature_levels=4,
            backbone_strides=strides,
            backbone_num_channels=num_channels,
        )
    ).cuda().eval()
    corner_model3d = nn.DataParallel(
        HeatCorner3d(
            input_dim=128,
            hidden_dim=256,
            num_feature_levels=4,
            backbone_strides=strides,
            backbone_num_channels=num_channels,
        )
    ).cuda().eval()
    edge_model = nn.DataParallel(
        HeatEdge(
            input_dim=128,
            hidden_dim=256,
            num_feature_levels=4,
            backbone_strides=strides,
            backbone_num_channels=num_channels,
        )
    ).cuda().eval()

    load_state_dict_compatible(backbone, checkpoint["backbone"], strict=True)
    load_state_dict_compatible(corner_model, checkpoint["corner_model"], strict=True)
    load_state_dict_compatible(corner_model3d, checkpoint["corner_model3d"], strict=True)
    load_state_dict_compatible(edge_model, checkpoint["edge_model"], strict=True)

    pixels, pixel_features = get_pixel_features(image_size=args.image_size)
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    roof_dir = Path(args.roof_dir)
    roof_index = scan_point_clouds(roof_dir)
    num_failures = 0

    with torch.no_grad():
        for index, batch in enumerate(test_loader, start=1):
            image = batch["img"].cuda(non_blocking=True)
            name = batch["name"][0]
            print(f"[{index}/{len(test_loader)}] {name}")
            try:
                point_cloud = load_xyz_like(find_pc_file(roof_dir, name, args.pc_ext, roof_index))
                pred_corners, pred_confs, pos_edges, edge_confs, _ = get_results(
                    image=image,
                    backbone=backbone,
                    corner_model=corner_model,
                    corner_model3d=corner_model3d,
                    edge_model=edge_model,
                    pixels=pixels,
                    pixel_features=pixel_features,
                    args=checkpoint_args,
                    infer_times=args.infer_times,
                    corner_thresh=args.corner_thresh,
                    image_size=args.image_size,
                )
                centroid = np.mean(point_cloud[:, :3], axis=0)
                point_cloud_centered = point_cloud[:, :3] - centroid
                max_distance = float(np.max(np.linalg.norm(point_cloud_centered, axis=1)))
                if max_distance <= 0:
                    max_distance = 1.0
                pred_corners = ((pred_corners - 127.5) / 127.5) * max_distance + centroid
                pos_edges, edge_confs = filter_edges_by_confidence(pos_edges, edge_confs, args.edge_thresh)
                pred_corners, pred_confs, pos_edges = postprocess_preds(pred_corners, pred_confs, pos_edges)
                save_wireframe(pred_corners, pos_edges, str(result_dir / f"{name}.obj"))
            except Exception as exc:
                num_failures += 1
                print(f"! Failed on {name}: {exc}")
                save_wireframe(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int64), str(result_dir / f"{name}.obj"))

    total_samples = len(test_loader)
    failure_rate = (num_failures / total_samples) if total_samples else 1.0
    print(f"Inference summary: failures={num_failures}/{total_samples} ({failure_rate:.2%})")
    if should_fail_inference_run(num_failures, total_samples, args.max_failure_rate):
        raise SystemExit(
            f"inference failed for {num_failures}/{total_samples} samples; "
            f"max_failure_rate={args.max_failure_rate:.2%}"
        )


if __name__ == "__main__":
    main()
