from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from bwformer_plus.rasterize import rasterize_xyz


@dataclass(frozen=True)
class PrepareOptions:
    xyz_dir: Path
    wireframe_dir: Path
    output_dir: Path
    train_list_in: Path | None = None
    test_list_in: Path | None = None
    shot: int = 500
    seed: int = 42
    test_ratio: float = 3472 / 33324
    image_size: int = 256
    save_jpg_quality: int = 95
    force: bool = False
    allowed_stems: set[str] | None = None
    raster_mode: str = "height"


def read_name_list(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def strip_ext(name: str) -> str:
    return Path(name).stem


def scan_point_clouds(root: Path) -> dict[str, Path]:
    supported = {".xyz", ".txt", ".pts", ".ply"}
    return {path.stem: path for path in sorted(root.rglob("*")) if path.is_file() and path.suffix.lower() in supported}


def scan_wireframes(root: Path) -> dict[str, Path]:
    return {path.stem: path for path in sorted(root.rglob("*.obj")) if path.is_file()}


def load_point_cloud(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in {".xyz", ".txt", ".pts"}:
        point_cloud = np.loadtxt(path, dtype=np.float64)
        if point_cloud.ndim == 1:
            point_cloud = point_cloud[None, :]
        if point_cloud.shape[1] < 3:
            raise ValueError(f"{path} has <3 columns.")
        return point_cloud[:, :3]
    if ext == ".ply":
        raise RuntimeError("PLY input is not supported in the bootstrap workspace. Convert to xyz/txt/pts first.")
    raise ValueError(f"Unsupported point cloud extension: {path.suffix}")


def load_wireframe_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    edges = set()
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            vertices.append([float(value) for value in parts[1:4]])
        elif parts[0] == "l" and len(parts) >= 3:
            a, b = sorted([int(parts[1]) - 1, int(parts[2]) - 1])
            if a != b:
                edges.add((a, b))
    if not vertices:
        raise ValueError(f"No vertices found in {path}")
    vertices_np = np.asarray(vertices, dtype=np.float64)
    edges_np = np.asarray(sorted(edges), dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64)
    return vertices_np, edges_np


def normalize_building(points_xyz: np.ndarray, wf_vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    centroid = np.mean(points_xyz[:, :3], axis=0)
    points_centered = points_xyz[:, :3] - centroid
    vertices_centered = wf_vertices - centroid
    combo = np.vstack([points_centered, vertices_centered]) if len(vertices_centered) else points_centered
    max_distance = float(np.max(np.linalg.norm(combo, axis=1)))
    if not math.isfinite(max_distance) or max_distance <= 0:
        max_distance = 1.0
    points_norm = (points_centered / max_distance + 1.0) * 127.5
    vertices_norm = (vertices_centered / max_distance + 1.0) * 127.5
    return np.clip(points_norm, 0, 255), np.clip(vertices_norm, 0, 255), centroid, max_distance


def build_height_map(points_norm: np.ndarray, image_size: int = 256) -> np.ndarray:
    x_pixels = np.floor(points_norm[:, 0]).astype(np.int32)
    y_pixels = np.floor(points_norm[:, 1]).astype(np.int32)
    z_vals = points_norm[:, 2]

    x_pixels = np.clip(x_pixels, 0, image_size - 1)
    y_pixels = np.clip(y_pixels, 0, image_size - 1)

    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    for x, y, z in zip(x_pixels, y_pixels, z_vals):
        z_u8 = np.uint8(np.clip(round(float(z)), 0, 255))
        current = image[y, x, 0]
        if current == 0 or z_u8 < current:
            image[y, x] = np.array([z_u8, z_u8, z_u8], dtype=np.uint8)
    return image


def build_raster6_rgb(points_xyz: np.ndarray, image_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    raster, _meta = rasterize_xyz(points_xyz, image_size=image_size)
    rgb = np.stack(
        [
            raster[:, :, 0],
            raster[:, :, 2],
            np.maximum(raster[:, :, 4], raster[:, :, 5]),
        ],
        axis=-1,
    )
    return (np.clip(rgb * 255.0, 0, 255).astype(np.uint8), raster)


def build_annotation(vertices_norm: np.ndarray, edges: np.ndarray) -> dict[tuple[float, float, float], list[np.ndarray]]:
    neighbors: dict[int, list[int]] = {}
    for a, b in edges:
        neighbors.setdefault(int(a), []).append(int(b))
        neighbors.setdefault(int(b), []).append(int(a))
    annotation: dict[tuple[float, float, float], list[np.ndarray]] = {}
    for vertex_index, connections in neighbors.items():
        key = tuple(float(value) for value in vertices_norm[vertex_index].tolist())
        annotation[key] = [np.asarray(vertices_norm[neighbor], dtype=np.float64) for neighbor in connections]
    return annotation


def choose_split(
    all_names: list[str],
    train_list_in: list[str],
    test_list_in: list[str],
    seed: int,
    test_ratio: float,
) -> tuple[list[str], list[str]]:
    if train_list_in and test_list_in:
        train_names = [strip_ext(name) for name in train_list_in if strip_ext(name) in all_names]
        test_names = [strip_ext(name) for name in test_list_in if strip_ext(name) in all_names]
        return sorted(train_names), sorted(test_names)

    names = list(sorted(all_names))
    if len(names) == 1:
        return names, []
    rng = random.Random(seed)
    rng.shuffle(names)
    test_n = max(1, int(round(len(names) * test_ratio)))
    return sorted(names[test_n:]), sorted(names[:test_n])


def write_name_list(path: Path, names: Iterable[str]) -> None:
    path.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")


def prepare_dataset(options: PrepareOptions) -> dict[str, object]:
    xyz_dir = options.xyz_dir.resolve()
    wf_dir = options.wireframe_dir.resolve()
    output_dir = options.output_dir.resolve()

    if output_dir.exists() and options.force:
        shutil.rmtree(output_dir)

    rgb_dir = output_dir / "rgb"
    annot_dir = output_dir / "annot"
    meta_dir = output_dir / "meta"
    raster6_dir = output_dir / "raster6"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    annot_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    if options.raster_mode == "raster6_rgb":
        raster6_dir.mkdir(parents=True, exist_ok=True)
    elif options.raster_mode != "height":
        raise ValueError(f"unsupported raster_mode: {options.raster_mode}")

    pc_map = scan_point_clouds(xyz_dir)
    wf_map = scan_wireframes(wf_dir)
    common_names = sorted(set(pc_map) & set(wf_map))
    if options.allowed_stems is not None:
        common_names = [name for name in common_names if name in options.allowed_stems]
    if not common_names:
        raise RuntimeError("No overlapping stems between point clouds and wireframes.")

    train_full, test_names = choose_split(
        common_names,
        read_name_list(options.train_list_in),
        read_name_list(options.test_list_in),
        options.seed,
        options.test_ratio,
    )

    shuffled_train = train_full[:]
    random.Random(options.seed).shuffle(shuffled_train)
    train_active = sorted(shuffled_train[: min(options.shot, len(shuffled_train))]) if options.shot > 0 else sorted(train_full)

    for name in common_names:
        points_xyz = load_point_cloud(pc_map[name])
        wf_vertices, wf_edges = load_wireframe_obj(wf_map[name])
        points_norm, vertices_norm, centroid, max_distance = normalize_building(points_xyz, wf_vertices)
        if options.raster_mode == "raster6_rgb":
            image, raster6 = build_raster6_rgb(points_xyz, image_size=options.image_size)
            np.save(raster6_dir / f"{name}.npy", raster6, allow_pickle=False)
        else:
            image = build_height_map(points_norm, image_size=options.image_size)
        annotation = build_annotation(vertices_norm, wf_edges)

        Image.fromarray(image).save(rgb_dir / f"{name}.jpg", quality=options.save_jpg_quality)
        np.save(annot_dir / f"{name}.npy", annotation, allow_pickle=True)
        np.savez(
            meta_dir / f"{name}.npz",
            centroid=centroid.astype(np.float64),
            max_distance=np.array([max_distance], dtype=np.float64),
            source_point_cloud=str(pc_map[name]),
            source_wireframe=str(wf_map[name]),
        )

    write_name_list(output_dir / "all_list.txt", common_names)
    write_name_list(output_dir / "train_pool.txt", train_full)
    write_name_list(output_dir / "train_list_full.txt", train_full)
    write_name_list(output_dir / f"train_list_{len(train_active)}.txt", train_active)
    write_name_list(output_dir / "train_list.txt", train_active)
    write_name_list(output_dir / "test_list.txt", test_names)

    summary = {
        "num_all": len(common_names),
        "num_train_full": len(train_full),
        "num_train_active": len(train_active),
        "num_test": len(test_names),
        "shot": len(train_active),
        "seed": options.seed,
        "image_size": options.image_size,
        "raster_mode": options.raster_mode,
        "output_dir": str(output_dir),
    }
    (output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def reproject_dataset_from_meta(
    source_processed: Path,
    output_dir: Path,
    raster_mode: str = "raster6_rgb",
    image_size: int = 256,
    save_jpg_quality: int = 95,
    force: bool = False,
) -> dict[str, object]:
    source_processed = source_processed.resolve()
    output_dir = output_dir.resolve()
    if raster_mode != "raster6_rgb":
        raise ValueError(f"unsupported raster_mode: {raster_mode}")
    if output_dir.exists() and force:
        shutil.rmtree(output_dir)

    rgb_dir = output_dir / "rgb"
    annot_dir = output_dir / "annot"
    meta_dir = output_dir / "meta"
    raster6_dir = output_dir / "raster6"
    for directory in [rgb_dir, annot_dir, meta_dir, raster6_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    names = read_name_list(source_processed / "train_list.txt") + read_name_list(source_processed / "test_list.txt")
    if not names:
        names = sorted(path.stem for path in (source_processed / "meta").glob("*.npz"))

    reprojected = 0
    for name in names:
        source_meta_path = source_processed / "meta" / f"{name}.npz"
        source_annot_path = source_processed / "annot" / f"{name}.npy"
        if not source_meta_path.exists() or not source_annot_path.exists():
            continue
        meta = np.load(source_meta_path, allow_pickle=True)
        point_cloud_path = Path(str(meta["source_point_cloud"]))
        points_xyz = load_point_cloud(point_cloud_path)
        image, raster6 = build_raster6_rgb(points_xyz, image_size=image_size)
        Image.fromarray(image).save(rgb_dir / f"{name}.jpg", quality=save_jpg_quality)
        np.save(raster6_dir / f"{name}.npy", raster6, allow_pickle=False)
        shutil.copy2(source_annot_path, annot_dir / f"{name}.npy")
        shutil.copy2(source_meta_path, meta_dir / f"{name}.npz")
        reprojected += 1

    for list_name in ["all_list.txt", "train_pool.txt", "train_list_full.txt", "train_list.txt", "test_list.txt"]:
        source_list = source_processed / list_name
        if source_list.exists():
            shutil.copy2(source_list, output_dir / list_name)

    summary = {
        "source_processed": str(source_processed),
        "output_dir": str(output_dir),
        "raster_mode": raster_mode,
        "image_size": image_size,
        "num_reprojected": reprojected,
    }
    (output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
