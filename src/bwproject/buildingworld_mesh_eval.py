from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mesh_io import load_mesh_obj


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _vertex_chamfer(pred_vertices: np.ndarray, gt_vertices: np.ndarray) -> float:
    if len(pred_vertices) == 0 or len(gt_vertices) == 0:
        return float("inf")
    diff = pred_vertices[:, None, :] - gt_vertices[None, :, :]
    distances = np.linalg.norm(diff, axis=2)
    return float(np.mean(np.min(distances, axis=1)) + np.mean(np.min(distances, axis=0)))


def _fan_triangles(faces: list[list[int]]) -> list[tuple[int, int, int]]:
    triangles: list[tuple[int, int, int]] = []
    for face in faces:
        if len(face) < 3:
            continue
        root = int(face[0])
        for index in range(1, len(face) - 1):
            triangles.append((root, int(face[index]), int(face[index + 1])))
    return triangles


def _triangle_areas(vertices: np.ndarray, triangles: list[tuple[int, int, int]]) -> np.ndarray:
    if not triangles:
        return np.zeros((0,), dtype=np.float64)
    tri = vertices[np.asarray(triangles, dtype=np.int64)]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def sample_mesh_surface_points(vertices: np.ndarray, faces: list[list[int]], max_samples: int = 1024, seed: int = 0) -> np.ndarray:
    triangles = _fan_triangles(faces)
    areas = _triangle_areas(vertices, triangles)
    valid = np.flatnonzero(areas > 1e-10)
    if len(valid) == 0:
        return vertices[: min(len(vertices), max_samples)].copy()
    rng = np.random.default_rng(seed)
    probabilities = areas[valid] / float(np.sum(areas[valid]))
    chosen = rng.choice(valid, size=max(1, int(max_samples)), replace=True, p=probabilities)
    tri = vertices[np.asarray([triangles[int(index)] for index in chosen], dtype=np.int64)]
    uv = rng.random((len(chosen), 2), dtype=np.float64)
    flip = uv.sum(axis=1) > 1.0
    uv[flip] = 1.0 - uv[flip]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])


def _downsample_points(points: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if len(points) <= max_points:
        return points[:, :3].copy()
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(points), size=max_points, replace=False)
    return points[np.sort(indices), :3].copy()


def _nearest_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    if len(source) == 0 or len(target) == 0:
        return np.full((len(source),), np.inf, dtype=np.float64)
    try:
        from scipy.spatial import cKDTree

        distances, _ = cKDTree(target).query(source, k=1)
        return np.asarray(distances, dtype=np.float64)
    except Exception:
        chunks: list[np.ndarray] = []
        for start in range(0, len(source), 256):
            diff = source[start : start + 256, None, :] - target[None, :, :]
            chunks.append(np.min(np.linalg.norm(diff, axis=2), axis=1))
        return np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float64)


def pointcloud_mesh_proxy(
    mesh_obj: str | Path,
    point_cloud: np.ndarray,
    *,
    max_pc_points: int = 2048,
    max_surface_points: int = 2048,
    seed: int = 0,
) -> dict[str, float]:
    vertices, faces = load_mesh_obj(mesh_obj)
    pc = _downsample_points(np.asarray(point_cloud, dtype=np.float64), max_pc_points, seed)
    surface = sample_mesh_surface_points(vertices, faces, max_samples=max_surface_points, seed=seed)
    pc_to_mesh = _nearest_distances(pc, surface)
    mesh_to_pc = _nearest_distances(surface, pc)
    return {
        "pc_to_mesh_mean": float(np.mean(pc_to_mesh)) if len(pc_to_mesh) else float("inf"),
        "pc_to_mesh_p95": float(np.percentile(pc_to_mesh, 95)) if len(pc_to_mesh) else float("inf"),
        "mesh_to_pc_mean": float(np.mean(mesh_to_pc)) if len(mesh_to_pc) else float("inf"),
        "mesh_to_pc_p95": float(np.percentile(mesh_to_pc, 95)) if len(mesh_to_pc) else float("inf"),
        "proxy_chamfer": float(np.mean(pc_to_mesh) + np.mean(mesh_to_pc)) if len(pc_to_mesh) and len(mesh_to_pc) else float("inf"),
    }


def evaluate_mesh_pair(pred_obj: str | Path, gt_obj: str | Path) -> dict[str, float]:
    pred_vertices, pred_faces = load_mesh_obj(pred_obj)
    gt_vertices, gt_faces = load_mesh_obj(gt_obj)
    return {
        "vertex_chamfer": _vertex_chamfer(pred_vertices, gt_vertices),
        "V_Ratio": float(len(pred_vertices) / max(1, len(gt_vertices))),
        "F_Ratio": float(len(pred_faces) / max(1, len(gt_faces))),
    }


def read_name_list(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_mesh_directory(pred_dir: str | Path, gt_dir: str | Path, list_file: str | Path) -> dict[str, object]:
    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)
    names = read_name_list(list_file)
    rows = []
    missing_pred: list[str] = []
    missing_gt: list[str] = []
    for name in names:
        pred = pred_dir / f"{Path(name).stem}.obj"
        gt = gt_dir / f"{Path(name).stem}.obj"
        if not pred.exists():
            missing_pred.append(Path(name).stem)
            continue
        if not gt.exists():
            missing_gt.append(Path(name).stem)
            continue
        metrics = evaluate_mesh_pair(pred, gt)
        rows.append({"id": Path(name).stem, **metrics})

    metrics = {
        "vertex_chamfer": _safe_mean([float(row["vertex_chamfer"]) for row in rows]),
        "V_Ratio": _safe_mean([float(row["V_Ratio"]) for row in rows]),
        "F_Ratio": _safe_mean([float(row["F_Ratio"]) for row in rows]),
    }
    return {
        "num_samples": len(names),
        "num_evaluated": len(rows),
        "missing_pred": missing_pred,
        "missing_gt": missing_gt,
        "metrics": metrics,
        "rows": rows,
    }


def write_eval_json(path: str | Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
