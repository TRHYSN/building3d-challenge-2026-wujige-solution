from __future__ import annotations

from pathlib import Path

import numpy as np

from .mesh_io import save_mesh_obj


def _cross(origin: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0]))


def convex_hull_indices_xy(points_xyz: np.ndarray) -> list[int]:
    points = np.asarray(points_xyz, dtype=np.float64)
    if len(points) < 3:
        return list(range(len(points)))

    order = sorted(range(len(points)), key=lambda index: (points[index, 0], points[index, 1], -points[index, 2]))
    unique: list[int] = []
    seen: set[tuple[float, float]] = set()
    for index in order:
        key = (float(points[index, 0]), float(points[index, 1]))
        if key not in seen:
            seen.add(key)
            unique.append(index)
    if len(unique) < 3:
        return unique

    lower: list[int] = []
    for index in unique:
        while len(lower) >= 2 and _cross(points[lower[-2]], points[lower[-1]], points[index]) <= 0:
            lower.pop()
        lower.append(index)

    upper: list[int] = []
    for index in reversed(unique):
        while len(upper) >= 2 and _cross(points[upper[-2]], points[upper[-1]], points[index]) <= 0:
            upper.pop()
        upper.append(index)

    return lower[:-1] + upper[:-1]


def _bbox_roof(points: np.ndarray) -> np.ndarray:
    x_min, y_min = np.min(points[:, :2], axis=0)
    x_max, y_max = np.max(points[:, :2], axis=0)
    x_span = float(x_max - x_min)
    y_span = float(y_max - y_min)
    fallback_span = max(x_span, y_span, 1.0)
    if x_span <= 1e-9:
        center = float((x_min + x_max) * 0.5)
        x_min = center - 0.5 * fallback_span
        x_max = center + 0.5 * fallback_span
    if y_span <= 1e-9:
        center = float((y_min + y_max) * 0.5)
        y_min = center - 0.5 * fallback_span
        y_max = center + 0.5 * fallback_span
    z_top = float(np.max(points[:, 2]))
    return np.asarray(
        [
            [x_min, y_min, z_top],
            [x_max, y_min, z_top],
            [x_max, y_max, z_top],
            [x_min, y_max, z_top],
        ],
        dtype=np.float64,
    )


def _tin_roof_faces(num_vertices: int) -> list[list[int]]:
    if num_vertices < 3:
        return []
    center = num_vertices - 1
    return [[index, (index + 1) % (num_vertices - 1), center] for index in range(num_vertices - 1)]


def _top_xy_points(points: np.ndarray, decimals: int = 3, max_points: int = 256) -> np.ndarray:
    best: dict[tuple[float, float], np.ndarray] = {}
    for point in np.asarray(points, dtype=np.float64)[:, :3]:
        key = (float(np.round(point[0], decimals)), float(np.round(point[1], decimals)))
        if key not in best or point[2] > best[key][2]:
            best[key] = point.copy()
    roof = np.asarray(list(best.values()), dtype=np.float64)
    if len(roof) <= max_points:
        return roof
    order = np.argsort(roof[:, 2])
    keep = np.sort(order[-max_points:])
    return roof[keep]


def _delaunay_triangles_xy(points: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import Delaunay

        return np.asarray(Delaunay(points[:, :2]).simplices, dtype=np.int64)
    except Exception:
        hull = convex_hull_indices_xy(points)
        if len(hull) < 3:
            return np.zeros((0, 3), dtype=np.int64)
        return np.asarray([[hull[0], hull[index], hull[index + 1]] for index in range(1, len(hull) - 1)], dtype=np.int64)


def _concave_tin_mesh(points: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    roof_vertices = _top_xy_points(points)
    if len(roof_vertices) < 3:
        roof_vertices = _bbox_roof(points[:, :3])
    triangles = _delaunay_triangles_xy(roof_vertices)
    if len(triangles) == 0:
        roof_vertices = _bbox_roof(points[:, :3])
        triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    xy = roof_vertices[:, :2]
    tri_xy = xy[triangles]
    lengths = np.stack(
        [
            np.linalg.norm(tri_xy[:, 0] - tri_xy[:, 1], axis=1),
            np.linalg.norm(tri_xy[:, 1] - tri_xy[:, 2], axis=1),
            np.linalg.norm(tri_xy[:, 2] - tri_xy[:, 0], axis=1),
        ],
        axis=1,
    )
    max_lengths = np.max(lengths, axis=1)
    threshold = float(np.percentile(max_lengths, 85)) if len(max_lengths) else 0.0
    keep = max_lengths <= max(threshold, 1e-9)
    triangles = triangles[keep] if np.any(keep) else triangles

    ground_z = float(np.percentile(points[:, 2], 2))
    bottom_vertices = roof_vertices.copy()
    bottom_vertices[:, 2] = ground_z
    vertices = np.vstack([roof_vertices, bottom_vertices])
    offset = len(roof_vertices)

    faces: list[list[int]] = [[int(a), int(b), int(c)] for a, b, c in triangles]
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in triangles:
        for u, v in [(int(a), int(b)), (int(b), int(c)), (int(c), int(a))]:
            key = tuple(sorted((u, v)))
            edge_counts[key] = edge_counts.get(key, 0) + 1
    for a, b in [edge for edge, count in edge_counts.items() if count == 1]:
        faces.append([a, b, b + offset, a + offset])
    faces.extend([[int(c) + offset, int(b) + offset, int(a) + offset] for a, b, c in triangles])
    return vertices, faces


def pointcloud_to_lod2_mesh(points_xyz: np.ndarray, strategy: str = "convex_hull") -> tuple[np.ndarray, list[list[int]]]:
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("point cloud must have shape (N, >=3)")
    if len(points) == 0:
        raise ValueError("point cloud is empty")

    if strategy == "concave_tin":
        return _concave_tin_mesh(points[:, :3])

    hull = convex_hull_indices_xy(points[:, :3])
    if len(hull) >= 3:
        roof_vertices = points[hull, :3].copy()
    else:
        roof_vertices = _bbox_roof(points[:, :3])

    if strategy not in {"convex_hull", "tin", "concave_tin"}:
        raise ValueError(f"unknown pointcloud mesh strategy: {strategy}")
    if strategy == "tin" and len(hull) >= 3:
        center_xy = roof_vertices[:, :2].mean(axis=0)
        nearest = int(np.argmin(np.linalg.norm(points[:, :2] - center_xy, axis=1)))
        center_vertex = points[nearest, :3].copy()
        if nearest in hull:
            center_vertex[:2] = center_xy
            center_vertex[2] = float(np.max(points[:, 2]))
        roof_vertices = np.vstack([roof_vertices, center_vertex])

    ground_z = float(np.percentile(points[:, 2], 2))
    bottom_vertices = roof_vertices.copy()
    bottom_vertices[:, 2] = ground_z
    vertices = np.vstack([roof_vertices, bottom_vertices])
    offset = len(roof_vertices)

    outer_face = list(range(len(roof_vertices) - 1 if strategy == "tin" and len(roof_vertices) > 3 else len(roof_vertices)))
    faces: list[list[int]] = _tin_roof_faces(len(roof_vertices)) if strategy == "tin" and len(roof_vertices) > 3 else [outer_face]
    for a, b in zip(outer_face, outer_face[1:] + [outer_face[0]]):
        faces.append([a, b, b + offset, a + offset])
    faces.append([index + offset for index in reversed(outer_face)])
    return vertices, faces


def write_pointcloud_fallback_mesh(points_xyz: np.ndarray, out_obj: str | Path, strategy: str = "convex_hull") -> dict[str, object]:
    vertices, faces = pointcloud_to_lod2_mesh(points_xyz, strategy=strategy)
    save_mesh_obj(out_obj, vertices, faces)
    return {
        "output": str(out_obj),
        "strategy": strategy,
        "num_vertices": int(len(vertices)),
        "num_faces": int(len(faces)),
    }
