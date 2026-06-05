from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .mesh_io import load_mesh_obj


def _fan_triangles(face: Sequence[int]) -> list[tuple[int, int, int]]:
    values = [int(index) for index in face]
    if len(values) < 3:
        return []
    return [(values[0], values[index], values[index + 1]) for index in range(1, len(values) - 1)]


def _triangle_area(vertices: np.ndarray, tri: tuple[int, int, int]) -> float:
    a, b, c = vertices[list(tri)]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a)))


def sanitize_mesh(
    vertices: np.ndarray,
    faces: Sequence[Sequence[int]],
    *,
    area_eps: float = 1e-10,
) -> tuple[np.ndarray, list[list[int]]]:
    vertices = np.asarray(vertices, dtype=np.float64)
    cleaned: list[list[int]] = []
    for face in faces:
        ids = [int(index) for index in face]
        if len(ids) < 3 or any(index < 0 or index >= len(vertices) for index in ids):
            continue
        for tri in _fan_triangles(ids):
            if _triangle_area(vertices, tri) > area_eps:
                cleaned.append([tri[0], tri[1], tri[2]])
    return vertices.copy(), cleaned


def _face_planarity_error(vertices: np.ndarray, face: Sequence[int]) -> float:
    ids = [int(index) for index in face]
    if len(ids) <= 3:
        return 0.0
    points = vertices[ids]
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    distances = np.abs((points - center) @ normal)
    return float(np.max(distances))


def mesh_quality_report(
    path: str | Path,
    *,
    min_vertices: int = 3,
    min_faces: int = 1,
    area_eps: float = 1e-10,
    planarity_eps: float = 1e-6,
) -> dict[str, object]:
    vertices, faces = load_mesh_obj(path)
    face_index_errors = 0
    zero_area_faces = 0
    non_planar_faces = 0

    finite_vertices = bool(vertices.size == 0 or np.isfinite(vertices).all())
    for face in faces:
        if any(index < 0 or index >= len(vertices) for index in face):
            face_index_errors += 1
            continue
        if _face_planarity_error(vertices, face) > planarity_eps:
            non_planar_faces += 1
        triangles = _fan_triangles(face)
        if not triangles or any(_triangle_area(vertices, tri) <= area_eps for tri in triangles):
            zero_area_faces += 1

    ok = (
        len(vertices) >= min_vertices
        and len(faces) >= min_faces
        and finite_vertices
        and face_index_errors == 0
        and zero_area_faces == 0
        and non_planar_faces == 0
    )
    return {
        "path": str(path),
        "ok": bool(ok),
        "num_vertices": int(len(vertices)),
        "num_faces": int(len(faces)),
        "finite_vertices": finite_vertices,
        "num_face_index_errors": int(face_index_errors),
        "num_zero_area_faces": int(zero_area_faces),
        "num_non_planar_faces": int(non_planar_faces),
    }
