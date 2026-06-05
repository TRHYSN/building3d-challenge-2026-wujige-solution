from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .mesh_io import load_wireframe_obj, save_mesh_obj
from .pointcloud_mesh import convex_hull_indices_xy


def boundary_order_from_vertices(vertices: np.ndarray) -> list[int]:
    if len(vertices) < 3:
        return []
    xy = vertices[:, :2]
    center = xy.mean(axis=0)
    angles = np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0])
    return [int(index) for index in np.argsort(angles)]


def boundary_edges_from_face(face: Sequence[int]) -> list[tuple[int, int]]:
    face_list = [int(index) for index in face]
    return list(zip(face_list, face_list[1:] + [face_list[0]]))


def _signed_area_xy(vertices: np.ndarray, face: Sequence[int]) -> float:
    if len(face) < 3:
        return 0.0
    xy = vertices[np.asarray(face, dtype=np.int64), :2]
    return float(0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def _triangle_area_3d(vertices: np.ndarray, face: Sequence[int]) -> float:
    a, b, c = vertices[np.asarray(face, dtype=np.int64)]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a)))


def _face_planarity_error(vertices: np.ndarray, face: Sequence[int]) -> float:
    ids = [int(index) for index in face]
    if len(ids) <= 3:
        return 0.0
    points = vertices[ids]
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    return float(np.max(np.abs((points - center) @ normal)))


def _triangulate_face(vertices: np.ndarray, face: Sequence[int], area_eps: float = 1e-10) -> list[list[int]]:
    values = [int(index) for index in face]
    if len(values) <= 3:
        return [values] if len(values) == 3 and _triangle_area_3d(vertices, values) > area_eps else []
    triangles: list[list[int]] = []
    for index in range(1, len(values) - 1):
        tri = [values[0], values[index], values[index + 1]]
        if _triangle_area_3d(vertices, tri) > area_eps:
            triangles.append(tri)
    return triangles


def _roof_face_to_mesh_faces(vertices: np.ndarray, face: Sequence[int], planarity_eps: float = 1e-6) -> list[list[int]]:
    values = [int(index) for index in face]
    if len(values) < 3:
        return []
    if _face_planarity_error(vertices, values) <= planarity_eps and _triangle_area_3d(vertices, values[:3]) > 1e-10:
        return [values]
    return _triangulate_face(vertices, values)


def _canonical_cycle(cycle: Sequence[int]) -> tuple[int, ...]:
    values = [int(index) for index in cycle]
    rotations = [tuple(values[i:] + values[:i]) for i in range(len(values))]
    reversed_values = list(reversed(values))
    rotations.extend(tuple(reversed_values[i:] + reversed_values[:i]) for i in range(len(reversed_values)))
    return min(rotations)


def graph_faces_from_edges(vertices: np.ndarray, edges: np.ndarray, area_eps: float = 1e-9) -> list[list[int]]:
    vertices = np.asarray(vertices, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(vertices) < 3 or len(edges) == 0:
        return []

    adjacency: dict[int, list[int]] = {index: [] for index in range(len(vertices))}
    for raw_a, raw_b in edges:
        a = int(raw_a)
        b = int(raw_b)
        if a == b or a < 0 or b < 0 or a >= len(vertices) or b >= len(vertices):
            continue
        if b not in adjacency[a]:
            adjacency[a].append(b)
        if a not in adjacency[b]:
            adjacency[b].append(a)

    for index, neighbors in adjacency.items():
        center = vertices[index, :2]
        neighbors.sort(key=lambda neighbor: np.arctan2(vertices[neighbor, 1] - center[1], vertices[neighbor, 0] - center[0]))

    visited: set[tuple[int, int]] = set()
    faces: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for start_u, neighbors in adjacency.items():
        for start_v in neighbors:
            directed = (start_u, start_v)
            if directed in visited:
                continue
            cycle: list[int] = []
            u, v = directed
            while (u, v) not in visited:
                visited.add((u, v))
                cycle.append(u)
                ordered = adjacency.get(v, [])
                if not ordered or u not in ordered:
                    break
                incoming_index = ordered.index(u)
                w = ordered[(incoming_index - 1) % len(ordered)]
                u, v = v, w
                if (u, v) == directed:
                    break
            if len(cycle) < 3:
                continue
            if len(set(cycle)) != len(cycle):
                continue
            area = _signed_area_xy(vertices, cycle)
            if area <= area_eps:
                continue
            key = _canonical_cycle(cycle)
            if key in seen:
                continue
            seen.add(key)
            faces.append([int(index) for index in cycle])
    return faces


def _boundary_edges_from_faces(faces: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    counts: dict[tuple[int, int], int] = {}
    oriented: dict[tuple[int, int], tuple[int, int]] = {}
    for face in faces:
        for a, b in boundary_edges_from_face(face):
            key = tuple(sorted((a, b)))
            counts[key] = counts.get(key, 0) + 1
            oriented.setdefault(key, (a, b))
    return [oriented[key] for key, count in counts.items() if count == 1]


def _collapse_duplicate_xy_vertices(
    vertices: np.ndarray,
    edges: np.ndarray,
    *,
    decimals: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    xy_to_index: dict[tuple[float, float], int] = {}
    source_to_collapsed: dict[int, int] = {}
    collapsed: list[np.ndarray] = []
    for source_index, vertex in enumerate(vertices):
        key = (float(np.round(vertex[0], decimals)), float(np.round(vertex[1], decimals)))
        existing = xy_to_index.get(key)
        if existing is None:
            xy_to_index[key] = len(collapsed)
            source_to_collapsed[source_index] = len(collapsed)
            collapsed.append(vertex.copy())
            continue
        source_to_collapsed[source_index] = existing
        if vertex[2] > collapsed[existing][2]:
            collapsed[existing] = vertex.copy()

    remapped_edges: list[tuple[int, int]] = []
    seen_edges: set[tuple[int, int]] = set()
    for raw_a, raw_b in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        a = source_to_collapsed[int(raw_a)]
        b = source_to_collapsed[int(raw_b)]
        if a == b:
            continue
        key = tuple(sorted((a, b)))
        if key in seen_edges:
            continue
        seen_edges.add(key)
        remapped_edges.append((a, b))

    return np.asarray(collapsed, dtype=np.float64), np.asarray(remapped_edges, dtype=np.int64).reshape(-1, 2)


def wireframe_to_lod2_mesh(
    vertices: np.ndarray,
    edges: np.ndarray,
    add_bottom: str = "auto",
    point_cloud: np.ndarray | None = None,
    ground_mode: str = "pc_p02",
) -> tuple[np.ndarray, list[list[int]]]:
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) < 3:
        return vertices.copy(), []

    vertices, edges = _collapse_duplicate_xy_vertices(vertices, edges)
    if len(vertices) < 3:
        return vertices.copy(), []

    roof_faces = graph_faces_from_edges(vertices, edges)
    if not roof_faces:
        roof_faces = [boundary_order_from_vertices(vertices)]
    faces: list[list[int]] = []
    for face in roof_faces:
        faces.extend(_roof_face_to_mesh_faces(vertices, face))
    if add_bottom in {"no", "false", "0"}:
        return vertices.copy(), faces

    if point_cloud is not None and ground_mode == "pc_p02":
        pc = np.asarray(point_cloud, dtype=np.float64)
        if pc.ndim != 2 or pc.shape[1] < 3 or len(pc) == 0:
            raise ValueError("point_cloud must have shape (N, >=3)")
        ground_z = float(np.percentile(pc[:, 2], 2))
    elif ground_mode in {"pred_min", "min"}:
        ground_z = float(np.min(vertices[:, 2]))
    else:
        ground_z = float(np.percentile(vertices[:, 2], 2))
    bottom_vertices = vertices.copy()
    bottom_vertices[:, 2] = ground_z
    mesh_vertices = np.vstack([vertices, bottom_vertices])
    offset = len(vertices)

    footprint = convex_hull_indices_xy(vertices)
    for a, b in zip(footprint, footprint[1:] + footprint[:1]):
        faces.append([a, b, b + offset, a + offset])
    faces.append([index + offset for index in reversed(footprint)])
    return mesh_vertices, faces


def convert_wireframe_file(
    in_obj: str | Path,
    out_obj: str | Path,
    add_bottom: str = "auto",
    point_cloud: np.ndarray | None = None,
    ground_mode: str = "pc_p02",
) -> dict[str, object]:
    vertices, edges = load_wireframe_obj(in_obj)
    mesh_vertices, faces = wireframe_to_lod2_mesh(
        vertices,
        edges,
        add_bottom=add_bottom,
        point_cloud=point_cloud,
        ground_mode=ground_mode,
    )
    save_mesh_obj(out_obj, mesh_vertices, faces)
    return {
        "input": str(in_obj),
        "output": str(out_obj),
        "num_vertices": int(len(mesh_vertices)),
        "num_faces": int(len(faces)),
    }
