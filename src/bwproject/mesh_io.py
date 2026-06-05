from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _obj_index(token: str) -> int:
    return int(token.split("/")[0]) - 1


def load_wireframe_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    vertices: list[list[float]] = []
    edges: set[tuple[int, int]] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0].lower()
        if tag == "v":
            if len(parts) < 4:
                raise ValueError(f"bad vertex line {line_no} in {path}")
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag == "l":
            ids = [_obj_index(token) for token in parts[1:]]
            for a, b in zip(ids[:-1], ids[1:]):
                if a != b:
                    edges.add(tuple(sorted((a, b))))
        elif tag == "f":
            ids = [_obj_index(token) for token in parts[1:]]
            if len(ids) >= 3:
                for a, b in zip(ids, ids[1:] + [ids[0]]):
                    if a != b:
                        edges.add(tuple(sorted((a, b))))
    vertices_np = np.asarray(vertices, dtype=np.float64)
    edges_np = np.asarray(sorted(edges), dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64)
    if len(vertices_np) == 0:
        raise ValueError(f"wireframe has no vertices: {path}")
    if len(edges_np) and (edges_np.min() < 0 or edges_np.max() >= len(vertices_np)):
        raise ValueError(f"wireframe edge index out of range: {path}")
    return vertices_np, edges_np.reshape(-1, 2)


def save_mesh_obj(path: str | Path, vertices: np.ndarray, faces: Sequence[Sequence[int]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for x, y, z in np.asarray(vertices, dtype=np.float64):
            handle.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")
        for face in faces:
            if len(face) < 3:
                continue
            ids = " ".join(str(int(index) + 1) for index in face)
            handle.write(f"f {ids}\n")


def load_mesh_obj(path: str | Path) -> tuple[np.ndarray, list[list[int]]]:
    path = Path(path)
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        tag = parts[0].lower()
        if tag == "v" and len(parts) >= 4:
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag == "f" and len(parts) >= 4:
            faces.append([_obj_index(token) for token in parts[1:]])
    return np.asarray(vertices, dtype=np.float64), faces
