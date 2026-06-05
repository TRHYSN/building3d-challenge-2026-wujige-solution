from __future__ import annotations

import numpy as np


def _normalized_edge_set(edges: np.ndarray) -> set[tuple[int, int]]:
    edge_array = np.asarray(edges, dtype=np.int64)
    if edge_array.size == 0:
        return set()
    if edge_array.ndim != 2 or edge_array.shape[1] != 2:
        raise ValueError(f"edges must have shape (N, 2), got {edge_array.shape}")
    normalized = np.sort(edge_array, axis=1)
    return {tuple(map(int, edge)) for edge in normalized}


def candidate_edge_recall(candidate_edges: np.ndarray, gt_edges: np.ndarray) -> dict[str, float | int]:
    """Measure how many undirected GT edges survive candidate filtering."""
    gt_set = _normalized_edge_set(gt_edges)
    candidate_set = _normalized_edge_set(candidate_edges)
    matched = len(gt_set.intersection(candidate_set))
    total = len(gt_set)
    recall = (matched / total) if total else 1.0
    return {"matched": matched, "total": total, "recall": recall}

