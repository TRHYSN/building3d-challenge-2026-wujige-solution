from __future__ import annotations

import numpy as np


def select_corner_topk(
    corners: np.ndarray,
    scores: np.ndarray,
    max_corners: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select corner candidates by descending score with stable tie handling."""
    if max_corners < 0:
        raise ValueError(f"max_corners must be >= 0, got {max_corners}")
    corners = np.asarray(corners)
    scores = np.asarray(scores)
    if corners.shape[0] != scores.shape[0]:
        raise ValueError(f"corner count {corners.shape[0]} does not match score count {scores.shape[0]}")
    if corners.shape[0] <= max_corners:
        return corners.copy(), scores.copy()

    order = np.argsort(-scores, kind="stable")[:max_corners]
    return corners[order].copy(), scores[order].copy()

