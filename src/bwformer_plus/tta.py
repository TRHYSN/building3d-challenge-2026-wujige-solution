from __future__ import annotations

import numpy as np


def transform_xy(xy: np.ndarray, image_size: int, rotation: int = 0, flip_x: bool = False) -> np.ndarray:
    pts = np.asarray(xy, dtype=np.float64).copy()
    maxv = image_size - 1
    if flip_x:
        pts[:, 0] = maxv - pts[:, 0]

    rot = rotation % 360
    x = pts[:, 0].copy()
    y = pts[:, 1].copy()
    if rot == 0:
        return pts
    if rot == 90:
        pts[:, 0], pts[:, 1] = maxv - y, x
    elif rot == 180:
        pts[:, 0], pts[:, 1] = maxv - x, maxv - y
    elif rot == 270:
        pts[:, 0], pts[:, 1] = y, maxv - x
    else:
        raise ValueError("rotation must be one of 0, 90, 180, 270")
    return pts


def inverse_transform_xy(xy: np.ndarray, image_size: int, rotation: int = 0, flip_x: bool = False) -> np.ndarray:
    pts = transform_xy(xy, image_size=image_size, rotation=(-rotation) % 360, flip_x=False)
    if flip_x:
        pts[:, 0] = (image_size - 1) - pts[:, 0]
    return pts
