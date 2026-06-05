from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


DEFAULT_CHANNELS = ("z_max", "z_min", "z_mean", "z_std", "log_density", "valid_mask")


@dataclass
class RasterMeta:
    centroid: np.ndarray
    scale: float
    image_size: int
    channels: list[str]


def normalize_points_to_image_cube(points: np.ndarray, image_size: int = 256) -> tuple[np.ndarray, RasterMeta]:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"expected Nx3+ points, got shape {pts.shape}")
    xyz = pts[:, :3].copy()
    centroid = xyz.mean(axis=0)
    xyz -= centroid
    scale = float(np.linalg.norm(xyz, axis=1).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("point cloud scale is zero or invalid")
    xyz = (xyz / scale + 1.0) * ((image_size - 1) / 2.0)
    return xyz, RasterMeta(centroid=centroid, scale=scale, image_size=image_size, channels=[])


def _safe_norm(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    if not valid.any():
        return out
    valid_values = values[valid]
    lo = np.nanpercentile(valid_values, 1)
    hi = np.nanpercentile(valid_values, 99)
    if hi <= lo:
        hi = lo + 1.0
    out[valid] = np.clip((values[valid] - lo) / (hi - lo), 0.0, 1.0)
    return out


def rasterize_xyz(
    points: np.ndarray,
    image_size: int = 256,
    channels: Sequence[str] = DEFAULT_CHANNELS,
    normalize: bool = True,
) -> tuple[np.ndarray, RasterMeta]:
    pts = np.asarray(points, dtype=np.float64)
    if normalize:
        pts, meta = normalize_points_to_image_cube(pts, image_size=image_size)
    else:
        meta = RasterMeta(centroid=np.zeros(3), scale=1.0, image_size=image_size, channels=[])

    xy = np.floor(pts[:, :2]).astype(np.int64)
    keep = (xy[:, 0] >= 0) & (xy[:, 0] < image_size) & (xy[:, 1] >= 0) & (xy[:, 1] < image_size)
    xy = xy[keep]
    z = pts[keep, 2]
    if z.size == 0:
        raise ValueError("no points fall inside the raster")

    count = np.zeros((image_size, image_size), dtype=np.float64)
    z_sum = np.zeros_like(count)
    z_sq_sum = np.zeros_like(count)
    z_min = np.full_like(count, np.inf)
    z_max = np.full_like(count, -np.inf)

    xs, ys = xy[:, 0], xy[:, 1]
    np.add.at(count, (ys, xs), 1.0)
    np.add.at(z_sum, (ys, xs), z)
    np.add.at(z_sq_sum, (ys, xs), z * z)
    np.minimum.at(z_min, (ys, xs), z)
    np.maximum.at(z_max, (ys, xs), z)

    valid = count > 0
    z_mean = np.zeros_like(count)
    z_mean[valid] = z_sum[valid] / count[valid]
    z_var = np.zeros_like(count)
    z_var[valid] = np.maximum(z_sq_sum[valid] / count[valid] - z_mean[valid] ** 2, 0.0)
    z_std = np.sqrt(z_var)
    z_min[~valid] = 0.0
    z_max[~valid] = 0.0
    z_range = z_max - z_min

    maps = {
        "z_max": _safe_norm(z_max, valid),
        "z_min": _safe_norm(z_min, valid),
        "z_mean": _safe_norm(z_mean, valid),
        "z_std": _safe_norm(z_std, valid),
        "z_range": _safe_norm(z_range, valid),
        "density": _safe_norm(count, valid),
        "log_density": _safe_norm(np.log1p(count), valid),
        "valid_mask": valid.astype(np.float32),
    }
    missing = [channel for channel in channels if channel not in maps]
    if missing:
        raise ValueError(f"unsupported channels: {missing}")
    raster = np.stack([maps[channel] for channel in channels], axis=-1).astype(np.float32)
    meta.channels = list(channels)
    return raster, meta


def load_xyz(path: str | Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.shape[1] < 3:
        raise ValueError(f"{path} has <3 columns")
    return points[:, :3]

