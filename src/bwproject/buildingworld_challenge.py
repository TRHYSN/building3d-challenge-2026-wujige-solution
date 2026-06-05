from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocess import build_height_map, load_point_cloud, scan_point_clouds, write_name_list

DEFAULT_CHALLENGE_XYZ_URL = "https://huggingface.co/buckets/BuildingWorld/challenge3_test_data/resolve/xyz.zip?download=true"


def scan_xyz_inputs(root: str | Path) -> dict[str, Path]:
    return scan_point_clouds(Path(root))


def _normalize_points_for_inference(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    centroid = np.mean(points_xyz[:, :3], axis=0)
    centered = points_xyz[:, :3] - centroid
    max_distance = float(np.max(np.linalg.norm(centered, axis=1))) if len(centered) else 1.0
    if not np.isfinite(max_distance) or max_distance <= 0:
        max_distance = 1.0
    points_norm = (centered / max_distance + 1.0) * 127.5
    return np.clip(points_norm, 0, 255), centroid, max_distance


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_challenge_test_dataset(
    pc_root: str | Path,
    output_dir: str | Path,
    image_size: int = 256,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, object]:
    pc_root = Path(pc_root).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and force:
        shutil.rmtree(output_dir)

    rgb_dir = output_dir / "rgb"
    meta_dir = output_dir / "meta"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    point_clouds = scan_xyz_inputs(pc_root)
    names = sorted(point_clouds)
    if limit is not None:
        names = names[:limit]
    ok: list[str] = []
    failed: list[dict[str, str]] = []
    for name in names:
        try:
            points = load_point_cloud(point_clouds[name])
            points_norm, centroid, max_distance = _normalize_points_for_inference(points)
            image = build_height_map(points_norm, image_size=image_size)
            Image.fromarray(image).save(rgb_dir / f"{name}.jpg", quality=95)
            np.savez(
                meta_dir / f"{name}.npz",
                centroid=centroid.astype(np.float64),
                max_distance=np.asarray([max_distance], dtype=np.float64),
                source_point_cloud=str(point_clouds[name]),
            )
            ok.append(name)
        except Exception as exc:
            failed.append({"stem": name, "path": str(point_clouds[name]), "error": str(exc)})

    write_name_list(output_dir / "test_list.txt", ok)
    write_name_list(output_dir / "all_list.txt", ok)
    summary = {
        "pc_root": str(pc_root),
        "output_dir": str(output_dir),
        "image_size": image_size,
        "num_inputs": len(names),
        "num_ok": len(ok),
        "num_failed": len(failed),
        "failed": failed[:1000],
    }
    _write_json(output_dir / "prepare_summary.json", summary)
    return summary


def download_challenge_xyz(
    output_path: str | Path,
    url: str = DEFAULT_CHALLENGE_XYZ_URL,
    dry_run: bool = False,
) -> dict[str, object]:
    output_path = Path(output_path)
    if dry_run:
        return {"url": url, "output_path": str(output_path), "dry_run": True}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, output_path.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    return {
        "url": url,
        "output_path": str(output_path),
        "dry_run": False,
        "bytes": output_path.stat().st_size,
    }
