from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterable

from .mesh_io import load_mesh_obj
from .mesh_quality import mesh_quality_report


def normalize_ids(names: Iterable[str] | None) -> list[str]:
    if names is None:
        return []
    return sorted({Path(name.strip()).stem for name in names if name.strip()})


def read_id_file(path: str | Path | None) -> list[str]:
    if path is None:
        return []
    return normalize_ids(Path(path).read_text(encoding="utf-8").splitlines())


def validate_mesh_obj(path: str | Path, min_vertices: int = 3, min_faces: int = 1, strict: bool = False) -> dict[str, object]:
    if strict:
        return mesh_quality_report(path, min_vertices=min_vertices, min_faces=min_faces)
    vertices, faces = load_mesh_obj(path)
    ok = len(vertices) >= min_vertices and len(faces) >= min_faces
    return {
        "path": str(path),
        "ok": bool(ok),
        "num_vertices": int(len(vertices)),
        "num_faces": int(len(faces)),
    }


def scan_mesh_predictions(pred_dir: str | Path) -> dict[str, Path]:
    root = Path(pred_dir)
    return {path.stem: path for path in sorted(root.rglob("*.obj")) if path.is_file()}


def create_submission_zip(
    pred_dir: str | Path,
    out_zip: str | Path,
    required_ids: Iterable[str] | None = None,
    layout: str = "flat",
) -> dict[str, object]:
    if layout not in {"flat", "folder"}:
        raise ValueError(f"layout must be flat or folder, got {layout!r}")
    predictions = scan_mesh_predictions(pred_dir)
    if not predictions:
        raise ValueError(f"no .obj mesh predictions found in {pred_dir}")

    ids = normalize_ids(required_ids) or sorted(predictions)
    missing = [sample_id for sample_id in ids if sample_id not in predictions]
    if missing:
        raise ValueError(f"missing required mesh predictions: {', '.join(missing[:10])}")

    invalid = [validate_mesh_obj(predictions[sample_id]) for sample_id in ids]
    invalid = [row for row in invalid if not row["ok"]]
    if invalid:
        bad = ", ".join(Path(str(row["path"])).name for row in invalid[:10])
        raise ValueError(f"invalid mesh OBJ predictions: {bad}")

    pred_root = Path(pred_dir)
    out_path = Path(out_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for sample_id in ids:
            path = predictions[sample_id]
            arcname = path.name if layout == "flat" else str(Path(pred_root.name) / path.name)
            archive.write(path, arcname=arcname)
            files.append({"id": sample_id, "path": str(path), "arcname": arcname})

    report = validate_submission_zip(out_path, required_ids=ids)
    report.update({"zip": str(out_path), "layout": layout, "num_files": len(files), "files": files})
    return report


def validate_submission_zip(
    zip_path: str | Path,
    required_ids: Iterable[str] | None = None,
) -> dict[str, object]:
    required = normalize_ids(required_ids)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    obj_entries = [name for name in names if name.lower().endswith(".obj")]
    non_obj_entries = [name for name in names if not name.lower().endswith(".obj")]
    nested_paths = [name for name in obj_entries if Path(name).name != name]
    ids = normalize_ids(Path(name).stem for name in obj_entries)
    missing = [sample_id for sample_id in required if sample_id not in ids]
    extra = [sample_id for sample_id in ids if required and sample_id not in required]
    ok = not non_obj_entries and not nested_paths and not missing
    return {
        "ok": bool(ok),
        "num_entries": len(names),
        "num_obj": len(obj_entries),
        "non_obj_entries": non_obj_entries,
        "nested_paths": nested_paths,
        "missing_ids": missing,
        "extra_ids": extra,
    }


def write_json(path: str | Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
