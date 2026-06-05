from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ObjCounts:
    path: Path
    vertex_count: int
    edge_count: int


@dataclass(frozen=True)
class PredictionCountRecord:
    name: str
    pred_path: Path
    gt_path: Path
    pred_vertex_count: int
    pred_edge_count: int
    gt_vertex_count: int
    gt_edge_count: int
    vertex_ratio: float | None
    edge_ratio: float | None


@dataclass(frozen=True)
class PredictionCountSummary:
    records: list[PredictionCountRecord]
    num_samples: int
    mean_pred_vertices: float
    mean_pred_edges: float
    mean_gt_vertices: float
    mean_gt_edges: float
    mean_vertex_ratio: float | None
    mean_edge_ratio: float | None


def load_name_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def scan_obj_files(root: Path) -> dict[str, Path]:
    return {path.stem: path for path in sorted(root.rglob("*.obj")) if path.is_file()}


def resolve_obj_path(root: Path, name: str, index: dict[str, Path] | None = None) -> Path:
    direct = root / f"{name}.obj"
    if direct.exists():
        return direct
    if index is not None and name in index:
        return index[name]
    return direct


def count_obj(path: Path) -> ObjCounts:
    vertex_count = 0
    edge_count = 0
    if not path.exists():
        return ObjCounts(path=path, vertex_count=0, edge_count=0)
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("v "):
            vertex_count += 1
        elif line.startswith("l "):
            edge_count += 1
    return ObjCounts(path=path, vertex_count=vertex_count, edge_count=edge_count)


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _mean_count(values: list[int]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def analyze_prediction_counts(pred_dir: Path, gt_dir: Path, names: list[str]) -> PredictionCountSummary:
    gt_index = scan_obj_files(gt_dir)
    records = []
    for name in names:
        pred_counts = count_obj(pred_dir / f"{name}.obj")
        gt_counts = count_obj(resolve_obj_path(gt_dir, name, gt_index))
        records.append(
            PredictionCountRecord(
                name=name,
                pred_path=pred_counts.path,
                gt_path=gt_counts.path,
                pred_vertex_count=pred_counts.vertex_count,
                pred_edge_count=pred_counts.edge_count,
                gt_vertex_count=gt_counts.vertex_count,
                gt_edge_count=gt_counts.edge_count,
                vertex_ratio=_ratio(pred_counts.vertex_count, gt_counts.vertex_count),
                edge_ratio=_ratio(pred_counts.edge_count, gt_counts.edge_count),
            )
        )

    vertex_ratios = [record.vertex_ratio for record in records if record.vertex_ratio is not None]
    edge_ratios = [record.edge_ratio for record in records if record.edge_ratio is not None]
    return PredictionCountSummary(
        records=records,
        num_samples=len(records),
        mean_pred_vertices=_mean_count([record.pred_vertex_count for record in records]),
        mean_pred_edges=_mean_count([record.pred_edge_count for record in records]),
        mean_gt_vertices=_mean_count([record.gt_vertex_count for record in records]),
        mean_gt_edges=_mean_count([record.gt_edge_count for record in records]),
        mean_vertex_ratio=_mean(vertex_ratios),
        mean_edge_ratio=_mean(edge_ratios),
    )


def _format_ratio(value: float | None) -> str:
    return "" if value is None else str(value)


def write_prediction_count_reports(summary: PredictionCountSummary, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts_csv = output_dir / "prediction_counts.csv"
    with counts_csv.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "name",
            "pred_path",
            "gt_path",
            "pred_vertices",
            "pred_edges",
            "gt_vertices",
            "gt_edges",
            "pred_gt_vertex_ratio",
            "pred_gt_edge_ratio",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in summary.records:
            writer.writerow(
                {
                    "name": record.name,
                    "pred_path": str(record.pred_path),
                    "gt_path": str(record.gt_path),
                    "pred_vertices": record.pred_vertex_count,
                    "pred_edges": record.pred_edge_count,
                    "gt_vertices": record.gt_vertex_count,
                    "gt_edges": record.gt_edge_count,
                    "pred_gt_vertex_ratio": _format_ratio(record.vertex_ratio),
                    "pred_gt_edge_ratio": _format_ratio(record.edge_ratio),
                }
            )

    summary_json = output_dir / "prediction_count_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "num_samples": summary.num_samples,
                "mean_pred_vertices": summary.mean_pred_vertices,
                "mean_pred_edges": summary.mean_pred_edges,
                "mean_gt_vertices": summary.mean_gt_vertices,
                "mean_gt_edges": summary.mean_gt_edges,
                "mean_vertex_ratio": summary.mean_vertex_ratio,
                "mean_edge_ratio": summary.mean_edge_ratio,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"counts_csv": counts_csv, "summary_json": summary_json}
