from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WireframeRecord:
    stem: str
    path: Path
    status: str
    reason: str
    size_bytes: int


@dataclass(frozen=True)
class WireframeAnalysisSummary:
    records: list[WireframeRecord]
    reason_counts: dict[str, int]
    total_files: int
    valid_files: int
    invalid_files: int
    usable_stems: list[str]
    only_invalid_stems: list[str]


def classify_wireframe(path: Path) -> WireframeRecord:
    text = path.read_text(encoding="utf-8", errors="ignore")
    stripped = text.strip()
    size_bytes = path.stat().st_size
    if size_bytes == 0 or not stripped:
        return WireframeRecord(path.stem, path, "invalid", "empty_file", size_bytes)

    vertex_count = 0
    edge_count = 0
    for line in stripped.splitlines():
        if line.startswith("v "):
            vertex_count += 1
        elif line.startswith("l "):
            edge_count += 1

    if vertex_count == 0:
        return WireframeRecord(path.stem, path, "invalid", "no_vertices", size_bytes)
    if edge_count == 0:
        return WireframeRecord(path.stem, path, "invalid", "no_edges", size_bytes)
    return WireframeRecord(path.stem, path, "valid", "usable", size_bytes)


def analyze_wireframes(wireframe_dir: Path) -> WireframeAnalysisSummary:
    records = [classify_wireframe(path) for path in sorted(wireframe_dir.rglob("*.obj")) if path.is_file()]
    reason_counts = Counter(record.reason for record in records if record.status == "invalid")
    usable_stems = [record.stem for record in records if record.status == "valid"]
    only_invalid_stems = [record.stem for record in records if record.status == "invalid"]
    return WireframeAnalysisSummary(
        records=records,
        reason_counts=dict(sorted(reason_counts.items())),
        total_files=len(records),
        valid_files=sum(record.status == "valid" for record in records),
        invalid_files=sum(record.status == "invalid" for record in records),
        usable_stems=sorted(usable_stems),
        only_invalid_stems=sorted(only_invalid_stems),
    )


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_analysis_reports(summary: WireframeAnalysisSummary, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    reason_summary = _write_csv(
        output_dir / "reason_summary.csv",
        [{"reason": reason, "count": count} for reason, count in summary.reason_counts.items()],
        ["reason", "count"],
    )
    bucket_reason_summary = _write_csv(
        output_dir / "bucket_reason_summary.csv",
        [{"bucket": "invalid", "reason": reason, "count": count} for reason, count in summary.reason_counts.items()],
        ["bucket", "reason", "count"],
    )
    stem_summary = _write_csv(
        output_dir / "stem_summary.csv",
        [
            {
                "stem": record.stem,
                "status": record.status,
                "reason": record.reason,
                "path": str(record.path),
                "size_bytes": record.size_bytes,
            }
            for record in summary.records
        ],
        ["stem", "status", "reason", "path", "size_bytes"],
    )
    invalid_files = _write_csv(
        output_dir / "invalid_files.csv",
        [
            {"stem": record.stem, "reason": record.reason, "path": str(record.path), "size_bytes": record.size_bytes}
            for record in summary.records
            if record.status == "invalid"
        ],
        ["stem", "reason", "path", "size_bytes"],
    )
    usable_valid_files = _write_csv(
        output_dir / "usable_valid_files.csv",
        [{"stem": record.stem, "path": str(record.path), "size_bytes": record.size_bytes} for record in summary.records if record.status == "valid"],
        ["stem", "path", "size_bytes"],
    )
    stems_only_invalid = _write_csv(
        output_dir / "stems_only_invalid.csv",
        [{"stem": stem} for stem in summary.only_invalid_stems],
        ["stem"],
    )

    final_summary_path = output_dir / "final_summary.json"
    final_summary_path.write_text(
        json.dumps(
            {
                "total_files": summary.total_files,
                "valid_files": summary.valid_files,
                "invalid_files": summary.invalid_files,
                "reason_counts": summary.reason_counts,
                "usable_stems": summary.usable_stems,
                "only_invalid_stems": summary.only_invalid_stems,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "reason_summary_csv": reason_summary,
        "bucket_reason_summary_csv": bucket_reason_summary,
        "stem_summary_csv": stem_summary,
        "invalid_files_csv": invalid_files,
        "usable_valid_files_csv": usable_valid_files,
        "stems_only_invalid_csv": stems_only_invalid,
        "final_summary_json": final_summary_path,
    }
