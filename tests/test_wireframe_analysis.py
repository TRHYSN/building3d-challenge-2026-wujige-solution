import csv
import json
from pathlib import Path

from bwproject.wireframe_analysis import analyze_wireframes, write_analysis_reports


def test_wireframe_analysis_flags_empty_and_valid_objs(tmp_path):
    wireframe_dir = tmp_path / "wireframes"
    wireframe_dir.mkdir()
    (wireframe_dir / "valid.obj").write_text("v 0 0 0\nv 1 0 0\nl 1 2\n", encoding="utf-8")
    (wireframe_dir / "empty.obj").write_text("", encoding="utf-8")

    summary = analyze_wireframes(wireframe_dir)
    report_dir = tmp_path / "reports"
    paths = write_analysis_reports(summary, report_dir)

    assert summary.total_files == 2
    assert summary.valid_files == 1
    assert summary.invalid_files == 1
    assert summary.reason_counts["empty_file"] == 1
    assert summary.usable_stems == ["valid"]
    assert summary.only_invalid_stems == ["empty"]

    final_summary = json.loads(paths["final_summary_json"].read_text(encoding="utf-8"))
    assert final_summary["invalid_files"] == 1
    assert final_summary["reason_counts"]["empty_file"] == 1

    invalid_rows = list(csv.DictReader(paths["invalid_files_csv"].open("r", encoding="utf-8")))
    usable_rows = list(csv.DictReader(paths["usable_valid_files_csv"].open("r", encoding="utf-8")))
    assert invalid_rows[0]["stem"] == "empty"
    assert usable_rows[0]["stem"] == "valid"
