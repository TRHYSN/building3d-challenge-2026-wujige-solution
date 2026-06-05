import csv
import json

from bwproject.prediction_counts import analyze_prediction_counts, write_prediction_count_reports


def test_prediction_counts_compare_pred_and_recursive_gt_objs(tmp_path):
    pred_dir = tmp_path / "pred"
    gt_dir = tmp_path / "gt"
    pred_dir.mkdir()
    nested_gt = gt_dir / "district_a"
    nested_gt.mkdir(parents=True)

    (pred_dir / "sample.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nl 1 2\nl 2 3\n",
        encoding="utf-8",
    )
    (nested_gt / "sample.obj").write_text(
        "v 0 0 0\nv 1 0 0\nl 1 2\n",
        encoding="utf-8",
    )

    summary = analyze_prediction_counts(pred_dir, gt_dir, ["sample"])

    assert len(summary.records) == 1
    record = summary.records[0]
    assert record.name == "sample"
    assert record.pred_vertex_count == 3
    assert record.pred_edge_count == 2
    assert record.gt_vertex_count == 2
    assert record.gt_edge_count == 1
    assert record.vertex_ratio == 1.5
    assert record.edge_ratio == 2.0
    assert summary.mean_vertex_ratio == 1.5
    assert summary.mean_edge_ratio == 2.0

    paths = write_prediction_count_reports(summary, tmp_path / "reports")
    rows = list(csv.DictReader(paths["counts_csv"].open("r", encoding="utf-8")))
    assert rows[0]["name"] == "sample"
    assert rows[0]["pred_gt_vertex_ratio"] == "1.5"
    assert rows[0]["pred_gt_edge_ratio"] == "2.0"

    summary_json = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert summary_json["num_samples"] == 1
    assert summary_json["mean_vertex_ratio"] == 1.5
    assert summary_json["mean_edge_ratio"] == 2.0
