import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = PROJECT_ROOT / "scripts" / "eval_tokyo.py"


def _write_wireframe(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 1 0 0",
                "l 1 2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_eval_tokyo_finds_nested_gt_and_creates_out_json_parent(tmp_path):
    pred_dir = tmp_path / "pred"
    gt_dir = tmp_path / "gt"
    list_file = tmp_path / "test_list.txt"
    out_json = tmp_path / "nested" / "metrics" / "eval_metrics.json"

    _write_wireframe(pred_dir / "sample.obj")
    _write_wireframe(gt_dir / "district_a" / "sample.obj")
    list_file.write_text("sample\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(EVAL_SCRIPT),
            "--pred_dir",
            str(pred_dir),
            "--gt_dir",
            str(gt_dir),
            "--list_file",
            str(list_file),
            "--out_json",
            str(out_json),
        ],
        cwd=str(PROJECT_ROOT),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert out_json.exists()

    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    assert metrics["num_samples"] == 1
    assert metrics["missing_gt"] == 0
