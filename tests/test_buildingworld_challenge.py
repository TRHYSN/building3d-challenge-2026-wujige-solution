from __future__ import annotations

import json

from bwproject.buildingworld_challenge import (
    DEFAULT_CHALLENGE_XYZ_URL,
    download_challenge_xyz,
    prepare_challenge_test_dataset,
    scan_xyz_inputs,
)


def test_default_challenge_url_points_to_public_xyz_bucket():
    assert DEFAULT_CHALLENGE_XYZ_URL == "https://huggingface.co/buckets/BuildingWorld/challenge3_test_data/resolve/xyz.zip?download=true"


def test_scan_xyz_inputs_finds_nested_supported_point_clouds(tmp_path):
    (tmp_path / "xyz" / "nested").mkdir(parents=True)
    (tmp_path / "xyz" / "a.xyz").write_text("0 0 0\n", encoding="utf-8")
    (tmp_path / "xyz" / "nested" / "b.txt").write_text("1 1 1\n", encoding="utf-8")
    (tmp_path / "xyz" / "ignore.obj").write_text("v 0 0 0\n", encoding="utf-8")

    found = scan_xyz_inputs(tmp_path)

    assert sorted(found) == ["a", "b"]


def test_prepare_challenge_test_dataset_writes_rgb_meta_and_test_list(tmp_path):
    pc_root = tmp_path / "pc"
    pc_root.mkdir()
    (pc_root / "sample.xyz").write_text("0 0 0\n1 0 1\n0 1 2\n", encoding="utf-8")
    out = tmp_path / "processed"

    summary = prepare_challenge_test_dataset(pc_root, out, image_size=16)

    assert summary["num_ok"] == 1
    assert (out / "rgb" / "sample.jpg").exists()
    assert (out / "meta" / "sample.npz").exists()
    assert (out / "test_list.txt").read_text(encoding="utf-8") == "sample\n"
    assert json.loads((out / "prepare_summary.json").read_text(encoding="utf-8"))["num_failed"] == 0


def test_download_challenge_xyz_dry_run_does_not_create_file(tmp_path):
    out = tmp_path / "xyz.zip"

    report = download_challenge_xyz(out, dry_run=True)

    assert report["dry_run"] is True
    assert report["url"] == DEFAULT_CHALLENGE_XYZ_URL
    assert not out.exists()
