import json
from pathlib import Path

import numpy as np

from bwproject.preprocess import PrepareOptions, prepare_dataset, reproject_dataset_from_meta


def test_prepare_dataset_writes_expected_outputs(tmp_path):
    xyz_dir = tmp_path / "xyz"
    wireframe_dir = tmp_path / "wireframes"
    output_dir = tmp_path / "processed"
    xyz_dir.mkdir()
    wireframe_dir.mkdir()

    np.savetxt(
        xyz_dir / "house.xyz",
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 1.0],
                [1.0, 1.0, 1.5],
            ],
            dtype=np.float64,
        ),
        fmt="%.4f",
    )
    (wireframe_dir / "house.obj").write_text(
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "l 1 2\n"
        "l 1 3\n",
        encoding="utf-8",
    )

    summary = prepare_dataset(
        PrepareOptions(
            xyz_dir=xyz_dir,
            wireframe_dir=wireframe_dir,
            output_dir=output_dir,
            shot=10,
            seed=7,
            image_size=32,
            force=False,
        )
    )

    assert summary["num_all"] == 1
    assert (output_dir / "rgb" / "house.jpg").exists()
    assert (output_dir / "annot" / "house.npy").exists()
    assert (output_dir / "meta" / "house.npz").exists()
    assert (output_dir / "train_list.txt").read_text(encoding="utf-8").strip() == "house"
    assert (output_dir / "all_list.txt").read_text(encoding="utf-8").strip() == "house"

    meta = np.load(output_dir / "meta" / "house.npz")
    assert meta["centroid"].shape == (3,)

    saved_summary = json.loads((output_dir / "prepare_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["image_size"] == 32


def test_prepare_dataset_can_write_raster6_rgb_projection(tmp_path):
    xyz_dir = tmp_path / "xyz"
    wireframe_dir = tmp_path / "wireframes"
    output_dir = tmp_path / "processed"
    xyz_dir.mkdir()
    wireframe_dir.mkdir()

    np.savetxt(
        xyz_dir / "house.xyz",
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 1.0],
                [1.0, 1.0, 1.5],
                [1.0, 1.0, 1.7],
            ],
            dtype=np.float64,
        ),
        fmt="%.4f",
    )
    (wireframe_dir / "house.obj").write_text(
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 1 0\n"
        "l 1 2\n"
        "l 1 3\n",
        encoding="utf-8",
    )

    summary = prepare_dataset(
        PrepareOptions(
            xyz_dir=xyz_dir,
            wireframe_dir=wireframe_dir,
            output_dir=output_dir,
            shot=10,
            seed=7,
            image_size=32,
            force=False,
            raster_mode="raster6_rgb",
        )
    )

    assert summary["raster_mode"] == "raster6_rgb"
    assert (output_dir / "raster6" / "house.npy").exists()
    raster = np.load(output_dir / "raster6" / "house.npy")
    assert raster.shape == (32, 32, 6)


def test_reproject_dataset_from_meta_preserves_existing_stems(tmp_path):
    source = tmp_path / "source_processed"
    output = tmp_path / "raster6_processed"
    xyz = tmp_path / "house.xyz"
    wireframe = tmp_path / "house.obj"
    (source / "annot").mkdir(parents=True)
    (source / "meta").mkdir(parents=True)
    (source / "rgb").mkdir(parents=True)

    np.savetxt(xyz, np.asarray([[0, 0, 0], [1, 0, 1], [0, 1, 2], [1, 1, 3]], dtype=np.float64))
    wireframe.write_text("v 0 0 0\nv 1 0 0\nl 1 2\n", encoding="utf-8")
    np.save(source / "annot" / "city__house.npy", {(0.0, 0.0, 0.0): [np.asarray([1.0, 0.0, 0.0])]}, allow_pickle=True)
    np.savez(
        source / "meta" / "city__house.npz",
        source_point_cloud=str(xyz),
        source_wireframe=str(wireframe),
        centroid=np.zeros(3),
        max_distance=np.ones(1),
    )
    (source / "train_list.txt").write_text("city__house\n", encoding="utf-8")
    (source / "test_list.txt").write_text("", encoding="utf-8")

    summary = reproject_dataset_from_meta(source, output, raster_mode="raster6_rgb", image_size=32)

    assert summary["num_reprojected"] == 1
    assert (output / "rgb" / "city__house.jpg").exists()
    assert (output / "annot" / "city__house.npy").exists()
    assert (output / "raster6" / "city__house.npy").exists()
    assert (output / "train_list.txt").read_text(encoding="utf-8") == "city__house\n"
