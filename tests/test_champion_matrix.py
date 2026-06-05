from pathlib import Path

from bwformer_plus.experiments import (
    DEFAULT_MEDIUM_STAGES,
    build_training_invocations,
    write_training_shell_script,
)


def test_default_medium_stages_cover_baseline_and_upgrade_path():
    names = [stage.name for stage in DEFAULT_MEDIUM_STAGES]

    assert names == ["B0_height_baseline", "B1_m0_recall", "B3_raster6_rgb", "B4_raster6_edge_focal"]


def test_build_training_invocations_assigns_gpus_and_stage_args(tmp_path):
    invocations = build_training_invocations(
        project_root=Path("/repo"),
        data_root=Path("/data"),
        output_root=Path("/runs"),
        pretrained=Path("/ckpt/init.pth"),
        gpus=[4, 5],
        epochs=12,
        nproc_per_node=1,
        bwformer_root=Path("/repo/third_party/BWformer"),
        torch_home=Path("/torch_home"),
    )

    assert [item.gpu for item in invocations] == [4, 5, 4, 5]
    assert invocations[1].data_path == Path("/data/height")
    assert invocations[2].data_path == Path("/data/raster6_rgb")
    assert "--edge-pos-weight 4.0" in invocations[3].command
    assert "--edge-focal-gamma 2.0" in invocations[3].command
    assert "--epochs 12" in invocations[0].command
    assert "--pretrained /ckpt/init.pth" in invocations[0].command
    assert "--bwformer-root /repo/third_party/BWformer" in invocations[0].command
    assert "--torch-home /torch_home" in invocations[0].command
    assert "--freeze_backbone" in invocations[0].command
    assert "--amp" not in invocations[0].command
    assert " -- --epochs" not in invocations[0].command


def test_write_training_shell_script_contains_all_invocations(tmp_path):
    script_path = tmp_path / "run_matrix.sh"
    invocations = build_training_invocations(
        project_root=Path("/repo"),
        data_root=Path("/data"),
        output_root=Path("/runs"),
        pretrained=None,
        gpus=[4],
        epochs=4,
        nproc_per_node=1,
    )

    write_training_shell_script(script_path, invocations)

    text = script_path.read_text(encoding="utf-8")
    assert "B0_height_baseline" in text
    assert "B4_raster6_edge_focal" in text
    assert "CUDA_VISIBLE_DEVICES=4" in text
