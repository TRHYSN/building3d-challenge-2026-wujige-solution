from pathlib import Path
import sys

import pytest

from bwproject.training import build_training_command


def test_build_training_command_uses_python_for_single_process(tmp_path):
    script_path = tmp_path / "train_single_gpu.py"

    command = build_training_command(script_path, ["--epochs", "2"], nproc_per_node=1, master_port=None)

    assert command == [sys.executable, str(script_path), "--epochs", "2"]


def test_build_training_command_uses_torchrun_for_multi_process(tmp_path):
    script_path = tmp_path / "train_single_gpu.py"

    command = build_training_command(script_path, ["--epochs", "2"], nproc_per_node=4, master_port=29517)

    assert command == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        "4",
        "--master_port",
        "29517",
        str(script_path),
        "--epochs",
        "2",
    ]


def test_validate_train_loader_length_rejects_zero_step_epoch():
    from bwproject.bwformer_runtime import validate_train_loader_length

    with pytest.raises(ValueError, match="no training batches"):
        validate_train_loader_length(num_batches=0, dataset_size=3, batch_size=8, drop_last=True)


def test_preflight_backbone_weights_requires_cached_resnet(tmp_path):
    from bwproject.bwformer_runtime import preflight_backbone_weights

    with pytest.raises(FileNotFoundError, match="resnet50"):
        preflight_backbone_weights(policy="require-cache", torch_home=tmp_path)


def test_preflight_backbone_weights_accepts_cached_resnet(tmp_path):
    from bwproject.bwformer_runtime import preflight_backbone_weights

    checkpoints_dir = tmp_path / "hub" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)
    (checkpoints_dir / "resnet50-test.pth").write_bytes(b"stub")

    resolved = preflight_backbone_weights(policy="require-cache", torch_home=tmp_path)

    assert resolved == checkpoints_dir


def test_should_fail_inference_run_when_failure_rate_exceeds_threshold():
    from bwproject.bwformer_runtime import should_fail_inference_run

    assert should_fail_inference_run(num_failures=3, num_samples=10, max_failure_rate=0.2) is True
    assert should_fail_inference_run(num_failures=2, num_samples=10, max_failure_rate=0.2) is False
    assert should_fail_inference_run(num_failures=10, num_samples=10, max_failure_rate=1.0) is True
