import argparse
import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "train_single_gpu.py"


def load_module():
    module_name = "train_single_gpu_script"
    sys.modules.pop(module_name, None)
    tensorboardx = types.ModuleType("tensorboardX")
    tensorboardx.SummaryWriter = object
    sys.modules["tensorboardX"] = tensorboardx
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_build_worker_parser_reuses_parent_resume_option():
    module = load_module()

    def fake_get_args_parser():
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--resume", default="")
        parser.add_argument("--epochs", type=int, default=10)
        return parser

    wrapper_args = argparse.Namespace(
        data_path="/tmp/data",
        output_dir="/tmp/out",
        pretrained="",
        resume="/tmp/resume.pth",
        save_every=1,
        log_dir="/tmp/logs",
        seed=42,
        backbone_weight_policy="require-cache",
        torch_home="",
        freeze_backbone=True,
        amp=True,
        grad_accum_steps=2,
        activation_checkpointing=True,
        max_train_batches=3,
        cudnn_benchmark=False,
        ddp_gradient_as_bucket_view=True,
    )

    parser = module.build_worker_parser(fake_get_args_parser, wrapper_args)
    args = parser.parse_args([])

    assert args.resume == "/tmp/resume.pth"
    assert args.epochs == 10
    assert args.freeze_backbone is True
    assert args.amp is True
    assert args.grad_accum_steps == 2
    assert args.activation_checkpointing is True
    assert args.max_train_batches == 3
    assert args.cudnn_benchmark is False
    assert args.ddp_gradient_as_bucket_view is True


def test_parse_wrapper_args_accepts_hyphenated_freeze_backbone(monkeypatch):
    module = load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_single_gpu.py",
            "--data_path",
            "/tmp/data",
            "--output_dir",
            "/tmp/out",
            "--freeze-backbone",
            "--epochs",
            "1",
        ],
    )

    args, extra_args = module.parse_wrapper_args()

    assert args.freeze_backbone is True
    assert extra_args == ["--epochs", "1"]


def test_parse_wrapper_args_accepts_amp_and_grad_accum(monkeypatch):
    module = load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_single_gpu.py",
            "--data_path",
            "/tmp/data",
            "--output_dir",
            "/tmp/out",
            "--amp",
            "--grad-accum-steps",
            "2",
        ],
    )

    args, extra_args = module.parse_wrapper_args()

    assert args.amp is True
    assert args.grad_accum_steps == 2
    assert extra_args == []


def test_parse_wrapper_args_accepts_activation_checkpointing(monkeypatch):
    module = load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_single_gpu.py",
            "--data_path",
            "/tmp/data",
            "--output_dir",
            "/tmp/out",
            "--activation-checkpointing",
        ],
    )

    args, extra_args = module.parse_wrapper_args()

    assert args.activation_checkpointing is True
    assert extra_args == []


def test_parse_wrapper_args_accepts_max_train_batches(monkeypatch):
    module = load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_single_gpu.py",
            "--data_path",
            "/tmp/data",
            "--output_dir",
            "/tmp/out",
            "--max-train-batches",
            "1",
        ],
    )

    args, extra_args = module.parse_wrapper_args()

    assert args.max_train_batches == 1
    assert extra_args == []


def test_parse_wrapper_args_accepts_ddp_gradient_bucket_view_disable(monkeypatch):
    module = load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_single_gpu.py",
            "--data_path",
            "/tmp/data",
            "--output_dir",
            "/tmp/out",
            "--no-ddp-gradient-as-bucket-view",
        ],
    )

    args, extra_args = module.parse_wrapper_args()

    assert args.ddp_gradient_as_bucket_view is False
    assert extra_args == []


def test_parse_wrapper_args_accepts_cudnn_benchmark_disable(monkeypatch):
    module = load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_single_gpu.py",
            "--data_path",
            "/tmp/data",
            "--output_dir",
            "/tmp/out",
            "--no-cudnn-benchmark",
        ],
    )

    args, extra_args = module.parse_wrapper_args()

    assert args.cudnn_benchmark is False
    assert extra_args == []


def test_parse_wrapper_args_accepts_edge_recall_loss_options(monkeypatch):
    module = load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_single_gpu.py",
            "--data_path",
            "/tmp/data",
            "--output_dir",
            "/tmp/out",
            "--edge-pos-weight",
            "4.0",
            "--edge-focal-gamma",
            "2.0",
        ],
    )

    args, extra_args = module.parse_wrapper_args()

    assert args.edge_pos_weight == 4.0
    assert args.edge_focal_gamma == 2.0
    assert extra_args == []


def test_freeze_module_parameters_marks_all_params_not_trainable():
    module = load_module()
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))

    module.freeze_module_parameters(model)

    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_trainable_parameters_filters_frozen_modules():
    module = load_module()
    frozen = nn.Linear(2, 3)
    trainable = nn.Linear(3, 1)
    module.freeze_module_parameters(frozen)

    params = module.trainable_parameters(frozen, trainable)
    param_ids = {id(parameter) for parameter in params}

    assert param_ids == {id(parameter) for parameter in trainable.parameters()}
    assert param_ids.isdisjoint({id(parameter) for parameter in frozen.parameters()})


def test_wrap_model_enables_find_unused_parameters_for_ddp(monkeypatch):
    module = load_module()
    calls = {}

    class FakeDDP:
        def __init__(self, wrapped, **kwargs):
            calls["wrapped"] = wrapped
            calls["kwargs"] = kwargs
            self.module = wrapped

    monkeypatch.setattr(module, "DistributedDataParallel", FakeDDP)

    model = nn.Linear(2, 3)
    device = torch.device("cpu")
    wrapped = module.wrap_model(model, device, distributed=True)

    assert wrapped.module is model
    assert calls["kwargs"]["find_unused_parameters"] is True
    assert calls["kwargs"]["gradient_as_bucket_view"] is True


def test_wrap_model_can_disable_gradient_as_bucket_view_for_ddp(monkeypatch):
    module = load_module()
    calls = {}

    class FakeDDP:
        def __init__(self, wrapped, **kwargs):
            calls["kwargs"] = kwargs
            self.module = wrapped

    monkeypatch.setattr(module, "DistributedDataParallel", FakeDDP)

    model = nn.Linear(2, 3)
    device = torch.device("cpu")
    module.wrap_model(model, device, distributed=True, gradient_as_bucket_view=False)

    assert calls["kwargs"]["gradient_as_bucket_view"] is False


def test_wrap_model_returns_bare_module_for_non_distributed_single_gpu():
    module = load_module()
    model = nn.Linear(2, 3)
    device = torch.device("cpu")

    wrapped = module.wrap_model(model, device, distributed=False)

    assert wrapped is model


def test_throughput_summary_reports_samples_per_second():
    module = load_module()

    summary = module.throughput_summary(processed_samples=8, elapsed_seconds=2.0)

    assert summary == "Training throughput: samples=8 elapsed=2.000s samples_per_sec=4.000"


def test_configure_edge_recall_loss_replaces_edge_loss_when_requested():
    module = load_module()

    class Criterion:
        edge_loss = object()

    criterion = Criterion()
    args = argparse.Namespace(edge_pos_weight=3.0, edge_focal_gamma=2.0)

    module.configure_edge_recall_loss(criterion, args, torch.device("cpu"))

    assert isinstance(criterion.edge_loss, module.FocalEdgeLoss)
    assert criterion.edge_loss.pos_weight == 3.0
    assert criterion.edge_loss.gamma == 2.0


def test_focal_edge_loss_matches_cross_entropy_shape():
    module = load_module()
    loss_fn = module.FocalEdgeLoss(pos_weight=2.0, gamma=1.0, device=torch.device("cpu"))
    logits = torch.tensor([[[2.0, -2.0, -1.0], [-2.0, 2.0, 1.0]]])
    targets = torch.tensor([[0, 1, 1]])

    loss = loss_fn(logits, targets)

    assert loss.shape == targets.shape
    assert torch.all(loss >= 0)
