#!/usr/bin/env python3
"""Single-GPU training wrapper migrated from Colab.

This remains a thin compatibility layer around the official BWFormer repo.
"""
from __future__ import annotations

import argparse
import datetime
import os
import random
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from tensorboardX import SummaryWriter
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.bwformer_runtime import get_distributed_context, preflight_backbone_weights, validate_train_loader_length
from bwproject.checkpointing import load_state_dict_compatible
from bwproject.inference import resolve_bwformer_root


def parse_wrapper_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser("BWFormer single-GPU training")
    parser.add_argument("--bwformer-root", default="")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--log_dir", type=str, default=str(ROOT / "runs" / "local" / "tensorboard"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone_weight_policy", type=str, choices=["require-cache", "allow-download"], default="require-cache")
    parser.add_argument("--torch_home", type=str, default="")
    parser.add_argument("--freeze_backbone", "--freeze-backbone", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad_accum_steps", "--grad-accum-steps", type=int, default=1)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--max_train_batches", "--max-train-batches", type=int, default=0)
    parser.add_argument("--edge-pos-weight", type=float, default=1.0)
    parser.add_argument("--edge-focal-gamma", type=float, default=0.0)
    parser.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--ddp-gradient-as-bucket-view",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use DDP gradient buckets as gradient views to reduce peak gradient memory.",
    )
    return parser.parse_known_args()


class FocalEdgeLoss(nn.Module):
    def __init__(self, pos_weight: float, gamma: float, device: torch.device) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.gamma = float(gamma)
        self.register_buffer("class_weight", torch.tensor([0.33, self.pos_weight], device=device))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets.long(), weight=self.class_weight, reduction="none")
        probs = logits.softmax(dim=1)
        pt = probs.gather(1, targets.long().unsqueeze(1)).squeeze(1)
        return ((1.0 - pt) ** self.gamma) * ce


def configure_edge_recall_loss(edge_criterion: nn.Module, args: argparse.Namespace, device: torch.device) -> None:
    pos_weight = float(getattr(args, "edge_pos_weight", 1.0))
    gamma = float(getattr(args, "edge_focal_gamma", 0.0))
    if pos_weight == 1.0 and gamma == 0.0:
        return
    edge_criterion.edge_loss = FocalEdgeLoss(pos_weight=pos_weight, gamma=gamma, device=device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_imports(bwformer_root: Path) -> None:
    if not bwformer_root.exists():
        raise FileNotFoundError(f"BWFormer repo not found at {bwformer_root}. Clone it into third_party/BWformer first.")
    if str(bwformer_root) not in sys.path:
        sys.path.insert(0, str(bwformer_root))


def add_argument_if_missing(parser: argparse.ArgumentParser, option: str, **kwargs: object) -> None:
    dest = option.lstrip("-").replace("-", "_")
    known_dests = {action.dest for action in parser._actions}
    if dest in known_dests:
        if "default" in kwargs:
            parser.set_defaults(**{dest: kwargs["default"]})
        return
    parser.add_argument(option, **kwargs)


def build_worker_parser(get_args_parser_fn, wrapper_args: argparse.Namespace) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("BWFormer worker", parents=[get_args_parser_fn()])
    add_argument_if_missing(parser, "--data_path", type=str, default=wrapper_args.data_path)
    add_argument_if_missing(parser, "--pretrained", type=str, default=wrapper_args.pretrained)
    add_argument_if_missing(parser, "--save_every", type=int, default=wrapper_args.save_every)
    add_argument_if_missing(parser, "--log_dir", type=str, default=wrapper_args.log_dir)
    add_argument_if_missing(parser, "--seed", type=int, default=wrapper_args.seed)
    add_argument_if_missing(parser, "--resume", type=str, default=wrapper_args.resume)
    add_argument_if_missing(parser, "--output_dir", type=str, default=wrapper_args.output_dir)
    add_argument_if_missing(
        parser,
        "--backbone_weight_policy",
        type=str,
        choices=["require-cache", "allow-download"],
        default=wrapper_args.backbone_weight_policy,
    )
    add_argument_if_missing(parser, "--torch_home", type=str, default=wrapper_args.torch_home)
    add_argument_if_missing(parser, "--freeze_backbone", action="store_true", default=wrapper_args.freeze_backbone)
    add_argument_if_missing(parser, "--amp", action="store_true", default=wrapper_args.amp)
    add_argument_if_missing(parser, "--grad_accum_steps", type=int, default=wrapper_args.grad_accum_steps)
    add_argument_if_missing(parser, "--activation-checkpointing", action="store_true", default=wrapper_args.activation_checkpointing)
    add_argument_if_missing(parser, "--max_train_batches", type=int, default=wrapper_args.max_train_batches)
    add_argument_if_missing(parser, "--edge-pos-weight", type=float, default=getattr(wrapper_args, "edge_pos_weight", 1.0))
    add_argument_if_missing(parser, "--edge-focal-gamma", type=float, default=getattr(wrapper_args, "edge_focal_gamma", 0.0))
    add_argument_if_missing(
        parser,
        "--cudnn-benchmark",
        action=argparse.BooleanOptionalAction,
        default=wrapper_args.cudnn_benchmark,
    )
    add_argument_if_missing(
        parser,
        "--ddp-gradient-as-bucket-view",
        action=argparse.BooleanOptionalAction,
        default=wrapper_args.ddp_gradient_as_bucket_view,
    )
    return parser


def wrap_model(
    module: nn.Module,
    device: torch.device,
    distributed: bool,
    gradient_as_bucket_view: bool = True,
) -> nn.Module:
    module = module.to(device)
    if distributed:
        return DistributedDataParallel(
            module,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=True,
            gradient_as_bucket_view=gradient_as_bucket_view,
        )
    return module


def unwrap_model(module: nn.Module) -> nn.Module:
    return module.module if hasattr(module, "module") else module


def load_checkpoint(path: str) -> dict[str, object]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def freeze_module_parameters(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def trainable_parameters(*modules: nn.Module) -> list[torch.nn.Parameter]:
    return [parameter for module in modules for parameter in module.parameters() if parameter.requires_grad]


def maybe_no_sync(should_no_sync: bool, *modules: nn.Module):
    if not should_no_sync:
        return nullcontext()
    stack = ExitStack()
    for module in modules:
        no_sync = getattr(module, "no_sync", None)
        if callable(no_sync):
            stack.enter_context(no_sync())
    return stack


def reset_cuda_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def cuda_peak_memory_summary(device: torch.device) -> str:
    if device.type != "cuda":
        return "CUDA peak memory: unavailable on non-CUDA device"
    allocated_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
    return f"CUDA peak memory: allocated={allocated_mb:.0f} MiB reserved={reserved_mb:.0f} MiB"


def throughput_summary(processed_samples: int, elapsed_seconds: float) -> str:
    if elapsed_seconds <= 0:
        return f"Training throughput: samples={processed_samples} elapsed={elapsed_seconds:.3f}s samples_per_sec=inf"
    samples_per_sec = processed_samples / elapsed_seconds
    return (
        f"Training throughput: samples={processed_samples} elapsed={elapsed_seconds:.3f}s "
        f"samples_per_sec={samples_per_sec:.3f}"
    )


def maybe_print_memory_probe(label: str, device: torch.device) -> None:
    if os.environ.get("BWFORMER_MEMORY_PROBE", "").lower() not in {"1", "true", "yes", "on"}:
        return
    if device.type != "cuda":
        return
    allocated_mb = torch.cuda.memory_allocated(device) / (1024**2)
    reserved_mb = torch.cuda.memory_reserved(device) / (1024**2)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    print(
        f"MEMORY_PROBE {label}: allocated={allocated_mb:.0f} MiB "
        f"reserved={reserved_mb:.0f} MiB peak={peak_mb:.0f} MiB",
        flush=True,
    )


def maybe_register_backward_module_probe(device: torch.device, **modules: nn.Module) -> None:
    if os.environ.get("BWFORMER_BACKWARD_MODULE_PROBE", "").lower() not in {"1", "true", "yes", "on"}:
        return
    if device.type != "cuda":
        return

    def make_pre_hook(name: str):
        def hook(_module, _grad_output):
            maybe_print_memory_probe(f"backward_enter_{name}", device)
        return hook

    def make_post_hook(name: str):
        def hook(_module, _grad_input, _grad_output):
            maybe_print_memory_probe(f"backward_exit_{name}", device)
        return hook

    for name, module in modules.items():
        module.register_full_backward_pre_hook(make_pre_hook(name))
        module.register_full_backward_hook(make_post_hook(name))


def train_one_epoch_with_memory_optimizations(
    image_size: int,
    backbone: nn.Module,
    corner_model: nn.Module,
    corner_model3d: nn.Module,
    edge_model: nn.Module,
    corner_criterion: nn.Module,
    corner_criterion3d: nn.Module,
    edge_criterion: nn.Module,
    data_loader,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    max_norm: float,
    args: argparse.Namespace,
    scaler,
    ddp,
    get_pixel_features_fn,
    run_model_fn,
    metric_logger_cls,
    smoothed_value_cls,
) -> dict[str, float]:
    backbone.train()
    corner_model.train()
    corner_model3d.train()
    edge_model.train()
    corner_criterion.train()
    corner_criterion3d.train()
    edge_criterion.train()

    metric_logger = metric_logger_cls(delimiter="  ")
    metric_logger.add_meter("lr", smoothed_value_cls(window_size=100, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"
    print_freq = args.print_freq
    grad_accum_steps = max(1, int(args.grad_accum_steps))
    total_batches = len(data_loader)
    if int(args.max_train_batches) > 0:
        total_batches = min(total_batches, int(args.max_train_batches))

    pixels, pixel_features = get_pixel_features_fn(image_size)
    pixel_features = pixel_features.cuda()
    optimizer.zero_grad(set_to_none=True)
    first_parameter = next(backbone.parameters(), None)
    memory_device = first_parameter.device if first_parameter is not None else torch.device("cuda")
    reset_cuda_peak_memory(memory_device)
    epoch_started = time.perf_counter()
    processed_batches = 0

    for step_index, data in enumerate(metric_logger.log_every(data_loader, print_freq, header), start=1):
        processed_batches = step_index
        should_step = (step_index % grad_accum_steps == 0) or (step_index == total_batches)
        should_no_sync = ddp.distributed and not should_step and grad_accum_steps > 1

        with maybe_no_sync(should_no_sync, backbone, corner_model, corner_model3d, edge_model):
            with torch.cuda.amp.autocast(enabled=bool(args.amp)):
                (
                    loss_3dcenter,
                    loss_labels,
                    loss_cardinality,
                    loss_height,
                    loss_x,
                    loss_y,
                    _corner_outputs,
                    corner_loss,
                    corner_recall,
                    _logits_s1,
                    _logits_s2_hb,
                    _logits_s2_rel,
                    s1_losses,
                    s2_losses_hb,
                    s2_losses_rel,
                    s1_acc,
                    s2_acc_hb,
                    s2_acc_rel,
                ) = run_model_fn(
                    data,
                    pixels,
                    pixel_features,
                    backbone,
                    corner_model,
                    corner_model3d,
                    edge_model,
                    epoch,
                    corner_criterion,
                    corner_criterion3d,
                    edge_criterion,
                    args,
                )

                loss = (
                    s1_losses
                    + s2_losses_hb
                    + s2_losses_rel
                    + (2000 * loss_3dcenter + 100000 * loss_labels)
                    + corner_loss * args.lambda_corner
                )

            scaled_loss = loss / grad_accum_steps
            maybe_print_memory_probe(f"step{step_index}_after_forward", memory_device)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            maybe_print_memory_probe(f"step{step_index}_after_backward", memory_device)

        if should_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm)
                torch.nn.utils.clip_grad_norm_(corner_model.parameters(), max_norm)
                torch.nn.utils.clip_grad_norm_(corner_model3d.parameters(), max_norm)
                torch.nn.utils.clip_grad_norm_(edge_model.parameters(), max_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            maybe_print_memory_probe(f"step{step_index}_after_step", memory_device)

        loss_dict = {
            "loss_e_s1": float(s1_losses.detach().item()),
            "loss_e_s2_hb": float(s2_losses_hb.detach().item()),
            "loss_e_s2_rel": float(s2_losses_rel.detach().item()),
            "edge_acc_s1": float(s1_acc.detach().item()),
            "edge_acc_s2_hb": float(s2_acc_hb.detach().item()),
            "edge_acc_s2_rel": float(s2_acc_rel.detach().item()),
            "loss_3dcenter": float(loss_3dcenter.detach().item()),
            "loss_labels": float(loss_labels.detach().item()),
            "loss_cardinality": float(loss_cardinality.detach().item()),
            "loss_height": float(loss_height.detach().item()),
            "loss_x": float(loss_x.detach().item()),
            "loss_y": float(loss_y.detach().item()),
            "loss_c_s1": float(corner_loss.detach().item()),
            "corner_recall": float(corner_recall.detach().item()),
        }
        metric_logger.update(loss=float(loss.detach().item()), **loss_dict)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        if step_index >= total_batches:
            break

    print("Averaged stats:", metric_logger)
    elapsed = time.perf_counter() - epoch_started
    print(throughput_summary(processed_batches * int(args.batch_size), elapsed))
    print(cuda_peak_memory_summary(memory_device))
    return {key: meter.global_avg for key, meter in metric_logger.meters.items()}


def main() -> None:
    wrapper_args, extra_args = parse_wrapper_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This script expects a CUDA runtime.")

    bwformer_root = resolve_bwformer_root(ROOT, wrapper_args.bwformer_root)
    prepare_imports(bwformer_root)

    from arguments import get_args_parser
    from datasets.data_utils import collate_fn, get_pixel_features
    from datasets.outdoor_buildings import OutdoorBuildingDataset
    from models.corner_models import HeatCorner
    from models.corner_models_3d import HeatCorner3d
    from models.edge_models import HeatEdge
    from models.loss import Corner3dCriterion, CornerCriterion, EdgeCriterion
    from models.matcher import build_matcher
    from models.resnet import ResNetBackbone
    from train import run_model
    import utils.misc as bw_utils

    parser = build_worker_parser(get_args_parser, wrapper_args)
    args = parser.parse_args(extra_args)
    if args.grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {args.grad_accum_steps}")
    if args.max_train_batches < 0:
        raise ValueError(f"max_train_batches must be >= 0, got {args.max_train_batches}")
    if args.activation_checkpointing:
        os.environ["BWFORMER_ACTIVATION_CHECKPOINT"] = "1"

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    ddp = get_distributed_context(os.environ)
    if ddp.distributed:
        torch.cuda.set_device(ddp.local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", ddp.local_rank)
    else:
        device = torch.device("cuda")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(logdir=str(log_dir)) if ddp.is_main_process else None

    train_dataset = OutdoorBuildingDataset(
        data_path=args.data_path,
        det_path=None,
        phase="train",
        image_size=args.image_size,
        rand_aug=True,
        inference=False,
    )
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=ddp.world_size, rank=ddp.rank, shuffle=True)
        if ddp.distributed
        else RandomSampler(train_dataset)
    )
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    validate_train_loader_length(
        num_batches=len(train_loader),
        dataset_size=len(train_dataset),
        batch_size=args.batch_size,
        drop_last=True,
    )

    preflight_backbone_weights(args.backbone_weight_policy, args.torch_home or None)

    backbone = wrap_model(
        ResNetBackbone(),
        device,
        ddp.distributed,
        gradient_as_bucket_view=args.ddp_gradient_as_bucket_view,
    )
    backbone_base = unwrap_model(backbone)
    strides = backbone_base.strides
    num_channels = backbone_base.num_channels
    corner_model = wrap_model(
        HeatCorner(
            input_dim=128,
            hidden_dim=256,
            num_feature_levels=4,
            backbone_strides=strides,
            backbone_num_channels=num_channels,
        ),
        device,
        ddp.distributed,
        gradient_as_bucket_view=args.ddp_gradient_as_bucket_view,
    )
    corner_model3d = wrap_model(
        HeatCorner3d(
            input_dim=128,
            hidden_dim=256,
            num_feature_levels=4,
            backbone_strides=strides,
            backbone_num_channels=num_channels,
        ),
        device,
        ddp.distributed,
        gradient_as_bucket_view=args.ddp_gradient_as_bucket_view,
    )
    edge_model = wrap_model(
        HeatEdge(
            input_dim=128,
            hidden_dim=256,
            num_feature_levels=4,
            backbone_strides=strides,
            backbone_num_channels=num_channels,
        ),
        device,
        ddp.distributed,
        gradient_as_bucket_view=args.ddp_gradient_as_bucket_view,
    )
    matcher = build_matcher()
    corner_criterion = CornerCriterion(image_size=args.image_size)
    corner_criterion3d = Corner3dCriterion(matcher)
    edge_criterion = EdgeCriterion()
    configure_edge_recall_loss(edge_criterion, args, device)
    if args.freeze_backbone:
        freeze_module_parameters(backbone)
    all_params = trainable_parameters(backbone, corner_model, corner_model3d, edge_model)
    optimizer = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    start_epoch = args.start_epoch
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp))

    if args.pretrained:
        checkpoint = load_checkpoint(args.pretrained)
        load_state_dict_compatible(backbone, checkpoint["backbone"], strict=True)
        load_state_dict_compatible(corner_model, checkpoint["corner_model"], strict=True)
        load_state_dict_compatible(corner_model3d, checkpoint["corner_model3d"], strict=True)
        load_state_dict_compatible(edge_model, checkpoint["edge_model"], strict=True)

    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        load_state_dict_compatible(backbone, checkpoint["backbone"], strict=True)
        load_state_dict_compatible(corner_model, checkpoint["corner_model"], strict=True)
        load_state_dict_compatible(corner_model3d, checkpoint["corner_model3d"], strict=True)
        load_state_dict_compatible(edge_model, checkpoint["edge_model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1

    maybe_register_backward_module_probe(
        device,
        backbone=backbone,
        corner_model=corner_model,
        corner_model3d=corner_model3d,
        edge_model=edge_model,
    )

    started = time.time()
    try:
        for epoch in range(start_epoch, args.epochs):
            if ddp.distributed and isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(epoch)
            stats = train_one_epoch_with_memory_optimizations(
                args.image_size,
                backbone,
                corner_model,
                corner_model3d,
                edge_model,
                corner_criterion,
                corner_criterion3d,
                edge_criterion,
                train_loader,
                optimizer,
                epoch,
                args.clip_max_norm,
                args,
                scaler,
                ddp,
                get_pixel_features,
                run_model,
                bw_utils.MetricLogger,
                bw_utils.SmoothedValue,
            )
            lr_scheduler.step()
            if writer is not None:
                for key, value in stats.items():
                    try:
                        writer.add_scalar(f"train/{key}", float(value), epoch)
                    except Exception:
                        pass
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)
            checkpoint = {
                "backbone": backbone.state_dict(),
                "corner_model": corner_model.state_dict(),
                "corner_model3d": corner_model3d.state_dict(),
                "edge_model": edge_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
                "args": args,
                "val_acc": 0.0,
            }
            if ddp.is_main_process:
                torch.save(checkpoint, output_dir / "checkpoint_last.pth")
                if (epoch + 1) % max(1, args.save_every) == 0:
                    torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch + 1}.pth")

        if ddp.is_main_process:
            print(f"Training finished in {datetime.timedelta(seconds=int(time.time() - started))}")
    finally:
        if writer is not None:
            writer.close()
        if ddp.distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
