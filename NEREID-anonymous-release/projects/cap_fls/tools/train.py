from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.utils.data import DataLoader

from projects.cap_fls.config import PROJECT_ROOT, load_config
from projects.cap_fls.data import (
    CanonicalCompactPriorDataset,
    EpochShuffleSampler,
    calibrate_dch_flow_scale,
    seed_worker,
)
from projects.cap_fls.losses import SegmentationLoss
from projects.cap_fls.metrics import SegmentationMetrics
from projects.cap_fls.runtime import (
    ModuleFlags,
    autocast_context,
    build_model,
    compute_training_losses,
    ctda_radial_target_lambda,
    cupt_enabled_fields,
    cupt_field_weights,
    cupt_weight_for_step,
    direct_target_lambda,
    learning_rate_for_step,
    set_augmentation_epoch,
    set_optimizer_lr,
    set_seed,
    validate_module_flags,
    validate_resolved_dch_target,
)


CHECKPOINT_FORMAT = "nereid-training-checkpoint-v1"


def _section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    if not isinstance(value, dict):
        raise TypeError(f"configuration section {name!r} must be an object")
    return value


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    if isinstance(value, list):
        return [_move(item, device) for item in value]
    return value


def _batch(value: Any) -> tuple[torch.Tensor, torch.Tensor, Sequence[str], Mapping[str, Any]]:
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError("compact training batches must contain image, target, id, and prior")
    images, target, image_ids, prior = value
    if not isinstance(images, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("training images and targets must be tensors")
    if not isinstance(prior, Mapping):
        raise TypeError("compact prior batch must be a mapping")
    return images, target, image_ids, prior


def _check_batch_shape(
    images: torch.Tensor, target: torch.Tensor, input_size: Sequence[int]
) -> None:
    height, width = (int(value) for value in input_size)
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, height, width):
        raise ValueError(f"unexpected image batch shape {tuple(images.shape)}")
    if target.shape != (images.shape[0], height, width):
        raise ValueError(f"unexpected target batch shape {tuple(target.shape)}")


def _build_loaders(
    config: Mapping[str, Any],
    *,
    canonical_root: Path,
    train_cache_root: Path,
    val_cache_root: Path,
    batch_size: int,
    workers: int,
    validation_batch_size: int,
    validation_workers: int,
    device: torch.device,
    flags: ModuleFlags,
) -> tuple[DataLoader, DataLoader]:
    data = _section(config, "data")
    experiment = _section(config, "experiment")
    if batch_size < 2:
        raise ValueError("training batch size must be at least two")
    if workers < 0 or validation_workers < 0:
        raise ValueError("worker count must be non-negative")
    if validation_batch_size <= 0:
        raise ValueError("validation batch size must be positive")

    common = {
        "input_size": data["input_size"],
        "num_classes": int(data["num_classes"]),
        "ignore_index": int(data["ignore_index"]),
        "normalization": data["normalization"],
        "seed": int(experiment["seed"]),
    }
    train_dataset = CanonicalCompactPriorDataset(
        canonical_root,
        train_cache_root,
        "train",
        marginal=str(_section(config, "cupt")["marginal"]),
        include_dch_flow=flags.dch,
        dch_feature_hw=data["c4_hw"],
        use_canonical_public_geometry=flags.ctda,
        augmentation_profile=str(data["augmentation_profile"]),
        augmentation=data["augmentation"],
        **common,
    )
    val_dataset = CanonicalCompactPriorDataset(
        canonical_root,
        val_cache_root,
        "val",
        marginal=str(_section(config, "cupt")["marginal"]),
        include_dch_flow=flags.dch,
        dch_feature_hw=data["c4_hw"],
        use_canonical_public_geometry=flags.ctda,
        augmentation_profile="identity",
        augmentation=None,
        **common,
    )
    train_options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": False,
    }
    if workers:
        train_options["prefetch_factor"] = 1
    validation_options: dict[str, Any] = {
        "batch_size": validation_batch_size,
        "num_workers": validation_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": False,
    }
    if validation_workers:
        validation_options["prefetch_factor"] = 1
    train_loader = DataLoader(
        train_dataset,
        sampler=EpochShuffleSampler(train_dataset, int(experiment["seed"])),
        shuffle=False,
        drop_last=len(train_dataset) % batch_size == 1,
        **train_options,
    )
    val_loader = DataLoader(
        val_dataset, shuffle=False, drop_last=False, **validation_options
    )
    if not len(train_loader) or not len(val_loader):
        raise RuntimeError("train and validation loaders must be non-empty")
    return train_loader, val_loader


def _criterion(config: Mapping[str, Any]) -> SegmentationLoss:
    data = _section(config, "data")
    loss = _section(config, "loss")
    if loss.get("class_weights_apply_to") != ["ce"]:
        raise ValueError("class weights must apply only to cross entropy")
    derivation = loss.get("class_weight_derivation")
    if derivation != {"minimum": 0.5, "maximum": 2.5}:
        raise ValueError("loss.class_weight_derivation must use minimum=0.5, maximum=2.5")
    weights = loss.get("class_weights")
    if isinstance(weights, (str, bytes)) or not isinstance(weights, Sequence):
        raise TypeError("loss.class_weights must be a sequence")
    if len(weights) != int(data["num_classes"]):
        raise ValueError("loss.class_weights length must equal data.num_classes")
    return SegmentationLoss(
        mode=str(loss["mode"]),
        num_classes=int(data["num_classes"]),
        ignore_index=int(data["ignore_index"]),
        weights=loss["weights"],
        focal_alpha=float(loss["focal_alpha"]),
        focal_gamma=float(loss["focal_gamma"]),
        smooth=float(loss["dice_smooth"]),
        class_weights=[float(value) for value in weights],
    )


def _optimizer(model: nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    section = _section(config, "optimizer")
    if str(section["type"]).lower() != "adamw":
        raise ValueError("only AdamW is supported")
    eps = float(section["eps"])
    amsgrad = section["amsgrad"]
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("optimizer.eps must be finite and positive")
    if type(amsgrad) is not bool:
        raise TypeError("optimizer.amsgrad must be a boolean")
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if parameter.ndim <= 1 or name.endswith(".bias") else decay).append(
            parameter
        )
    if not decay or not no_decay:
        raise RuntimeError("AdamW parameter groups are incomplete")
    weight_decay = float(section["weight_decay"])
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(section["lr"]),
        betas=tuple(float(value) for value in section["betas"]),
        eps=eps,
        amsgrad=amsgrad,
    )


def _resolve_schedule(
    config: Mapping[str, Any], loader: DataLoader, *, epochs: int, batch_size: int
) -> dict[str, Any]:
    train = _section(config, "train")
    optimizer = _section(config, "optimizer")
    scheduler = _section(config, "scheduler")
    if optimizer.get("lr_policy") != "sqrt_global_batch":
        raise ValueError("optimizer.lr_policy must be 'sqrt_global_batch'")
    if optimizer.get("weight_decay_policy") != "exclude_bias_norm_and_scalar":
        raise ValueError(
            "optimizer.weight_decay_policy must be 'exclude_bias_norm_and_scalar'"
        )
    if scheduler.get("type") != "warmup_cosine_per_step":
        raise ValueError("scheduler.type must be 'warmup_cosine_per_step'")
    accumulation = int(train["grad_accumulation"])
    world_size = int(train["world_size"])
    if accumulation <= 0 or world_size != 1 or epochs <= 0:
        raise ValueError("training requires positive epochs/accumulation and world_size=1")
    steps_per_epoch = math.ceil(len(loader) / accumulation)
    total_steps = steps_per_epoch * epochs
    global_batch = batch_size * accumulation * world_size
    lr = min(
        float(optimizer["anchor_lr"])
        * math.sqrt(global_batch / int(optimizer["anchor_batch"])),
        float(optimizer["lr_cap"]),
    )
    min_lr = lr * float(scheduler["min_lr_fraction"])
    optimizer["lr"] = lr
    scheduler["min_lr"] = min_lr
    return {
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accumulation": accumulation,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "lr": lr,
        "min_lr": min_lr,
        "cupt_warmup_steps": int(
            float(_section(config, "cupt")["warmup_fraction"]) * total_steps
        ),
    }


def _loss_call(
    model: nn.Module,
    images: torch.Tensor,
    target: torch.Tensor,
    prior: Mapping[str, Any],
    criterion: SegmentationLoss,
    flags: ModuleFlags,
    config: Mapping[str, Any],
    lambda_cupt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    total, _components, logits = compute_training_losses(
        model,
        images,
        target,
        prior,
        criterion,
        flags,
        lambda_cupt=lambda_cupt,
        lambda_direct=direct_target_lambda(config),
        lambda_ctda_radial=ctda_radial_target_lambda(config),
        ctda_local_regularization=float(
            _section(config, "ctda")["local_regularization"]
        ),
        cupt_fields=cupt_enabled_fields(config) if flags.cupt else None,
        cupt_weights=cupt_field_weights(config) if flags.cupt else None,
        cupt_negative_positive_ratio=(
            float(_section(config, "cupt")["support_negative_positive_ratio"])
            if flags.cupt
            else 3.0
        ),
    )
    return total, logits


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: SegmentationLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: Mapping[str, Any],
    flags: ModuleFlags,
    device: torch.device,
    schedule: Mapping[str, Any],
    global_step: int,
) -> tuple[float, int]:
    model.train()
    if bool(_section(config, "train")["freeze_bn_running_stats"]):
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    amp = scaler.is_enabled()
    accumulation = int(schedule["grad_accumulation"])
    target_lambda = float(_section(config, "cupt")["lambda_cupt"])
    input_size = _section(config, "data")["input_size"]
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    sample_count = 0
    loader_length = len(loader)
    for batch_index, raw_batch in enumerate(loader):
        images, target, _image_ids, prior = _batch(raw_batch)
        _check_batch_shape(images, target, input_size)
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        prior = _move(prior, device)
        group_offset = batch_index % accumulation
        group_size = min(accumulation, loader_length - (batch_index - group_offset))
        if group_offset == 0:
            set_optimizer_lr(
                optimizer,
                learning_rate_for_step(
                    config,
                    global_step,
                    int(schedule["total_steps"]),
                    int(schedule["steps_per_epoch"]),
                ),
            )
        lambda_cupt = (
            cupt_weight_for_step(
                target_lambda, global_step, int(schedule["cupt_warmup_steps"])
            )
            if flags.cupt
            else 0.0
        )
        with autocast_context(device, amp):
            loss, _logits = _loss_call(
                model, images, target, prior, criterion, flags, config, lambda_cupt
            )
            scaled_loss = loss / float(group_size)
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError("training loss is non-finite")
        scaler.scale(scaled_loss).backward()
        if group_offset + 1 == group_size:
            scaler.unscale_(optimizer)
            parameters = [p for p in model.parameters() if p.grad is not None]
            if not parameters:
                raise RuntimeError("training step produced no gradients")
            grad_norm = torch.nn.utils.clip_grad_norm_(
                parameters, float(_section(config, "train")["grad_clip"])
            )
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not bool(torch.isfinite(grad_norm)) and (
                not amp or scaler.get_scale() >= scale_before
            ):
                raise FloatingPointError("training gradients are non-finite")
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        count = int(images.shape[0])
        total_loss += float(loss.detach()) * count
        sample_count += count
    if not sample_count:
        raise RuntimeError("training epoch consumed no samples")
    return total_loss / sample_count, global_step


@torch.inference_mode()
def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: SegmentationLoss,
    config: Mapping[str, Any],
    flags: ModuleFlags,
    device: torch.device,
    schedule: Mapping[str, Any],
    global_step: int,
    amp: bool,
) -> dict[str, float]:
    model.eval()
    data = _section(config, "data")
    metric = SegmentationMetrics(int(data["num_classes"]), int(data["ignore_index"]))
    lambda_cupt = (
        cupt_weight_for_step(
            float(_section(config, "cupt")["lambda_cupt"]),
            global_step,
            int(schedule["cupt_warmup_steps"]),
        )
        if flags.cupt
        else 0.0
    )
    loss_sum = 0.0
    sample_count = 0
    for raw_batch in loader:
        images, target, _image_ids, prior = _batch(raw_batch)
        _check_batch_shape(images, target, data["input_size"])
        images = images.to(device, non_blocking=True)
        target_device = target.to(device, non_blocking=True)
        prior = _move(prior, device)
        with autocast_context(device, amp):
            loss, logits = _loss_call(
                model,
                images,
                target_device,
                prior,
                criterion,
                flags,
                config,
                lambda_cupt,
            )
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("validation produced a non-finite value")
        metric.update_predictions(logits.argmax(1).cpu(), target)
        count = int(images.shape[0])
        loss_sum += float(loss) * count
        sample_count += count
    if not sample_count:
        raise RuntimeError("validation consumed no samples")
    result = metric.compute()
    miou = float(result["miou"])
    if not math.isfinite(miou):
        raise FloatingPointError("validation mIoU is non-finite")
    return {"loss": loss_sum / sample_count, "miou": miou}


def _resume_fields(
    config: Mapping[str, Any], flags: ModuleFlags, schedule: Mapping[str, Any]
) -> dict[str, Any]:
    data = _section(config, "data")
    model = _section(config, "model")
    result = {
        "num_classes": int(data["num_classes"]),
        "input_size": [int(value) for value in data["input_size"]],
        "c4_hw": [int(value) for value in data["c4_hw"]],
        "encoder_layers": [int(value) for value in model["encoder_layers"]],
        "modules": flags.to_dict(),
        "schedule": dict(schedule),
        "seed": int(_section(config, "experiment")["seed"]),
    }
    if flags.cupt or flags.dch:
        result["marginal"] = str(_section(config, "cupt")["marginal"])
    if flags.dch:
        dch = _section(config, "dch")
        result.update(
            {
                "flow_scale": float(dch["flow_scale"]),
                "flow_scale_quantile": float(dch["flow_scale_quantile"]),
                "occupancy_threshold": float(dch["occupancy_threshold"]),
            }
        )
    return result


def _atomic_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    epoch: int,
    global_step: int,
    best_miou: float,
    resume_fields: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_miou": float(best_miou),
        "resume_fields": dict(resume_fields),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
    }


def _load_resume(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    resume_fields: Mapping[str, Any],
) -> tuple[int, int, float]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError("resume checkpoint must be a mapping")
    required = {
        "format",
        "epoch",
        "global_step",
        "best_miou",
        "resume_fields",
        "model",
        "optimizer",
        "scaler",
    }
    missing_fields = sorted(required.difference(payload))
    if missing_fields or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"invalid resume checkpoint fields: missing={missing_fields}")
    if payload["resume_fields"] != dict(resume_fields):
        raise ValueError("resume checkpoint does not match the current model/data schedule")
    state = payload["model"]
    if not isinstance(state, Mapping):
        raise TypeError("resume checkpoint model must be a state dictionary")
    target = model.state_dict()
    missing_keys = sorted(set(target).difference(state))
    extra_keys = sorted(set(state).difference(target))
    if missing_keys or extra_keys:
        raise ValueError(
            f"resume model keys differ: missing={missing_keys[:5]}, extra={extra_keys[:5]}"
        )
    for name, expected in target.items():
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"resume tensor {name!r} is not a tensor")
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"resume tensor {name!r} has an incompatible shape or dtype")
    model.load_state_dict(state, strict=True)
    if not isinstance(payload["optimizer"], Mapping) or not isinstance(
        payload["scaler"], Mapping
    ):
        raise TypeError("resume optimizer and scaler states must be mappings")
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    epoch = payload["epoch"]
    global_step = payload["global_step"]
    if type(epoch) is not int or type(global_step) is not int or epoch < 0 or global_step < 0:
        raise ValueError("resume epoch and global_step must be non-negative integers")
    expected_step = epoch * int(_section(resume_fields, "schedule")["steps_per_epoch"])
    if global_step != expected_step:
        raise ValueError("resume global_step does not match the completed epoch count")
    best_miou = float(payload["best_miou"])
    if not math.isfinite(best_miou) and best_miou != -math.inf:
        raise ValueError("resume best_miou is invalid")
    return epoch, global_step, best_miou


def run(args: argparse.Namespace) -> dict[str, Any]:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8")
    root = PROJECT_ROOT if args.root is None else Path(args.root).resolve()
    config = load_config(_resolve(root, args.config))
    paths = _section(config, "paths")
    data = _section(config, "data")
    train = _section(config, "train")
    evaluation = _section(config, "evaluation")
    initialization = _section(config, "initialization")
    if evaluation.get("selection_split") != "val":
        raise ValueError("evaluation.selection_split must be 'val'")
    if evaluation.get("final_split") != "test":
        raise ValueError("evaluation.final_split must be 'test'")
    if evaluation.get("metric") != "mean_iou":
        raise ValueError("evaluation.metric must be 'mean_iou'")
    if evaluation.get("metric_space") != "canonical_480x320":
        raise ValueError("evaluation.metric_space must be 'canonical_480x320'")
    if train.get("amp_dtype") != "float16":
        raise ValueError("train.amp_dtype must be 'float16'")
    run_dir = _resolve(root, args.run_dir)
    resume_path = None
    if args.resume is not None:
        resume_path = (
            run_dir / "last.pth"
            if args.resume == "last.pth"
            else _resolve(root, args.resume)
        )
        if resume_path != (run_dir / "last.pth").resolve():
            raise ValueError("resume is restricted to the selected run directory's last.pth")
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    canonical_root = _resolve(root, args.canonical_root or paths["canonical_root"])
    train_cache_root = _resolve(root, args.train_cache or paths["train_cache_root"])
    val_cache_root = _resolve(root, args.val_cache or paths["val_cache_root"])
    encoder_path = _resolve(
        root, args.encoder or initialization["encoder_checkpoint"]
    )
    if not encoder_path.is_file():
        raise FileNotFoundError(encoder_path)
    initialization["encoder_checkpoint"] = str(encoder_path)

    seed = int(_section(config, "experiment")["seed"])
    set_seed(seed, bool(_section(config, "experiment")["deterministic"]))
    requested_device = str(args.device or train["device"])
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but CUDA is unavailable")
    device = torch.device(requested_device)
    batch_size = int(
        train["batch_size"] if args.batch_size is None else args.batch_size
    )
    workers = int(data["num_workers"] if args.workers is None else args.workers)
    epochs = int(train["epochs"] if args.epochs is None else args.epochs)

    flags = validate_module_flags(config, for_training=True)
    train_loader, val_loader = _build_loaders(
        config,
        canonical_root=canonical_root,
        train_cache_root=train_cache_root,
        val_cache_root=val_cache_root,
        batch_size=batch_size,
        workers=workers,
        validation_batch_size=int(evaluation["batch_size"]),
        validation_workers=int(evaluation["num_workers"]),
        device=device,
        flags=flags,
    )
    if flags.dch:
        dch = _section(config, "dch")
        configured_scale = dch.get("flow_scale")
        calibrated_scale = calibrate_dch_flow_scale(
            train_loader.dataset, quantile=float(dch["flow_scale_quantile"])
        )
        if configured_scale is not None and not math.isclose(
            float(configured_scale), calibrated_scale, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("configured DCH flow_scale differs from full-train Q95")
        dch["flow_scale"] = calibrated_scale
        validate_resolved_dch_target(config)

    schedule = _resolve_schedule(
        config, train_loader, epochs=epochs, batch_size=batch_size
    )
    model = build_model(config, for_training=True).to(device)
    criterion = _criterion(config).to(device)
    optimizer = _optimizer(model, config)
    amp = bool(train["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp,
        init_scale=float(train["amp_init_scale"]),
        growth_interval=int(train["amp_growth_interval"]),
    )
    resume_fields = _resume_fields(config, flags, schedule)
    start_epoch, global_step, best_miou = 0, 0, -math.inf
    if resume_path is not None:
        start_epoch, global_step, best_miou = _load_resume(
            resume_path, model, optimizer, scaler, resume_fields
        )
        if start_epoch >= epochs:
            raise ValueError("resume checkpoint already reached the configured epoch count")
    (run_dir / "resolved_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    interval = int(evaluation["interval_epochs"])
    if interval <= 0:
        raise ValueError("evaluation.interval_epochs must be positive")
    last_result: dict[str, Any] = {}
    for epoch_index in range(start_epoch, epochs):
        set_augmentation_epoch(train_loader, epoch_index)
        train_loss, global_step = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            config,
            flags,
            device,
            schedule,
            global_step,
        )
        completed_epoch = epoch_index + 1
        validation = None
        if completed_epoch % interval == 0 or completed_epoch == epochs:
            validation = _validate(
                model,
                val_loader,
                criterion,
                config,
                flags,
                device,
                schedule,
                global_step,
                bool(evaluation["amp"]) and device.type == "cuda",
            )
            if validation["miou"] > best_miou:
                best_miou = validation["miou"]
                payload = _checkpoint(
                    model,
                    optimizer,
                    scaler,
                    epoch=completed_epoch,
                    global_step=global_step,
                    best_miou=best_miou,
                    resume_fields=resume_fields,
                )
                _atomic_save(run_dir / "best.pth", payload)
        payload = _checkpoint(
            model,
            optimizer,
            scaler,
            epoch=completed_epoch,
            global_step=global_step,
            best_miou=best_miou,
            resume_fields=resume_fields,
        )
        _atomic_save(run_dir / "last.pth", payload)
        last_result = {
            "epoch": completed_epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "validation": validation,
            "best_miou": best_miou if math.isfinite(best_miou) else None,
        }
        print(json.dumps(last_result, sort_keys=True, allow_nan=False), flush=True)
    return last_result


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train NEREID-MD from compact supervision.")
    parser.add_argument("--root")
    parser.add_argument("--config", default="configs/hyperparameters.json")
    parser.add_argument("--run-dir", default="runs/main")
    parser.add_argument("--canonical-root")
    parser.add_argument("--train-cache")
    parser.add_argument("--val-cache")
    parser.add_argument("--encoder")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", nargs="?", const="last.pth")
    return parser


def main() -> None:
    run(build_argparser().parse_args())


if __name__ == "__main__":
    main()
