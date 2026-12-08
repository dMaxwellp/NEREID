"""Small model and loss runtime shared by formal training and inference."""

from __future__ import annotations

import contextlib
import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from projects.cap_fls.data.augmentation import (
    IDENTITY_PROFILE,
    SONAR_GLOBAL_SYNC_PROFILE,
    SONAR_PHOTO_PROFILE,
    augmentation_profile_settings,
    normalize_augmentation_profile,
)
from projects.cap_fls.dch_target import DCH_OCCUPANCY_THRESHOLD, validate_dch_config
from projects.cap_fls.losses import SegmentationLoss
from projects.cap_fls.models.cap_model import CAPFLSModel, CAPFLSOutput
from projects.cap_fls.models.ctda import (
    build_ctda_adapter,
    loss_ctda_radial,
    normalize_ctda_variant,
    normalize_radial_direction,
)
from projects.cap_fls.models.cupt_head import (
    CUPT_FIELDS,
    CUPTHead,
    cupt_epoch_diagnostics,
    loss_cupt,
)
from projects.cap_fls.models.dch import DCHReg
from projects.cap_fls.models.user_upernet import build_user_upernet
from projects.cap_fls.paths import workspace_path
from projects.cap_fls.priors.direct_source_sink import (
    DirectSourceSinkHead,
    loss_direct_source_sink,
)


MAX_LAMBDA_CUPT = 0.2


def set_seed(seed: int, deterministic: bool) -> None:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def learning_rate_for_step(
    config: Mapping[str, Any], step: int, total_steps: int, steps_per_epoch: int
) -> float:
    optimizer = _mapping(config, "optimizer")
    scheduler = _mapping(config, "scheduler")
    base_lr = float(optimizer["lr"])
    min_lr = float(scheduler.get("min_lr", 0.0))
    warmup_steps = int(float(scheduler.get("warmup_epochs", 0)) * steps_per_epoch)
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / warmup_steps
    denominator = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / denominator, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (
        1 + math.cos(math.pi * progress)
    )


def set_optimizer_lr(optimizer: torch.optim.Optimizer, value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = value


def autocast_context(device: torch.device, enabled: bool):
    if enabled:
        return torch.autocast(device_type=device.type, dtype=torch.float16)
    return contextlib.nullcontext()


@dataclass(frozen=True, slots=True)
class ModuleFlags:
    cupt: bool
    dch: bool
    ctda: bool
    direct_source_sink: bool = False
    ctda_radial: bool = False

    @property
    def requires_cache(self) -> bool:
        return self.cupt or self.dch or self.ctda_radial

    @property
    def requires_prior(self) -> bool:
        return self.direct_source_sink or self.requires_cache

    def to_dict(self) -> dict[str, bool]:
        return {
            "direct_source_sink": self.direct_source_sink,
            "cupt": self.cupt,
            "dch": self.dch,
            "ctda": self.ctda,
            "ctda_radial": self.ctda_radial,
        }


def _mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"config section {key!r} must be a mapping")
    return value


def _enabled(config: Mapping[str, Any], name: str) -> bool:
    value = _mapping(config, name).get("enabled", False)
    if type(value) is not bool:
        raise TypeError(f"{name}.enabled must be a boolean")
    return value


def _number(
    section: Mapping[str, Any], names: Sequence[str], default: Any, cast: Any
) -> Any:
    for name in names:
        if name in section:
            return cast(section[name])
    return cast(default)


def _cache_root_for_split(
    config: Mapping[str, Any], split: str
) -> str | Path | None:
    split = str(split)
    candidates: list[Any] = []
    for section_name in ("paths", "cupt", "dch", "data", "cache"):
        section = _mapping(config, section_name)
        candidates.extend(
            (
                section.get(f"{split}_cache_root"),
                section.get(f"{split}_cache_dir"),
                section.get("cupt_cache_root"),
                section.get("cache_root"),
                section.get("cache_dir"),
                section.get("root") if section_name == "cache" else None,
            )
        )
    for value in candidates:
        if isinstance(value, (str, Path)) and str(value).strip():
            return value
    return None


def _intermediate_root_for_split(
    config: Mapping[str, Any], split: str
) -> str | Path | None:
    split = str(split)
    candidates: list[Any] = []
    for section_name in ("direct_source_sink", "data"):
        section = _mapping(config, section_name)
        candidates.extend(
            (
                section.get(f"{split}_intermediate_root"),
                section.get(f"{split}_export_root"),
                section.get("intermediate_root"),
                section.get("export_root"),
            )
        )
    for value in candidates:
        if isinstance(value, (str, Path)) and str(value).strip():
            return value
    return None


def _cupt_target_lambda(config: Mapping[str, Any]) -> float:
    section = _mapping(config, "cupt")
    for key in ("lambda_cupt", "max_weight", "lambda", "loss_weight", "weight"):
        if key in section:
            return float(section[key])
    return 0.1 if bool(section.get("enabled", False)) else 0.0


def cupt_enabled_fields(config: Mapping[str, Any]) -> tuple[str, ...]:
    section = _mapping(config, "cupt")
    value = section.get("fields", CUPT_FIELDS)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("cupt.fields must be a sequence of field names")
    fields = tuple(str(name) for name in value)
    if not fields or len(fields) != len(set(fields)):
        raise ValueError("cupt.fields must be non-empty and contain no duplicates")
    unknown = sorted(set(fields).difference(CUPT_FIELDS))
    if unknown:
        raise ValueError(f"cupt.fields contains unknown names: {unknown}")
    return fields


def cupt_field_weights(config: Mapping[str, Any]) -> dict[str, float]:
    value = _mapping(config, "cupt").get("field_weights", {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("cupt.field_weights must be a mapping")
    weights = {str(name): float(weight) for name, weight in value.items()}
    unknown = sorted(set(weights).difference(CUPT_FIELDS))
    if unknown:
        raise ValueError(f"cupt.field_weights contains unknown names: {unknown}")
    for name in cupt_enabled_fields(config):
        if name in weights and (
            not math.isfinite(weights[name]) or weights[name] <= 0.0
        ):
            raise ValueError(f"enabled CUPT field {name} requires a finite positive weight")
    return weights


def direct_target_lambda(config: Mapping[str, Any]) -> float:
    section = _mapping(config, "direct_source_sink")
    for key in ("lambda_direct", "lambda_support", "loss_weight", "weight"):
        if key in section:
            return float(section[key])
    return 0.05 if bool(section.get("enabled", False)) else 0.0


def ctda_radial_target_lambda(config: Mapping[str, Any]) -> float:
    section = _mapping(config, "ctda")
    for key in (
        "lambda_radial_distillation",
        "radial_distillation_weight",
        "lambda_radial",
    ):
        if key in section:
            return float(section[key])
    return 0.0


def ctda_configuration_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    section = _mapping(config, "ctda")
    enabled = section.get("enabled", False)
    if type(enabled) is not bool:
        raise TypeError("ctda.enabled must be a boolean")
    variant = normalize_ctda_variant(section.get("variant", "polar_outward"))
    direction = normalize_radial_direction(
        section.get("radial_direction", "outward")
    )
    radial_weight = ctda_radial_target_lambda(config)
    if not math.isfinite(radial_weight) or radial_weight < 0.0:
        raise ValueError("ctda radial distillation weight must be finite and non-negative")
    if radial_weight > 0.0 and variant != "polar_outward":
        raise ValueError(
            "radial distillation is defined only for ctda.variant=polar_outward"
        )
    if direction == "reversed" and variant != "polar_outward":
        raise ValueError(f"ctda.variant={variant} has no radial geometry to reverse")
    if not enabled:
        control_id = "disabled"
    elif direction == "reversed":
        control_id = "R4-reverse"
    elif variant == "residual_conv":
        control_id = "A0"
    elif variant == "generic_deform":
        control_id = "A1"
    elif radial_weight > 0.0:
        control_id = "A3"
    else:
        control_id = "A2"
    return {
        "enabled": enabled,
        "control_id": control_id,
        "variant": variant,
        "radial_direction": direction,
        "radial_counterfactual": (
            "sampling_geometry_reversed" if direction == "reversed" else "none"
        ),
        "radial_distillation": radial_weight > 0.0,
        "lambda_radial_distillation": float(radial_weight),
    }


def cupt_weight_for_step(target_lambda: float, step: int, warmup_steps: int) -> float:
    target = float(target_lambda)
    if not math.isfinite(target) or target < 0.0 or target > MAX_LAMBDA_CUPT:
        raise ValueError(
            f"lambda_cupt must be finite and lie in [0, {MAX_LAMBDA_CUPT}]"
        )
    if int(step) != step or step < 0:
        raise ValueError("step must be a non-negative integer")
    if int(warmup_steps) != warmup_steps or warmup_steps < 0:
        raise ValueError("warmup_steps must be a non-negative integer")
    if warmup_steps == 0:
        return target
    progress = min(float(step) / float(warmup_steps), 1.0)
    return min(target * progress, MAX_LAMBDA_CUPT)


def validate_module_flags(
    config: Mapping[str, Any], *, for_training: bool = True
) -> ModuleFlags:
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    experiment = _mapping(config, "experiment")
    seed = experiment.get("seed")
    if type(seed) is not int:
        raise TypeError("experiment.seed must be one integer")
    if "seeds" in experiment:
        raise ValueError("exactly one experiment.seed is supported")

    data = _mapping(config, "data")
    augmentation = data.get("augmentation", {})
    if augmentation is not None and not isinstance(augmentation, Mapping):
        raise TypeError("data.augmentation must be a mapping")
    augmentation_profile = normalize_augmentation_profile(
        data.get("augmentation_profile")
    )
    augmentation_profile_settings(augmentation_profile, augmentation)
    freeze_bn_running_stats = _mapping(config, "train").get(
        "freeze_bn_running_stats", False
    )
    if type(freeze_bn_running_stats) is not bool:
        raise TypeError("train.freeze_bn_running_stats must be a boolean")

    radial_weight = ctda_radial_target_lambda(config)
    if not math.isfinite(radial_weight) or radial_weight < 0.0:
        raise ValueError("ctda radial distillation weight must be finite and non-negative")
    local_regularization = _number(
        _mapping(config, "ctda"),
        ("local_regularization", "radial_local_regularization"),
        0.01,
        float,
    )
    if not math.isfinite(local_regularization) or local_regularization < 0.0:
        raise ValueError("ctda local regularization must be finite and non-negative")
    ctda_configuration_identity(config)
    flags = ModuleFlags(
        cupt=_enabled(config, "cupt"),
        dch=_enabled(config, "dch"),
        ctda=_enabled(config, "ctda"),
        direct_source_sink=_enabled(config, "direct_source_sink"),
        ctda_radial=radial_weight > 0.0,
    )
    if flags.direct_source_sink and (flags.cupt or flags.dch or flags.ctda):
        raise ValueError(
            "direct_source_sink cannot enable CUPT, DCH, or CTDA in the same arm"
        )
    if flags.ctda_radial and not flags.ctda:
        raise ValueError("radial distillation requires CTDA to be enabled")
    direct_weight = direct_target_lambda(config)
    if not math.isfinite(direct_weight) or direct_weight < 0.0:
        raise ValueError("direct source/sink weight must be finite and non-negative")
    if flags.direct_source_sink and direct_weight <= 0.0:
        raise ValueError("enabled direct_source_sink requires a positive loss weight")
    if flags.cupt:
        cupt_weight_for_step(_cupt_target_lambda(config), 0, 0)
        cupt_enabled_fields(config)
        cupt_field_weights(config)
    if flags.dch:
        dch = _mapping(config, "dch")
        for unavailable in ("use_curl", "use_connection"):
            requested = dch.get(unavailable, False)
            if type(requested) is not bool:
                raise TypeError(f"dch.{unavailable} must be a boolean")
            if requested:
                raise ValueError(f"dch.{unavailable} must remain false")
        for canonical, aliases in (
            (
                "lambda_occupancy",
                ("lambda_occupancy", "occupancy_weight", "lambda_flow", "flow_weight"),
            ),
            (
                "lambda_magnitude",
                ("lambda_magnitude", "magnitude_weight", "lambda_flow", "flow_weight"),
            ),
            ("lambda_div", ("lambda_div", "div_weight")),
        ):
            value = _number(dch, aliases, 0.0, float)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"dch.{canonical} must be finite and non-negative")
        negative_ratio = _number(
            dch, ("negative_positive_ratio", "max_negative_ratio"), 3.0, float
        )
        if not math.isfinite(negative_ratio) or not 0.0 < negative_ratio <= 3.0:
            raise ValueError("dch.negative_positive_ratio must lie in (0, 3]")
        validate_dch_config(dch, require_flow_scale=False)

    if for_training and flags.requires_prior:
        cache_profiles = {
            IDENTITY_PROFILE,
            SONAR_PHOTO_PROFILE,
            SONAR_GLOBAL_SYNC_PROFILE,
        }
        direct_profiles = {
            IDENTITY_PROFILE,
            SONAR_PHOTO_PROFILE,
            SONAR_GLOBAL_SYNC_PROFILE,
        }
        permitted = cache_profiles if flags.requires_cache else direct_profiles
        if augmentation_profile not in permitted:
            raise ValueError("selected augmentation profile is not valid for this arm")
    if for_training and flags.requires_cache:
        for split in ("train", "val"):
            if _cache_root_for_split(config, split) is None:
                raise ValueError(f"cache root is required for {split}")
    if for_training and flags.direct_source_sink:
        for split in ("train", "val"):
            if _cache_root_for_split(config, split) is None:
                raise ValueError(f"compact cache root is required for {split}")
    return flags


def validate_resolved_dch_target(config: Mapping[str, Any]) -> None:
    if _enabled(config, "dch"):
        validate_dch_config(_mapping(config, "dch"), require_flow_scale=True)


def _validate_fixed_model_settings(config: Mapping[str, Any]) -> None:
    model = _mapping(config, "model")
    expected_model = {
        "segmentor": "UPerNet",
        "encoder": "resnet50_deep_stem_3x3x3",
        "encoder_layers": [3, 4, 6, 3],
        "fpn_channels": 256,
        "ppm_bins": [1, 2, 3, 6],
        "c4_channels": 1024,
        "output_align_corners": True,
    }
    for key, expected in expected_model.items():
        if key in model and model[key] != expected:
            raise ValueError(f"model.{key} must equal {expected!r}")
    initialization = _mapping(config, "initialization")
    expected_initialization = {
        "encoder_policy": "exact_full_encoder_allow_missing_bn_counters",
        "decoder_conv": "kaiming_normal_default",
        "decoder_batchnorm_weight": 1.0,
        "decoder_batchnorm_bias": 0.0001,
    }
    for key, expected in expected_initialization.items():
        if key in initialization and initialization[key] != expected:
            raise ValueError(f"initialization.{key} must equal {expected!r}")


def build_model(
    config: Mapping[str, Any],
    *,
    segmentor: nn.Module | None = None,
    c4_module: nn.Module | None = None,
    for_training: bool = True,
) -> CAPFLSModel:
    _validate_fixed_model_settings(config)
    flags = validate_module_flags(config, for_training=for_training)
    data = _mapping(config, "data")
    if segmentor is None:
        initialization = _mapping(config, "initialization")
        # Deployment checkpoints already contain every encoder parameter.
        encoder_checkpoint = (
            initialization.get("encoder_checkpoint") if for_training else None
        )
        segmentor = build_user_upernet(
            int(data.get("num_classes", 12)),
            initialize=True,
            imagenet_encoder_path=(
                workspace_path(str(encoder_checkpoint))
                if encoder_checkpoint
                else None
            ),
        )

    cupt_module: CUPTHead | None = None
    direct_module: DirectSourceSinkHead | None = None
    dch_module: DCHReg | None = None
    if for_training and flags.cupt:
        section = _mapping(config, "cupt")
        cupt_module = CUPTHead(
            in_channels=_number(section, ("in_channels",), 1024, int),
            hidden_channels=_number(
                section, ("hidden_channels", "embed_channels", "hidden"), 128, int
            ),
            groups=_number(section, ("groups",), 8, int),
            enabled=True,
        )
    if for_training and flags.direct_source_sink:
        section = _mapping(config, "direct_source_sink")
        direct_module = DirectSourceSinkHead(
            in_channels=_number(section, ("in_channels",), 1024, int),
            hidden_channels=_number(
                section, ("hidden_channels", "embed_channels", "hidden"), 128, int
            ),
            groups=_number(section, ("groups",), 8, int),
            enabled=True,
        )
    if for_training and flags.dch:
        section = _mapping(config, "dch")
        dch_module = DCHReg(
            in_channels=_number(section, ("in_channels",), 1024, int),
            embed_channels=_number(
                section, ("embed_channels", "hidden_channels"), 32, int
            ),
            enabled=True,
            lambda_flow=_number(
                section, ("lambda_flow", "flow_weight"), 0.05, float
            ),
            lambda_occupancy=_number(
                section,
                ("lambda_occupancy", "occupancy_weight", "lambda_flow", "flow_weight"),
                0.05,
                float,
            ),
            lambda_magnitude=_number(
                section,
                ("lambda_magnitude", "magnitude_weight", "lambda_flow", "flow_weight"),
                0.05,
                float,
            ),
            lambda_div=_number(section, ("lambda_div", "div_weight"), 0.02, float),
            negative_positive_ratio=_number(
                section, ("negative_positive_ratio", "max_negative_ratio"), 3.0, float
            ),
            eps_flow=_number(section, ("eps_flow",), 1e-6, float),
            flow_scale=_number(section, ("flow_scale",), 1.0, float),
            occupancy_threshold=_number(
                section,
                ("occupancy_threshold",),
                DCH_OCCUPANCY_THRESHOLD,
                float,
            ),
            use_curl=bool(section.get("use_curl", False)),
            use_connection=bool(section.get("use_connection", False)),
        )

    ctda_module: nn.Module | None = None
    ctda_identity = ctda_configuration_identity(config)
    if flags.ctda:
        section = _mapping(config, "ctda")
        ctda_module = build_ctda_adapter(
            variant=str(ctda_identity["variant"]),
            channels=_number(section, ("channels", "in_channels"), 1024, int),
            hidden_channels=_number(
                section, ("hidden_channels", "hidden"), 128, int
            ),
            groups=_number(section, ("groups", "offset_groups"), 8, int),
            enabled=True,
            max_learned_offset=_number(
                section, ("max_learned_offset",), 2.0, float
            ),
            causal_shift=_number(section, ("causal_shift",), 0.25, float),
            residual_scale=_number(
                section, ("residual_scale", "gamma"), 1.0, float
            ),
            radial_init_logit=_number(
                section, ("radial_init_logit",), -4.0, float
            ),
            radial_direction=str(ctda_identity["radial_direction"]),
        )
    fixed_ctda_geometry = None
    if flags.ctda and ctda_identity["variant"] == "polar_outward":
        fixed_ctda_geometry = _mapping(_mapping(config, "ctda"), "geometry") or None
    model = CAPFLSModel(
        segmentor,
        cupt_head=cupt_module,
        direct_source_sink_head=direct_module,
        dch=dch_module,
        ctda=ctda_module,
        c4_module=c4_module,
        ctda_geometry=fixed_ctda_geometry,
        strict_shape_contract=bool(
            _mapping(config, "model").get("strict_shape_contract", False)
        ),
    )
    model.encoder_initialization_metadata = getattr(
        segmentor, "cap_fls_metadata", {}
    ).get("encoder_initialization")
    return model


@torch.inference_mode()
def ctda_on_off_logit_diagnostic(
    model: CAPFLSModel, images: torch.Tensor
) -> dict[str, torch.Tensor]:
    if not isinstance(model, CAPFLSModel) or model.ctda is None:
        raise ValueError("CTDA ON/OFF diagnostic requires an enabled adapter")
    if not hasattr(model.ctda, "enabled") or not bool(model.ctda.enabled):
        raise ValueError("CTDA ON/OFF diagnostic requires CTDA to start enabled")
    was_training = model.training
    model.eval()
    try:
        on_logits = model(images, prior=None, geometry=None, return_aux=False)
        model.ctda.enabled = False
        try:
            off_logits = model(images, prior=None, geometry=None, return_aux=False)
        finally:
            model.ctda.enabled = True
    finally:
        model.train(was_training)
    if not isinstance(on_logits, torch.Tensor) or not isinstance(
        off_logits, torch.Tensor
    ):
        raise TypeError("CTDA ON/OFF forwards must return segmentation logits")
    if on_logits.shape != off_logits.shape:
        raise RuntimeError("CTDA ON/OFF logits have different shapes")
    difference = on_logits - off_logits
    absolute = difference.abs()
    return {
        "on_logits": on_logits,
        "off_logits": off_logits,
        "difference": difference,
        "mean_abs_logit_difference": absolute.mean(),
        "max_abs_logit_difference": absolute.max(),
        "changed_logit_fraction": difference.ne(0).to(difference.dtype).mean(),
    }


def set_augmentation_epoch(loader: DataLoader, epoch: int) -> None:
    dataset_setter = getattr(loader.dataset, "set_epoch", None)
    if callable(dataset_setter):
        dataset_setter(int(epoch))
    sampler_setter = getattr(loader.sampler, "set_epoch", None)
    if callable(sampler_setter):
        sampler_setter(int(epoch))


def _scalar_loss(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise TypeError(f"{name} must be a scalar torch.Tensor")
    if not bool(torch.isfinite(value.detach()).all()):
        raise FloatingPointError(f"{name} is NaN or Inf")
    return value


def _compose_losses(
    seg_loss: torch.Tensor,
    cupt_loss: torch.Tensor | None = None,
    dch_loss: torch.Tensor | None = None,
    *,
    lambda_cupt: float = 0.0,
    direct_loss: torch.Tensor | None = None,
    ctda_radial_loss: torch.Tensor | None = None,
    lambda_direct: float = 0.0,
    lambda_ctda_radial: float = 0.0,
) -> torch.Tensor:
    total = _scalar_loss("seg_loss", seg_loss)
    cupt_weight = cupt_weight_for_step(lambda_cupt, 0, 0)
    if cupt_loss is None:
        if cupt_weight != 0.0:
            raise ValueError("non-zero lambda_cupt requires cupt_loss")
    else:
        total = total + cupt_weight * _scalar_loss("cupt_loss", cupt_loss)
    if dch_loss is not None:
        total = total + _scalar_loss("dch_loss", dch_loss)
    for name, value, raw_weight in (
        ("direct_loss", direct_loss, lambda_direct),
        ("ctda_radial_loss", ctda_radial_loss, lambda_ctda_radial),
    ):
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"{name} weight must be finite and non-negative")
        if value is None:
            if weight != 0.0:
                raise ValueError(f"non-zero {name} weight requires {name}")
            continue
        total = total + weight * _scalar_loss(name, value)
    return total


def _require_valid_prior(
    prior: Mapping[str, Any], *, require_dch_flow: bool
) -> torch.Tensor:
    if "valid" not in prior:
        raise ValueError("cached prior batch lacks valid flags")
    valid = torch.as_tensor(prior["valid"], dtype=torch.bool)
    if valid.numel() == 0 or valid.ndim > 1:
        raise ValueError(
            "cached prior valid flags must be a non-empty scalar/[B] boolean vector"
        )
    if not isinstance(prior.get("geometry"), Mapping):
        raise ValueError("cached prior batch lacks transformed sonar geometry")
    if require_dch_flow and "radial_edge_flow" not in prior:
        raise ValueError("DCH training requires dataset-derived radial_edge_flow")
    if require_dch_flow and "dch_valid" in prior:
        dch_valid = torch.as_tensor(prior["dch_valid"], dtype=torch.bool)
        if dch_valid.numel() != valid.numel() or dch_valid.ndim > 1:
            raise ValueError("cached dch_valid flags must align with prior valid flags")
    return valid.reshape(-1)


def _require_direct_prior(prior: Mapping[str, Any]) -> torch.Tensor:
    required = (
        "valid",
        "fan_mask",
        "source_support_target",
        "source_support_target_valid_mask",
        "sink_support_target",
        "sink_support_target_valid_mask",
    )
    missing = [name for name in required if name not in prior]
    if missing:
        raise ValueError(f"direct source/sink prior is missing fields: {missing}")
    valid = torch.as_tensor(prior["valid"], dtype=torch.bool)
    if valid.numel() == 0 or valid.ndim > 1:
        raise ValueError(
            "direct source/sink valid flags must be a non-empty scalar/[B] vector"
        )
    return valid.reshape(-1)


def _observer_prior_for_model(
    prior: Mapping[str, Any] | None, flags: ModuleFlags
) -> Mapping[str, Any] | None:
    if prior is None or not (flags.cupt or flags.dch):
        return None
    shape_keys = ("dch_feature_hw", "transform")
    observer = {key: prior[key] for key in shape_keys if key in prior}
    if not flags.dch:
        return observer
    allowed = (
        "radial_edge_flow",
        "edge_flow",
        "fan_mask",
        "valid",
        "relation_valid",
        "valid_empty",
        "aux_invalid",
        "dch_path_length",
        "dch_path_steps_total",
        "dch_relation_path_count",
        "dch_mass_weighted_path_length",
        "dch_transport_relation_count",
        "dch_represented_relation_count",
        "dch_collapsed_relation_count",
        "dch_unreachable_relation_count",
        "dch_positive_representable",
    )
    observer.update({key: prior[key] for key in allowed if key in prior})
    if "dch_valid" in prior:
        observer["valid"] = prior["dch_valid"]
    return observer


def _ctda_mechanism_components(
    aux: Mapping[str, torch.Tensor], reference: torch.Tensor
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    scalar_names = (
        "residual_to_input_norm",
        "offset_mean",
        "offset_p95",
        "offset_saturation_ratio",
        "invalid_sampling_ratio",
        "output_projection_norm",
        "fan_coverage",
    )
    for name in scalar_names:
        if name not in aux:
            raise KeyError(f"CTDA auxiliary payload is missing {name}")
        value = torch.as_tensor(
            aux[name], device=reference.device, dtype=reference.dtype
        )
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"CTDA mechanism statistic {name} is non-finite")
        result[f"ctda_{name}"] = value.mean()

    for name in ("radial_direction_sign", "wrong_direction_sampling_ratio"):
        if name not in aux:
            continue
        value = torch.as_tensor(
            aux[name], device=reference.device, dtype=reference.dtype
        )
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"CTDA mechanism statistic {name} is non-finite")
        result[f"ctda_{name}"] = value.mean()

    spatial_summaries = {
        "radial_offset_abs_mean": ("radial_offset", "abs_mean"),
        "radial_offset_abs_p95": ("radial_offset", "abs_p95"),
        "signed_radial_offset_mean": ("signed_radial_offset", "mean"),
        "tangential_offset_abs_mean": ("tangential_offset", "abs_mean"),
        "tangential_offset_abs_p95": ("tangential_offset", "abs_p95"),
        "causal_offset_abs_mean": ("causal_offset", "abs_mean"),
        "causal_gate_mean": ("causal_gate", "mean"),
        "generic_offset_dy_abs_mean": ("offset_dy", "abs_mean"),
        "generic_offset_dx_abs_mean": ("offset_dx", "abs_mean"),
        "modulation_mask_mean": ("modulation_mask", "mean"),
        "modulation_mask_std": ("modulation_mask", "std"),
        "residual_abs_mean": ("residual", "abs_mean"),
    }
    for output_name, (source_name, reduction) in spatial_summaries.items():
        if source_name not in aux:
            if source_name == "residual":
                raise KeyError("CTDA auxiliary payload is missing residual")
            continue
        value = aux[source_name]
        if not isinstance(value, torch.Tensor) or not bool(
            torch.isfinite(value).all()
        ):
            raise FloatingPointError(
                f"CTDA mechanism tensor {source_name} is non-finite"
            )
        if reduction == "abs_mean":
            reduced = value.abs().mean()
        elif reduction == "abs_p95":
            reduced = torch.quantile(value.detach().float().abs(), 0.95).to(
                dtype=value.dtype
            )
        elif reduction == "std":
            reduced = value.float().std(unbiased=False).to(dtype=value.dtype)
        else:
            reduced = value.mean()
        result[f"ctda_{output_name}"] = reduced
    return result


def compute_training_losses(
    model: CAPFLSModel,
    images: torch.Tensor,
    target: torch.Tensor,
    prior: Mapping[str, Any] | None,
    criterion: SegmentationLoss,
    flags: ModuleFlags,
    *,
    lambda_cupt: float,
    lambda_direct: float = 0.0,
    lambda_ctda_radial: float = 0.0,
    ctda_local_regularization: float = 0.01,
    cupt_fields: Sequence[str] | None = None,
    cupt_weights: Mapping[str, float] | None = None,
    cupt_negative_positive_ratio: float = 3.0,
    per_sample_diagnostics: dict[str, Mapping[str, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    if flags.requires_prior and prior is None:
        raise ValueError("enabled prior supervision requires a validated prior batch")
    if flags.requires_cache:
        assert prior is not None
        _require_valid_prior(prior, require_dch_flow=flags.dch)
    elif flags.direct_source_sink:
        assert prior is not None
        _require_direct_prior(prior)
    geometry = prior.get("geometry") if isinstance(prior, Mapping) else None
    output = model(
        images,
        prior=_observer_prior_for_model(prior, flags),
        geometry=geometry,
        return_aux=flags.requires_prior or flags.ctda,
    )
    if isinstance(output, CAPFLSOutput):
        logits = output.logits
    elif isinstance(output, torch.Tensor):
        logits = output
    else:
        raise TypeError("CAPFLSModel returned an unsupported output")
    seg_loss, seg_parts = criterion(logits, target)
    cupt_value: torch.Tensor | None = None
    dch_value: torch.Tensor | None = None
    direct_value: torch.Tensor | None = None
    ctda_radial_value: torch.Tensor | None = None
    components = {f"seg_{name}": value for name, value in seg_parts.items()}
    components["seg"] = seg_loss
    if isinstance(prior, Mapping) and "valid" in prior:
        prior_valid = torch.as_tensor(
            prior["valid"], device=seg_loss.device, dtype=torch.bool
        ).reshape(-1)
        components["prior_valid_count"] = prior_valid.sum().to(dtype=seg_loss.dtype)
        components["prior_invalid_count"] = (~prior_valid).sum().to(
            dtype=seg_loss.dtype
        )
        for flag_name in (
            "relation_valid",
            "valid_empty",
            "aux_invalid",
            "dch_valid",
        ):
            if flag_name in prior:
                flag = torch.as_tensor(
                    prior[flag_name], device=seg_loss.device, dtype=torch.bool
                ).reshape(-1)
                if flag.numel() != prior_valid.numel():
                    raise ValueError(
                        f"prior flag {flag_name} does not align with valid batch"
                    )
                components[f"prior_{flag_name}_count"] = flag.sum().to(
                    dtype=seg_loss.dtype
                )
    else:
        components["prior_valid_count"] = seg_loss.detach() * 0.0
        components["prior_invalid_count"] = seg_loss.detach() * 0.0

    if flags.cupt:
        if (
            not isinstance(output, CAPFLSOutput)
            or output.cupt_prediction is None
            or prior is None
        ):
            raise RuntimeError("enabled CUPT did not produce its training-only prediction")
        cupt_value, cupt_parts = loss_cupt(
            output.cupt_prediction,
            prior,
            fan_mask=prior.get("fan_mask"),
            enabled_fields=cupt_fields,
            field_weights=cupt_weights,
            negative_positive_ratio=cupt_negative_positive_ratio,
        )
        components["cupt"] = cupt_value
        components.update(
            {f"cupt_{name}": value for name, value in cupt_parts.items()}
        )
        if per_sample_diagnostics is not None:
            per_sample_diagnostics["cupt"] = cupt_epoch_diagnostics(
                output.cupt_prediction,
                prior,
                fan_mask=prior.get("fan_mask"),
                enabled_fields=cupt_fields,
            )
    if flags.dch:
        if not isinstance(output, CAPFLSOutput) or output.dch_result is None:
            raise RuntimeError("enabled DCH did not produce its training-only result")
        dch_value = output.dch_result.loss
        components.update(
            {
                "dch": dch_value,
                "dch_occupancy": output.dch_result.occupancy_loss,
                "dch_magnitude": output.dch_result.magnitude_loss,
                "dch_flow": output.dch_result.flow_loss,
                "dch_divergence": output.dch_result.divergence_loss,
            }
        )
        for name, value in output.dch_result.diagnostics.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"DCH diagnostic {name} must be a tensor")
            components[f"dch_{name}"] = value.to(dtype=seg_loss.dtype).mean()
        if per_sample_diagnostics is not None:
            per_sample_diagnostics["dch"] = {
                name: value.detach()
                for name, value in output.dch_result.diagnostics.items()
            }
            dch_result = output.dch_result
            occupancy_edge = dch_result.occupancy_supervision
            positive_edge = dch_result.target_occupancy & occupancy_edge
            flow_active_edge = dch_result.edge_weight.gt(0)
            node_count = int(dch_result.target_divergence.shape[1])
            active_node_degree = torch.zeros_like(
                dch_result.target_divergence, dtype=torch.int64
            )
            active_node_degree.scatter_add_(
                1, dch_result.edge_src, flow_active_edge.to(torch.int64)
            )
            active_node_degree.scatter_add_(
                1, dch_result.edge_dst, flow_active_edge.to(torch.int64)
            )
            active_node = active_node_degree.gt(0)
            per_sample_diagnostics["dch_runtime"] = {
                "occupancy_score": dch_result.predicted_occupancy[
                    occupancy_edge
                ].detach(),
                "occupancy_label": dch_result.target_occupancy[
                    occupancy_edge
                ].detach(),
                "positive_predicted_magnitude": dch_result.predicted_magnitude[
                    positive_edge
                ].detach(),
                "positive_target_magnitude": dch_result.target_magnitude[
                    positive_edge
                ].detach(),
                "active_divergence_absolute_error": (
                    dch_result.predicted_divergence - dch_result.target_divergence
                ).abs()[active_node].detach(),
                "occupancy_supervised_edge_count": occupancy_edge.sum()
                .detach()
                .reshape(1),
                "active_edge_count": flow_active_edge.sum().detach().reshape(1),
                "positive_edge_count": positive_edge.sum().detach().reshape(1),
                "candidate_edge_count": dch_result.diagnostics[
                    "candidate_edges"
                ].sum().detach().reshape(1),
                "raw_support_edge_count": dch_result.diagnostics[
                    "raw_support_edges"
                ].sum().detach().reshape(1),
                "thresholded_positive_edge_count": dch_result.diagnostics[
                    "positive_edges"
                ].sum().detach().reshape(1),
                "active_node_count": active_node.sum().detach().reshape(1),
                "node_count": dch_result.target_divergence.new_tensor([node_count]),
            }
    if flags.direct_source_sink:
        if (
            not isinstance(output, CAPFLSOutput)
            or output.direct_source_sink_prediction is None
            or prior is None
        ):
            raise RuntimeError(
                "enabled direct source/sink arm did not produce its training-only prediction"
            )
        direct_value, direct_parts = loss_direct_source_sink(
            output.direct_source_sink_prediction,
            prior,
            fan_mask=prior.get("fan_mask"),
        )
        components["direct_source_sink"] = direct_value
        components.update(
            {
                f"direct_source_sink_{name}": value
                for name, value in direct_parts.items()
            }
        )
    if flags.ctda:
        if not isinstance(output, CAPFLSOutput) or output.ctda_aux is None:
            raise RuntimeError("enabled CTDA did not expose its auxiliary payload")
        components.update(_ctda_mechanism_components(output.ctda_aux, seg_loss))
        if per_sample_diagnostics is not None:
            per_sample_diagnostics["ctda_runtime"] = {
                f"{name}_abs": output.ctda_aux[name].detach().abs()
                for name in ("radial_offset", "tangential_offset")
                if name in output.ctda_aux
            }
    if flags.ctda_radial:
        if (
            prior is None
            or not isinstance(output, CAPFLSOutput)
            or output.ctda_aux is None
        ):
            raise RuntimeError("CTDA radial distillation requires cache targets and aux")
        ctda_radial_value, radial_parts = loss_ctda_radial(
            output.ctda_aux,
            prior,
            local_regularization=float(ctda_local_regularization),
        )
        components["ctda_radial"] = ctda_radial_value
        components.update(
            {f"ctda_radial_{name}": value for name, value in radial_parts.items()}
        )
    total = _compose_losses(
        seg_loss,
        cupt_value,
        dch_value,
        lambda_cupt=lambda_cupt if flags.cupt else 0.0,
        direct_loss=direct_value,
        ctda_radial_loss=ctda_radial_value,
        lambda_direct=lambda_direct if flags.direct_source_sink else 0.0,
        lambda_ctda_radial=lambda_ctda_radial if flags.ctda_radial else 0.0,
    )
    components["weighted_cupt"] = (
        cupt_value * float(lambda_cupt)
        if cupt_value is not None
        else seg_loss.detach() * 0.0
    )
    components["weighted_direct_source_sink"] = (
        direct_value * float(lambda_direct)
        if direct_value is not None
        else seg_loss.detach() * 0.0
    )
    components["weighted_ctda_radial"] = (
        ctda_radial_value * float(lambda_ctda_radial)
        if ctda_radial_value is not None
        else seg_loss.detach() * 0.0
    )
    components["total"] = total
    if per_sample_diagnostics is not None and isinstance(output, CAPFLSOutput):
        unit_auxiliary = seg_loss.new_zeros(())
        for auxiliary in (cupt_value, dch_value, direct_value, ctda_radial_value):
            if auxiliary is not None:
                unit_auxiliary = unit_auxiliary + auxiliary
        per_sample_diagnostics["gradient_probe"] = {
            "c4": output.c4,
            "seg_loss": seg_loss,
            "effective_aux_loss": total - seg_loss,
            "unit_aux_loss": unit_auxiliary,
        }
    return total, components, logits


__all__ = [
    "ModuleFlags",
    "autocast_context",
    "build_model",
    "compute_training_losses",
    "ctda_configuration_identity",
    "ctda_on_off_logit_diagnostic",
    "ctda_radial_target_lambda",
    "cupt_enabled_fields",
    "cupt_field_weights",
    "cupt_weight_for_step",
    "direct_target_lambda",
    "learning_rate_for_step",
    "set_augmentation_epoch",
    "set_optimizer_lr",
    "set_seed",
    "validate_module_flags",
    "validate_resolved_dch_target",
]
