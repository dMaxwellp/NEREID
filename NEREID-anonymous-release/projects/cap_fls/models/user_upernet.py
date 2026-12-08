"""Isolated loader for the bundled UPerNet implementation.

The source tree is loaded under a private package name so it cannot collide with
the unrelated ``source/current_project/nets`` package.
"""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from projects.cap_fls.paths import USER_UPERNET_ROOT


_PRIVATE_PACKAGE = "_cap_fls_user_upernet"


def _load_uhrnet_class():
    if not USER_UPERNET_ROOT.is_dir():
        raise FileNotFoundError(f"User UPerNet source is missing: {USER_UPERNET_ROOT}")
    if _PRIVATE_PACKAGE not in sys.modules:
        package = types.ModuleType(_PRIVATE_PACKAGE)
        package.__path__ = [str(USER_UPERNET_ROOT)]
        package.__package__ = _PRIVATE_PACKAGE
        sys.modules[_PRIVATE_PACKAGE] = package
    module = importlib.import_module(f"{_PRIVATE_PACKAGE}.nets.uhrnet")
    return module.UHRnet


@torch.no_grad()
def kaiming_weights_init(model: nn.Module) -> None:
    """Apply the original CSAILVision UPerNet decoder initialization.

    This intentionally follows ``ModelBuilder.weights_init``: Conv2d weights
    use the default Kaiming-normal policy, while BatchNorm2d affine parameters
    are weight=1 and bias=1e-4.  Convolution biases are left at their constructor
    values because the official initializer does not modify them.
    """

    def initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.constant_(module.bias, 1e-4)

    model.apply(initialize)


def _initialize_user_upernet_non_encoder(model: nn.Module) -> tuple[str, ...]:
    """Initialize only original UPerNet PPM/FPN/fusion/parsing modules.

    CUPT, DCH and CTDA are constructed later by CAP-FLS and are deliberately
    outside this traversal, so their mechanism-specific initializers remain
    untouched.
    """

    try:
        named_modules = (
            ("ppm", model.backbone.ppm),
            ("fpn", model.backbone.fpn),
            ("fuse", model.backbone.fuse),
            ("seg", model.backbone.seg),
            ("out", model.backbone.out),
            ("head", model.head),
        )
    except AttributeError as exc:
        raise TypeError("bundled UPerNet does not expose the required decoder modules") from exc
    for _, module in named_modules:
        kaiming_weights_init(module)
    return tuple(name for name, _ in named_modules)


@torch.no_grad()
def load_csail_resnet50_encoder(
    model: nn.Module, checkpoint_path: str | Path
) -> dict[str, object]:
    """Load the matching CSAILVision ImageNet ResNet-50 encoder exactly."""

    path = Path(checkpoint_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping) and isinstance(payload.get("state_dict"), Mapping):
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping):
        raise TypeError("ImageNet checkpoint must contain a state_dict mapping")
    source = {
        str(key).removeprefix("module."): value
        for key, value in payload.items()
        if isinstance(value, torch.Tensor)
    }
    encoder = model.backbone.backbone
    target = encoder.state_dict()
    parameter_names = {name for name, _ in encoder.named_parameters()}
    loaded: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    missing_bn_counters: list[str] = []
    incompatible: list[dict[str, object]] = []
    loaded_parameter_numel = 0
    for target_key, target_value in target.items():
        if target_key not in source:
            if target_key.endswith(".num_batches_tracked"):
                # The 2019 checkpoint predates this BatchNorm bookkeeping
                # tensor.  It has no learned value and correctly starts at 0.
                missing_bn_counters.append(target_key)
            else:
                missing.append(target_key)
            continue
        source_value = source[target_key]
        if tuple(source_value.shape) != tuple(target_value.shape):
            incompatible.append(
                {
                    "target": target_key,
                    "target_shape": list(target_value.shape),
                    "source_shape": list(source_value.shape),
                }
            )
            continue
        loaded[target_key] = source_value.to(dtype=target_value.dtype)
        if target_key in parameter_names:
            loaded_parameter_numel += int(target_value.numel())
    if missing or incompatible:
        raise RuntimeError(
            "CSAILVision ResNet-50 checkpoint does not exactly match the encoder: "
            f"missing={missing}, incompatible={incompatible}"
        )
    total_parameter_numel = sum(int(value.numel()) for value in encoder.parameters())
    loaded_fraction = loaded_parameter_numel / max(total_parameter_numel, 1)
    if loaded_fraction != 1.0:
        raise RuntimeError(
            "not every encoder parameter was loaded from CSAILVision ResNet-50: "
            f"{loaded_fraction:.3%}"
        )
    target.update(loaded)
    encoder.load_state_dict(target, strict=True)
    ignored_checkpoint_keys = sorted(set(source).difference(target))
    return {
        "source": "csailvision_resnet50_imagenet",
        "architecture": "csailvision_resnet50_deep_stem_3x3x3",
        "checkpoint": str(path),
        "policy": "exact_full_encoder_allow_missing_bn_counters",
        "loaded_state_tensors": len(loaded),
        "loaded_parameter_numel": loaded_parameter_numel,
        "total_encoder_parameter_numel": total_parameter_numel,
        "loaded_parameter_fraction": loaded_fraction,
        "missing_bn_counters": missing_bn_counters,
        "incompatible": incompatible,
        "ignored_checkpoint_keys": ignored_checkpoint_keys,
    }


def build_user_upernet(
    num_classes: int = 12,
    initialize: bool = True,
    imagenet_encoder_path: str | Path | None = None,
) -> nn.Module:
    """Build the single-RGB segmentation model without importing CASTER code."""

    model = _load_uhrnet_class()(num_classes=int(num_classes))
    initialized_modules: tuple[str, ...] = ()
    if initialize:
        initialized_modules = _initialize_user_upernet_non_encoder(model)
    encoder_initialization = (
        load_csail_resnet50_encoder(model, imagenet_encoder_path)
        if imagenet_encoder_path is not None
        else None
    )
    model.cap_fls_metadata = {  # type: ignore[attr-defined]
        "initialization": (
            "csail_upernet_decoder_kaiming_normal_bn_1_bias_1e-4"
            if initialize
            else "constructor"
        ),
        "initialized_non_encoder_modules": list(initialized_modules),
        "mechanism_initializers_touched": False,
        "encoder_initialization": encoder_initialization,
        "num_classes": int(num_classes),
    }
    return model


def get_c4_module(model: nn.Module) -> nn.Module:
    """Return the canonical C4 module (1024 channels, stride 16)."""

    try:
        return model.backbone.backbone.layer3
    except AttributeError as exc:
        raise TypeError("model does not expose the required UPerNet C4 seam") from exc
