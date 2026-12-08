"""Training-only C4 head for component-level CUPT raster supervision."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


CUPT_FIELDS = ("source", "sink", "matched", "unmatched", "offset_r", "entropy")

_TARGET_V2_KEYS = {
    "source": "source_support_target",
    "sink": "sink_support_target",
    "matched": "source_matched_fraction_target",
    "unmatched": "source_unmatched_fraction_target",
    "offset_r": "source_offset_r_target",
    "entropy": "source_entropy_target",
}


class CUPTHead(nn.Module):
    """Predict the six first-stage CUPT fields without modifying C4 itself."""

    def __init__(
        self,
        in_channels: int = 1024,
        hidden_channels: int = 128,
        groups: int = 8,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        in_channels = int(in_channels)
        hidden_channels = int(hidden_channels)
        groups = int(groups)
        if in_channels <= 0 or hidden_channels <= 0:
            raise ValueError("in_channels and hidden_channels must be positive")
        if groups <= 0 or hidden_channels % groups:
            raise ValueError("groups must divide hidden_channels")
        self.in_channels = in_channels
        self.enabled = bool(enabled)
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, len(CUPT_FIELDS), 1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if not self.enabled:
            return {}
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError(
                f"expected C4 [B,{self.in_channels},H,W], got {tuple(features.shape)}"
            )
        output = self.network(features)
        return {name: output[:, index : index + 1] for index, name in enumerate(CUPT_FIELDS)}

    @staticmethod
    def probabilities(prediction: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Convert raw head outputs into inspectable physical ranges."""

        required = set(CUPT_FIELDS)
        missing = required.difference(prediction)
        if missing:
            raise KeyError(f"prediction misses CUPT fields: {sorted(missing)}")
        return {
            "source": prediction["source"].sigmoid(),
            "sink": prediction["sink"].sigmoid(),
            "matched": prediction["matched"].sigmoid(),
            "unmatched": prediction["unmatched"].sigmoid(),
            "offset_r": prediction["offset_r"].sigmoid(),
            "entropy": prediction["entropy"].sigmoid(),
        }


def _as_map(
    value: Any,
    reference: torch.Tensor,
    name: str,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    batch_size = reference.shape[0]
    if tensor.ndim == 0:
        tensor = tensor.reshape(1, 1, 1, 1)
    elif tensor.ndim == 1 and tensor.numel() in {1, batch_size}:
        tensor = tensor.reshape(-1, 1, 1, 1)
    elif tensor.ndim == 2:
        tensor = tensor[None, None]
    elif tensor.ndim == 3:
        tensor = tensor[:, None] if tensor.shape[0] in {1, batch_size} else tensor[None]
    if tensor.ndim != 4:
        raise ValueError(f"{name} must be convertible to [B,C,H,W], got {tuple(tensor.shape)}")
    if tensor.shape[0] == 1 and batch_size > 1:
        tensor = tensor.expand(batch_size, -1, -1, -1)
    if tensor.shape[0] != batch_size:
        raise ValueError(f"{name} batch {tensor.shape[0]} does not match prediction batch {batch_size}")
    if tensor.shape[1] != 1:
        tensor = tensor.mean(dim=1, keepdim=True)
    if tensor.shape[-2:] != reference.shape[-2:]:
        if mode == "nearest":
            tensor = F.interpolate(tensor, reference.shape[-2:], mode=mode)
        else:
            tensor = F.interpolate(tensor, reference.shape[-2:], mode=mode, align_corners=False)
    return tensor


def _masked_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / weight.sum().clamp_min(1e-6)


def deterministic_capped_fan_mask(
    positive_mask: torch.Tensor,
    fan_mask: torch.Tensor,
    *,
    sample_keys: Sequence[Any] | str | None = None,
    max_negative_ratio: float = 3.0,
) -> torch.Tensor:
    """Keep all positives and a deterministic capped subset of fan negatives.

    Ranking uses a stable integer permutation seeded by ``sample_keys`` rather
    than a process RNG.  A sample with no positive support returns no active
    pixels, preventing an invalid/empty target from becoming pseudo-background
    supervision.
    """

    if positive_mask.ndim != 4 or positive_mask.shape[1] != 1:
        raise ValueError("positive_mask must have shape [B,1,H,W]")
    if fan_mask.shape != positive_mask.shape:
        raise ValueError("fan_mask must have the same shape as positive_mask")
    ratio = float(max_negative_ratio)
    if not math.isfinite(ratio) or ratio < 0.0:
        raise ValueError("max_negative_ratio must be finite and non-negative")

    positive = positive_mask.to(dtype=torch.bool)
    fan = fan_mask.to(device=positive.device, dtype=torch.bool)
    if bool((positive & ~fan).any()):
        raise ValueError("positive support contains pixels outside fan_mask")
    batch_size = int(positive.shape[0])
    if sample_keys is None:
        keys: list[Any] = [""] * batch_size
    elif isinstance(sample_keys, (str, bytes)):
        keys = [sample_keys]
    else:
        keys = list(sample_keys)
    if len(keys) != batch_size:
        raise ValueError(
            f"sample_keys length {len(keys)} does not match batch size {batch_size}"
        )

    selected = positive.clone()
    prime = 2_147_483_647
    multiplier = 48_271
    for batch_index, key in enumerate(keys):
        positive_count = int(positive[batch_index].sum().item())
        if positive_count == 0:
            continue
        negative_flat = (fan[batch_index] & ~positive[batch_index]).reshape(-1)
        candidates = torch.nonzero(negative_flat, as_tuple=False).flatten()
        requested = int(math.floor(ratio * positive_count + 1e-12))
        keep_count = min(requested, int(candidates.numel()))
        if keep_count <= 0:
            continue
        seed = 0
        for offset, byte in enumerate(str(key).encode("utf-8"), start=1):
            seed = (seed + offset * int(byte)) % prime
        ranks = (candidates.to(torch.int64) * multiplier + seed) % prime
        order = torch.argsort(ranks, stable=True)[:keep_count]
        selected[batch_index].reshape(-1)[candidates[order]] = True
    return selected


def _support_loss(
    logits: torch.Tensor,
    field_target: torch.Tensor,
    field_valid: torch.Tensor,
    *,
    sample_keys: Sequence[Any] | str | None,
    max_negative_ratio: float,
) -> torch.Tensor:
    positive = field_target.gt(0.0) & field_valid
    active = deterministic_capped_fan_mask(
        positive,
        field_valid,
        sample_keys=sample_keys,
        max_negative_ratio=max_negative_ratio,
    )
    active_weight = active.to(logits.dtype)
    if not bool(active.any()):
        return logits.sum() * 0.0

    # Equalize positive and selected-negative aggregate BCE contribution per
    # sample while retaining soft component confidence as the BCE target.
    bce_weight = active_weight.clone()
    for batch_index in range(logits.shape[0]):
        positive_count = int((positive[batch_index] & active[batch_index]).sum().item())
        negative_count = int((active[batch_index] & ~positive[batch_index]).sum().item())
        if positive_count == 0:
            continue
        positive_weight = (
            negative_count / positive_count if negative_count > 0 else 1.0
        )
        bce_weight[batch_index][positive[batch_index]] *= float(positive_weight)
    bce = _masked_mean(
        F.binary_cross_entropy_with_logits(logits, field_target, reduction="none"),
        bce_weight,
    )

    probability = logits.sigmoid()
    reduce_dims = (1, 2, 3)
    intersection = (probability * field_target * active_weight).sum(dim=reduce_dims)
    denominator = (
        (probability * active_weight).sum(dim=reduce_dims)
        + (field_target * active_weight).sum(dim=reduce_dims)
    )
    dice_per_sample = 1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    sample_active = active.flatten(1).any(dim=1).to(logits.dtype)
    dice = (dice_per_sample * sample_active).sum() / sample_active.sum().clamp_min(1.0)
    return bce + dice


def loss_cupt(
    prediction: Mapping[str, torch.Tensor],
    target: Mapping[str, Any],
    *,
    fan_mask: Any = None,
    enabled_fields: Sequence[str] | None = None,
    field_weights: Mapping[str, float] | None = None,
    negative_positive_ratio: float = 3.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute target-v2 CUPT loss with independent field validity.

    Conservation mass-density maps are intentionally not accepted here.  An
    all-invalid auxiliary batch returns graph-connected zeros; segmentation is
    therefore free to retain every image while privileged losses skip only the
    fields for which supervision is unavailable.
    """

    missing = set(CUPT_FIELDS).difference(prediction)
    if missing:
        raise KeyError(f"prediction misses CUPT fields: {sorted(missing)}")
    reference = prediction["source"]
    for name in CUPT_FIELDS:
        if prediction[name].shape != reference.shape:
            raise ValueError(f"prediction field {name} shape differs from source")
    selected = tuple(CUPT_FIELDS if enabled_fields is None else enabled_fields)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("enabled_fields must be a non-empty sequence without duplicates")
    unknown = sorted(set(selected).difference(CUPT_FIELDS))
    if unknown:
        raise ValueError(f"unknown CUPT enabled fields: {unknown}")
    default_weights = {
        "source": 1.0,
        "sink": 1.0,
        "matched": 0.5,
        "unmatched": 0.5,
        "offset_r": 0.25,
        "entropy": 0.1,
    }
    configured_weights = dict(default_weights)
    if field_weights is not None:
        unknown_weights = sorted(set(field_weights).difference(CUPT_FIELDS))
        if unknown_weights:
            raise ValueError(f"unknown CUPT field weights: {unknown_weights}")
        configured_weights.update(
            {str(name): float(value) for name, value in field_weights.items()}
        )
    for name in selected:
        value = float(configured_weights[name])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"enabled CUPT field {name} requires a finite positive weight")

    valid = _as_map(target.get("valid", True), reference, "valid", mode="nearest").gt(0.5)
    selected_fan = fan_mask if fan_mask is not None else target.get("fan_mask")
    if selected_fan is None:
        raise KeyError("CUPT target is missing fan_mask")
    fan = _as_map(selected_fan, reference, "fan_mask", mode="nearest").gt(0.5)

    field_targets: dict[str, torch.Tensor] = {}
    field_masks: dict[str, torch.Tensor] = {}
    for field_name, target_key in _TARGET_V2_KEYS.items():
        if target_key not in target:
            raise KeyError(f"CUPT target-v2 is missing {target_key}")
        mask_key = f"{target_key}_valid_mask"
        if mask_key not in target:
            raise KeyError(f"CUPT target-v2 is missing {mask_key}")
        # target-v2 fields are component-wise constants. Use the same nearest
        # footprint as the validity mask at feature resolution.
        field_targets[field_name] = _as_map(
            target[target_key], reference, target_key, mode="nearest"
        ).clamp(0.0, 1.0)
        field_masks[field_name] = (
            _as_map(target[mask_key], reference, mask_key, mode="nearest").gt(0.5)
            & valid
            & fan
        )

    raw_sample_keys = target.get(
        "sample_keys", target.get("sample_id", target.get("image_ids"))
    )
    sample_keys: Sequence[Any] | str | None
    if raw_sample_keys is None or isinstance(raw_sample_keys, (str, bytes, Sequence)):
        sample_keys = raw_sample_keys
    else:
        sample_keys = None

    parts: dict[str, torch.Tensor] = {}
    for name in ("source", "sink"):
        parts[name] = (
            _support_loss(
                prediction[name],
                field_targets[name],
                field_masks[name],
                sample_keys=sample_keys,
                max_negative_ratio=float(negative_positive_ratio),
            )
            if name in selected
            else prediction[name].sum() * 0.0
        )
    for name in ("matched", "unmatched", "entropy"):
        if name in selected:
            weight = field_masks[name].to(reference.dtype)
            parts[name] = _masked_mean(
                F.smooth_l1_loss(
                    prediction[name].sigmoid(), field_targets[name], reduction="none"
                ),
                weight,
            )
        else:
            parts[name] = prediction[name].sum() * 0.0
    if "offset_r" in selected:
        offset_weight = field_masks["offset_r"].to(reference.dtype)
        # Soft-target BCE retains the exact normalized optimum without the
        # extra sigmoid-derivative suppression of SmoothL1 on tiny offsets.
        parts["offset_r"] = _masked_mean(
            F.binary_cross_entropy_with_logits(
                prediction["offset_r"], field_targets["offset_r"], reduction="none"
            ),
            offset_weight,
        )
    else:
        parts["offset_r"] = prediction["offset_r"].sum() * 0.0
    total = sum(
        (
            parts[name] * (configured_weights[name] if name in selected else 0.0)
            for name in CUPT_FIELDS
        ),
        reference.new_zeros(()),
    )
    return total, parts


@torch.no_grad()
def cupt_epoch_diagnostics(
    prediction: Mapping[str, torch.Tensor],
    target: Mapping[str, Any],
    *,
    fan_mask: Any = None,
    enabled_fields: Sequence[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Return additive scalar sufficient statistics for compact epoch logs."""

    probabilities = CUPTHead.probabilities(prediction)
    reference = prediction["source"]
    selected = tuple(CUPT_FIELDS if enabled_fields is None else enabled_fields)
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(CUPT_FIELDS):
        raise ValueError("invalid CUPT diagnostic enabled_fields")
    valid = _as_map(target.get("valid", True), reference, "valid", mode="nearest").gt(0.5)
    selected_fan = fan_mask if fan_mask is not None else target.get("fan_mask")
    if selected_fan is None:
        raise KeyError("CUPT diagnostic target is missing fan_mask")
    fan = _as_map(selected_fan, reference, "fan_mask", mode="nearest").gt(0.5)
    result: dict[str, torch.Tensor] = {}
    for name in selected:
        target_key = _TARGET_V2_KEYS[name]
        mask_key = f"{target_key}_valid_mask"
        if target_key not in target or mask_key not in target:
            raise KeyError(f"CUPT diagnostic target is missing {target_key}/{mask_key}")
        truth = _as_map(target[target_key], reference, target_key, mode="nearest").clamp(0, 1)
        active = (
            _as_map(target[mask_key], reference, mask_key, mode="nearest").gt(0.5)
            & valid
            & fan
        )
        count = active.sum().to(dtype=torch.float64)
        result[f"{name}_active_pixels"] = count
        result[f"{name}_target_positive_pixels"] = (
            truth.gt(0).logical_and(active).sum().to(dtype=torch.float64)
        )
        result[f"{name}_absolute_error_sum"] = (
            (probabilities[name] - truth).abs() * active.to(probabilities[name].dtype)
        ).sum().to(dtype=torch.float64)
    return result


__all__ = [
    "CUPT_FIELDS",
    "CUPTHead",
    "cupt_epoch_diagnostics",
    "deterministic_capped_fan_mask",
    "loss_cupt",
]
