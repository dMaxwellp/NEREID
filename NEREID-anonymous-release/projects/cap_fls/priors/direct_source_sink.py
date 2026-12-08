"""Transport-independent source/sink supervision for the R1 control.

This module intentionally has no dependency on the CUPT solver.  R1 consumes
only the guarded PairPrior component masks and component confidences, so a
caller cannot accidentally turn the simple-physics control into an OT method.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from projects.cap_fls.models.cupt_head import deterministic_capped_fan_mask


DIRECT_SOURCE_SINK_FIELDS = ("source", "sink")


def _as_numpy(value: Any, *, dtype: np.dtype | type) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _component_support(masks: np.ndarray, scores: np.ndarray) -> np.ndarray:
    target = np.zeros(masks.shape[1:], dtype=np.float32)
    for mask, score in zip(masks, scores):
        if np.any(mask):
            target[mask] = np.maximum(target[mask], np.float32(score))
    return target


def build_direct_source_sink_target(pair_prior: Any) -> dict[str, Any]:
    """Build the complete R1 payload directly from a guarded PairPrior.

    The returned mapping deliberately contains no coupling, matching,
    displacement, entropy, or solver fields.  Input validation remains the
    loader's responsibility; this function validates the PairPrior
    structural contract before rasterizing its two support targets.
    """

    validate = getattr(pair_prior, "validate", None)
    if callable(validate):
        validate()

    fan_mask = _as_numpy(getattr(pair_prior, "fan_mask"), dtype=bool)
    if fan_mask.ndim != 2:
        raise ValueError(f"fan_mask must be [H,W], got {fan_mask.shape}")
    height, width = fan_mask.shape
    source_masks = _as_numpy(getattr(pair_prior, "source_masks"), dtype=bool)
    sink_masks = _as_numpy(getattr(pair_prior, "sink_masks"), dtype=bool)
    if source_masks.ndim != 3 or source_masks.shape[1:] != (height, width):
        raise ValueError(
            f"source_masks must be [N,{height},{width}], got {source_masks.shape}"
        )
    if sink_masks.ndim != 3 or sink_masks.shape[1:] != (height, width):
        raise ValueError(
            f"sink_masks must be [N,{height},{width}], got {sink_masks.shape}"
        )
    if np.any(source_masks & ~fan_mask[None]) or np.any(sink_masks & ~fan_mask[None]):
        raise ValueError("direct source/sink components must be contained by fan_mask")

    source_scores = _as_numpy(getattr(pair_prior, "source_score"), dtype=np.float64).reshape(-1)
    sink_scores = _as_numpy(getattr(pair_prior, "sink_score"), dtype=np.float64).reshape(-1)
    if source_scores.shape != (source_masks.shape[0],):
        raise ValueError("source_score length does not match source_masks")
    if sink_scores.shape != (sink_masks.shape[0],):
        raise ValueError("sink_score length does not match sink_masks")
    for name, values in (("source_score", source_scores), ("sink_score", sink_scores)):
        if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"{name} must be finite calibrated confidence in [0,1]")

    valid = bool(getattr(pair_prior, "valid", True))
    field_valid = fan_mask.copy() if valid else np.zeros_like(fan_mask)
    return {
        "valid": valid,
        "fan_mask": torch.from_numpy(fan_mask.copy()),
        "source_support_target": torch.from_numpy(
            _component_support(source_masks, source_scores)
        ),
        "source_support_target_valid_mask": torch.from_numpy(field_valid.copy()),
        "sink_support_target": torch.from_numpy(
            _component_support(sink_masks, sink_scores)
        ),
        "sink_support_target_valid_mask": torch.from_numpy(field_valid.copy()),
        "metadata": {
            "mode": "direct_source_sink",
            "source_component_count": int(source_masks.shape[0]),
            "sink_component_count": int(sink_masks.shape[0]),
            "invalid_reason": str(getattr(pair_prior, "invalid_reason", "") or ""),
        },
    }


class DirectSourceSinkHead(nn.Module):
    """Training-only C4 head for the transport-free R1 control."""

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
            nn.Conv2d(hidden_channels, len(DIRECT_SOURCE_SINK_FIELDS), 1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if not self.enabled:
            return {}
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError(
                f"expected C4 [B,{self.in_channels},H,W], got {tuple(features.shape)}"
            )
        output = self.network(features)
        return {
            name: output[:, index : index + 1]
            for index, name in enumerate(DIRECT_SOURCE_SINK_FIELDS)
        }


def _target_map(
    value: Any,
    reference: torch.Tensor,
    name: str,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    batch_size = int(reference.shape[0])
    if tensor.ndim == 0:
        tensor = tensor.reshape(1, 1, 1, 1)
    elif tensor.ndim == 1 and tensor.numel() in {1, batch_size}:
        tensor = tensor.reshape(-1, 1, 1, 1)
    elif tensor.ndim == 2:
        tensor = tensor[None, None]
    elif tensor.ndim == 3:
        tensor = tensor[:, None] if tensor.shape[0] in {1, batch_size} else tensor[None]
    if tensor.ndim != 4:
        raise ValueError(f"{name} must be convertible to [B,1,H,W]")
    if tensor.shape[0] == 1 and batch_size > 1:
        tensor = tensor.expand(batch_size, -1, -1, -1)
    if tensor.shape[0] != batch_size:
        raise ValueError(f"{name} batch differs from prediction batch")
    if tensor.shape[1] != 1:
        tensor = tensor.mean(dim=1, keepdim=True)
    if tensor.shape[-2:] != reference.shape[-2:]:
        if mode == "nearest":
            tensor = F.interpolate(tensor, reference.shape[-2:], mode=mode)
        else:
            tensor = F.interpolate(
                tensor, reference.shape[-2:], mode=mode, align_corners=False
            )
    return tensor


def _direct_support_loss(
    logits: torch.Tensor,
    field_target: torch.Tensor,
    field_valid: torch.Tensor,
    sample_keys: Sequence[Any] | str | None,
) -> torch.Tensor:
    positive = field_target.gt(0.0) & field_valid
    active = deterministic_capped_fan_mask(
        positive,
        field_valid,
        sample_keys=sample_keys,
        max_negative_ratio=3.0,
    )
    if not bool(active.any()):
        return logits.sum() * 0.0
    active_weight = active.to(logits.dtype)
    bce_weight = active_weight.clone()
    for batch_index in range(logits.shape[0]):
        positive_count = int((positive[batch_index] & active[batch_index]).sum().item())
        negative_count = int((active[batch_index] & ~positive[batch_index]).sum().item())
        if positive_count:
            positive_weight = (
                negative_count / positive_count if negative_count > 0 else 1.0
            )
            bce_weight[batch_index][positive[batch_index]] *= float(positive_weight)
    bce_map = F.binary_cross_entropy_with_logits(logits, field_target, reduction="none")
    bce = (bce_map * bce_weight).sum() / bce_weight.sum().clamp_min(1e-6)

    probability = logits.sigmoid()
    dims = (1, 2, 3)
    intersection = (probability * field_target * active_weight).sum(dim=dims)
    denominator = (
        (probability * active_weight).sum(dim=dims)
        + (field_target * active_weight).sum(dim=dims)
    )
    per_sample = 1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    sample_active = active.flatten(1).any(dim=1).to(logits.dtype)
    dice = (per_sample * sample_active).sum() / sample_active.sum().clamp_min(1.0)
    return bce + dice


def loss_direct_source_sink(
    prediction: Mapping[str, torch.Tensor],
    target: Mapping[str, Any],
    *,
    fan_mask: Any = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Balanced support loss for R1 with per-sample/per-field validity."""

    missing = set(DIRECT_SOURCE_SINK_FIELDS).difference(prediction)
    if missing:
        raise KeyError(f"prediction misses direct support fields: {sorted(missing)}")
    reference = prediction["source"]
    if any(prediction[name].shape != reference.shape for name in DIRECT_SOURCE_SINK_FIELDS):
        raise ValueError("direct support prediction fields have different shapes")
    valid = _target_map(target.get("valid", True), reference, "valid", mode="nearest").gt(0.5)
    selected_fan = fan_mask if fan_mask is not None else target.get("fan_mask")
    if selected_fan is None:
        raise KeyError("direct source/sink target is missing fan_mask")
    fan = _target_map(selected_fan, reference, "fan_mask", mode="nearest").gt(0.5)
    raw_keys = target.get(
        "sample_keys", target.get("sample_id", target.get("image_ids"))
    )
    sample_keys = (
        raw_keys
        if raw_keys is None or isinstance(raw_keys, (str, bytes, Sequence))
        else None
    )

    parts: dict[str, torch.Tensor] = {}
    for name in DIRECT_SOURCE_SINK_FIELDS:
        key = f"{name}_support_target"
        mask_key = f"{key}_valid_mask"
        if key not in target or mask_key not in target:
            raise KeyError(f"direct source/sink target requires {key} and {mask_key}")
        field_target = _target_map(target[key], reference, key).clamp(0.0, 1.0)
        field_valid = (
            _target_map(target[mask_key], reference, mask_key, mode="nearest").gt(0.5)
            & valid
            & fan
        )
        parts[name] = _direct_support_loss(
            prediction[name], field_target, field_valid, sample_keys
        )
    return parts["source"] + parts["sink"], parts


__all__ = [
    "DIRECT_SOURCE_SINK_FIELDS",
    "DirectSourceSinkHead",
    "build_direct_source_sink_target",
    "loss_direct_source_sink",
]
