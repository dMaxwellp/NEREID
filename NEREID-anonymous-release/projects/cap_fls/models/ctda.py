"""Causal transport deformable adaptation at the C4 feature seam.

This module also contains residual-convolution and generic-deformable
controls. All variants adapt only C4 and add an identity-safe
residual.  Privileged CUPT rasters are accepted by the public call surface but
never consumed as adapter inputs, so train and inference see the same graph.
The polar variant alone consumes fixed deployment geometry.  Every output
projection is zero initialized, so a freshly constructed adapter does not
perturb the supplied UPerNet.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import DeformConv2d


CTDA_VARIANTS = ("residual_conv", "generic_deform", "polar_outward")
CTDA_RADIAL_DIRECTIONS = ("outward", "reversed")


def normalize_ctda_variant(value: Any) -> str:
    """Return one supported adapter variant name."""

    if not isinstance(value, str):
        raise TypeError("ctda.variant must be a string")
    variant = value.strip().lower()
    if variant not in CTDA_VARIANTS:
        raise ValueError(
            f"ctda.variant must be one of {list(CTDA_VARIANTS)}, got {value!r}"
        )
    return variant


def normalize_radial_direction(value: Any) -> str:
    """Return the canonical physical radial-direction counterfactual."""

    if not isinstance(value, str):
        raise TypeError("ctda.radial_direction must be a string")
    direction = value.strip().lower()
    if direction not in CTDA_RADIAL_DIRECTIONS:
        raise ValueError(
            "ctda.radial_direction must be 'outward' or 'reversed', "
            f"got {value!r}"
        )
    return direction


def _projection_norm(projection: nn.Conv2d, reference: torch.Tensor) -> torch.Tensor:
    squared = projection.weight.square().sum()
    if projection.bias is not None:
        squared = squared + projection.bias.square().sum()
    return squared.sqrt().to(dtype=reference.dtype)


def _batched_origin(
    value: Any,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return origins as ``[B, 2]`` in feature-map ``(x, y)`` pixels."""

    if value is None:
        return torch.tensor(
            [(width - 1) / 2.0, float(height - 1)], device=device, dtype=dtype
        ).repeat(batch_size, 1)
    origin = torch.as_tensor(value, device=device, dtype=dtype)
    if origin.shape == (2,):
        origin = origin.unsqueeze(0).expand(batch_size, -1)
    if origin.shape != (batch_size, 2):
        raise ValueError(f"origin_xy must have shape [2] or [B,2], got {tuple(origin.shape)}")
    return origin


def _resize_map(
    value: Any,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    raster = torch.as_tensor(value, device=device, dtype=dtype)
    if raster.ndim == 2:
        raster = raster[None, None]
    elif raster.ndim == 3:
        if raster.shape[0] == batch_size:
            raster = raster[:, None]
        else:
            raster = raster[None]
    if raster.ndim != 4:
        raise ValueError(f"{name} must be a 2D, 3D, or 4D raster, got {tuple(raster.shape)}")
    if raster.shape[0] == 1 and batch_size > 1:
        raster = raster.expand(batch_size, -1, -1, -1)
    if raster.shape[0] != batch_size:
        raise ValueError(f"{name} batch {raster.shape[0]} does not match features batch {batch_size}")
    if raster.shape[1] != 1:
        raster = raster.mean(dim=1, keepdim=True)
    if mode == "nearest":
        return F.interpolate(raster, (height, width), mode=mode)
    return F.interpolate(raster, (height, width), mode=mode, align_corners=False)


def _geometry_guidance(x: torch.Tensor, geometry: Any) -> torch.Tensor:
    """Build ``[radial_x, radial_y, radius, fan]`` guidance maps.

    A tensor geometry may directly provide these four channels.  A mapping may
    provide ``origin_xy`` (source-raster x/y pixels), optional ``reference_hw``
    for rescaling that origin, and optional ``fan_mask``.
    """

    batch_size, _, height, width = x.shape
    dtype = x.dtype
    device = x.device
    if isinstance(geometry, torch.Tensor):
        guide = geometry.to(device=device, dtype=dtype)
        if guide.ndim != 4 or guide.shape[0] not in {1, batch_size}:
            raise ValueError("tensor geometry must have shape [1|B,C,H,W]")
        if guide.shape[0] == 1 and batch_size > 1:
            guide = guide.expand(batch_size, -1, -1, -1)
        guide = F.interpolate(guide, (height, width), mode="bilinear", align_corners=False)
        if guide.shape[1] < 4:
            guide = torch.cat(
                [guide, guide.new_zeros(batch_size, 4 - guide.shape[1], height, width)], dim=1
            )
        return guide[:, :4]
    if geometry is not None and not isinstance(geometry, Mapping):
        raise TypeError("geometry must be a mapping, tensor, or None")

    geometry = geometry or {}
    origin = _batched_origin(
        geometry.get("origin_xy", geometry.get("origin")),
        batch_size,
        height,
        width,
        device,
        dtype,
    )
    reference_hw = geometry.get("reference_hw")
    if reference_hw is not None:
        reference = torch.as_tensor(reference_hw, device=device, dtype=dtype)
        if reference.shape == (2,):
            reference = reference.unsqueeze(0).expand(batch_size, -1)
        if reference.shape != (batch_size, 2):
            raise ValueError("reference_hw must have shape [2] or [B,2]")
        ref_h, ref_w = reference[:, 0], reference[:, 1]
        scale_x = (width - 1) / (ref_w - 1).clamp_min(1)
        scale_y = (height - 1) / (ref_h - 1).clamp_min(1)
        origin = origin * torch.stack((scale_x, scale_y), dim=1)

    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    dx = xx[None] - origin[:, 0, None, None]
    dy = yy[None] - origin[:, 1, None, None]
    radius = torch.sqrt(dx.square() + dy.square()).clamp_min(1e-6)
    max_radius = radius.flatten(1).amax(dim=1).clamp_min(1e-6)
    radial_x = dx / radius
    radial_y = dy / radius
    normalized_radius = radius / max_radius[:, None, None]
    fan_value = geometry.get("fan_mask")
    if fan_value is None:
        fan = torch.ones(batch_size, 1, height, width, device=device, dtype=dtype)
    else:
        fan = _resize_map(fan_value, batch_size, height, width, device, dtype, "fan_mask")
        fan = fan.clamp(0, 1)
    content_box = geometry.get("content_box_xyxy")
    if content_box is not None:
        box = torch.as_tensor(content_box, device=device, dtype=dtype)
        if box.shape == (4,):
            box = box.unsqueeze(0).expand(batch_size, -1)
        if box.shape != (batch_size, 4):
            raise ValueError("content_box_xyxy must have shape [4] or [B,4]")
        if reference_hw is None:
            reference = torch.tensor(
                [float(height), float(width)], device=device, dtype=dtype
            ).repeat(batch_size, 1)
        ref_h, ref_w = reference[:, 0], reference[:, 1]
        if bool((box[:, 0] < 0).any() or (box[:, 1] < 0).any()):
            raise ValueError("content_box_xyxy cannot start outside the reference raster")
        if bool((box[:, 2] <= box[:, 0]).any() or (box[:, 3] <= box[:, 1]).any()):
            raise ValueError("content_box_xyxy must have positive width and height")
        if bool((box[:, 2] > ref_w).any() or (box[:, 3] > ref_h).any()):
            raise ValueError("content_box_xyxy exceeds reference_hw")
        # Compare feature-pixel centers in reference-raster coordinates.  The
        # box is half-open [x0,x1) x [y0,y1), matching PIL letterbox placement.
        reference_x = (xx[None] + 0.5) * (ref_w[:, None, None] / float(width))
        reference_y = (yy[None] + 0.5) * (ref_h[:, None, None] / float(height))
        content = (
            (reference_x >= box[:, 0, None, None])
            & (reference_x < box[:, 2, None, None])
            & (reference_y >= box[:, 1, None, None])
            & (reference_y < box[:, 3, None, None])
        )
        fan = fan * content[:, None].to(dtype=dtype)
    return torch.cat(
        (radial_x[:, None], radial_y[:, None], normalized_radius[:, None], fan), dim=1
    )


def _tangential_handedness(
    geometry: Any,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return +1 normally and -1 for a publicly augmented reflection."""

    value: Any = 1.0
    if isinstance(geometry, Mapping):
        value = geometry.get("tangential_handedness", 1.0)
    handedness = torch.as_tensor(value, device=device, dtype=dtype)
    if handedness.ndim == 0:
        handedness = handedness.repeat(batch_size)
    elif handedness.shape == (batch_size, 1):
        handedness = handedness[:, 0]
    if handedness.shape != (batch_size,):
        raise ValueError(
            "tangential_handedness must be scalar, [B], or [B,1]"
        )
    if not bool(torch.isfinite(handedness).all()) or not bool(
        torch.isclose(handedness.abs(), torch.ones_like(handedness), atol=1e-6).all()
    ):
        raise ValueError("tangential_handedness must contain only -1 or +1")
    return handedness[:, None, None, None]


def _module_gradient_norm(module: nn.Module, reference: torch.Tensor) -> torch.Tensor:
    """Return a finite snapshot of gradients already accumulated on ``module``."""

    squared: list[torch.Tensor] = []
    for parameter in module.parameters():
        if parameter.grad is not None:
            squared.append(parameter.grad.detach().to(reference.dtype).square().sum())
    if not squared:
        return reference.new_zeros(())
    return torch.stack(squared).sum().sqrt()


def _invalid_sampling_ratio(
    offset: torch.Tensor, fan: torch.Tensor, kernel_size: int
) -> torch.Tensor:
    """Fraction of active deformable samples outside the feature raster."""

    batch_size, channels, height, width = offset.shape
    kernel_points = kernel_size**2
    if channels != 2 * kernel_points:
        raise ValueError("interleaved deformable offset has an invalid channel count")
    pair = offset.reshape(batch_size, kernel_points, 2, height, width)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=offset.device, dtype=offset.dtype),
        torch.arange(width, device=offset.device, dtype=offset.dtype),
        indexing="ij",
    )
    radius = kernel_size // 2
    kernel_y, kernel_x = torch.meshgrid(
        torch.arange(-radius, radius + 1, device=offset.device, dtype=offset.dtype),
        torch.arange(-radius, radius + 1, device=offset.device, dtype=offset.dtype),
        indexing="ij",
    )
    sample_y = yy[None, None] + kernel_y.reshape(1, kernel_points, 1, 1) + pair[:, :, 0]
    sample_x = xx[None, None] + kernel_x.reshape(1, kernel_points, 1, 1) + pair[:, :, 1]
    invalid = (
        (sample_y < 0)
        | (sample_y > float(height - 1))
        | (sample_x < 0)
        | (sample_x > float(width - 1))
    )
    active = fan.gt(0).expand(batch_size, kernel_points, height, width)
    denominator = active.sum()
    if not bool(denominator):
        return offset.sum() * 0.0
    return (invalid & active).to(offset.dtype).sum() / denominator.to(offset.dtype)


def _masked_offset_statistics(
    offset: torch.Tensor, fan: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    active = fan.gt(0).expand_as(offset)
    values = offset.masked_select(active)
    if values.numel() == 0:
        zero = offset.sum() * 0.0
        return zero, zero
    return values.mean(), torch.quantile(values, 0.95)


class ResidualConvAdapter(nn.Module):
    """Geometry-free residual convolution control at the C4 seam.

    The body is deliberately sized to stay close to the polar CTDA parameter
    budget at the canonical 1024/128/8 setting.  It never reads fixed radial
    geometry or privileged targets.  The zero-initialized output projection
    preserves the exact user-UPerNet function at construction.
    """

    variant = "residual_conv"

    def __init__(
        self,
        channels: int = 1024,
        hidden_channels: int = 128,
        groups: int = 8,
        enabled: bool = True,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        channels = int(channels)
        hidden_channels = int(hidden_channels)
        groups = int(groups)
        if channels <= 0 or hidden_channels <= 0:
            raise ValueError("channels and hidden_channels must be positive")
        if groups <= 0 or hidden_channels % groups:
            raise ValueError("groups must divide hidden_channels")
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.enabled = bool(enabled)
        self.residual_scale = float(residual_scale)
        if not torch.isfinite(torch.tensor(self.residual_scale)):
            raise ValueError("residual_scale must be finite")

        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
        )
        # Dense spatial mixing plus inexpensive grouped/local and pointwise
        # mixing gives a 4.02% parameter gap to polar CTDA at 1024/128/8.
        self.body = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=True),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.expand = nn.Conv2d(hidden_channels, channels, 1, bias=True)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    @property
    def mechanism_predictor(self) -> nn.Module:
        return self.body

    def _aux(self, x: torch.Tensor, residual: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError("return_aux requires a four-dimensional feature tensor")
        zero = x.sum() * 0.0
        ratio = residual.norm() / x.norm().clamp_min(torch.finfo(x.dtype).eps)
        return {
            "residual": residual,
            "residual_to_input_norm": ratio,
            "offset_mean": zero,
            "offset_p95": zero,
            "offset_saturation_ratio": zero,
            "invalid_sampling_ratio": zero,
            "output_projection_norm": _projection_norm(self.expand, x),
            "offset_predictor_grad_norm": _module_gradient_norm(self.body, x),
            "fan_coverage": zero + 1.0,
        }

    def forward(
        self,
        x: torch.Tensor,
        geometry: Any = None,
        prior: Any = None,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if type(return_aux) is not bool:
            raise TypeError("return_aux must be a boolean")
        # A0 is a content-only control.  Discard both opaque objects before
        # any branch so even disabled/diagnostic calls cannot inspect them.
        del geometry, prior
        if not self.enabled:
            if not return_aux:
                return x
            residual = torch.zeros_like(x)
            return x, self._aux(x, residual)
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"expected features [B,{self.channels},H,W], got {tuple(x.shape)}")
        residual = self.residual_scale * self.expand(self.body(self.reduce(x)))
        output = x + residual
        return (output, self._aux(x, residual)) if return_aux else output


class GenericDeformableAdapter(nn.Module):
    """A1: content-only DCNv2-style control with unconstrained ``dy/dx``.

    Unlike :class:`CTDA`, the predictor has no geometry channels and its two
    offset components are independently signed.  Thus this control isolates
    generic deformable sampling from the polar/outward hypothesis.
    """

    variant = "generic_deform"

    def __init__(
        self,
        channels: int = 1024,
        hidden_channels: int = 128,
        groups: int = 8,
        enabled: bool = True,
        max_learned_offset: float = 2.0,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        channels = int(channels)
        hidden_channels = int(hidden_channels)
        groups = int(groups)
        if channels <= 0 or hidden_channels <= 0:
            raise ValueError("channels and hidden_channels must be positive")
        if groups <= 0 or hidden_channels % groups:
            raise ValueError("groups must divide hidden_channels")
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.enabled = bool(enabled)
        self.max_learned_offset = float(max_learned_offset)
        self.residual_scale = float(residual_scale)
        if self.max_learned_offset < 0 or not torch.isfinite(
            torch.tensor(self.max_learned_offset)
        ):
            raise ValueError("max_learned_offset must be finite and nonnegative")
        if not torch.isfinite(torch.tensor(self.residual_scale)):
            raise ValueError("residual_scale must be finite")
        self.kernel_size = 3
        kernel_points = self.kernel_size**2

        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.offset_mask = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 3 * kernel_points, 3, padding=1, bias=True),
        )
        self.deform = DeformConv2d(
            hidden_channels,
            hidden_channels,
            self.kernel_size,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.expand = nn.Conv2d(hidden_channels, channels, 1, bias=True)
        nn.init.zeros_(self.offset_mask[-1].weight)
        nn.init.zeros_(self.offset_mask[-1].bias)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    @property
    def mechanism_predictor(self) -> nn.Module:
        return self.offset_mask

    def _disabled_aux(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError("return_aux requires a four-dimensional feature tensor")
        batch_size, channels, height, width = x.shape
        kernel_points = self.kernel_size**2
        zero = x.sum() * 0.0
        return {
            "offset_dy": x.new_zeros(batch_size, kernel_points, height, width),
            "offset_dx": x.new_zeros(batch_size, kernel_points, height, width),
            "deform_offset": x.new_zeros(
                batch_size, 2 * kernel_points, height, width
            ),
            "modulation_mask": x.new_zeros(
                batch_size, kernel_points, height, width
            ),
            "residual": x.new_zeros(batch_size, channels, height, width),
            "residual_to_input_norm": zero,
            "offset_mean": zero,
            "offset_p95": zero,
            "offset_saturation_ratio": zero,
            "invalid_sampling_ratio": zero,
            "output_projection_norm": _projection_norm(self.expand, x),
            "offset_predictor_grad_norm": _module_gradient_norm(self.offset_mask, x),
            "fan_coverage": zero,
            "max_offset": x.new_tensor(self.max_learned_offset),
        }

    def forward(
        self,
        x: torch.Tensor,
        geometry: Any = None,
        prior: Any = None,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if type(return_aux) is not bool:
            raise TypeError("return_aux must be a boolean")
        # A1 is deliberately blind to both radial calibration and privileged
        # cache targets.  Its offsets are predicted from image content alone.
        del geometry, prior
        if not self.enabled:
            return (x, self._disabled_aux(x)) if return_aux else x
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"expected features [B,{self.channels},H,W], got {tuple(x.shape)}")
        reduced = self.reduce(x)
        prediction = self.offset_mask(reduced)
        kernel_points = self.kernel_size**2
        dy_raw, dx_raw, mask_logits = prediction.split(
            (kernel_points, kernel_points, kernel_points), dim=1
        )
        offset_dy = torch.tanh(dy_raw) * self.max_learned_offset
        offset_dx = torch.tanh(dx_raw) * self.max_learned_offset
        offset = torch.stack((offset_dy, offset_dx), dim=2).flatten(1, 2)
        mask = torch.sigmoid(mask_logits)
        adapted = self.deform(reduced, offset, mask)
        residual = self.residual_scale * self.expand(adapted)
        output = x + residual
        if not return_aux:
            return output

        magnitude = torch.sqrt(offset_dy.square() + offset_dx.square() + 1e-12)
        active = torch.ones_like(magnitude, dtype=torch.bool)
        offset_mean = magnitude.mean()
        offset_p95 = torch.quantile(magnitude, 0.95)
        if self.max_learned_offset > 0:
            saturation = (
                torch.maximum(offset_dy.abs(), offset_dx.abs())
                >= 0.99 * self.max_learned_offset
            )
            saturation_ratio = saturation.to(x.dtype).mean()
        else:
            saturation_ratio = magnitude.sum() * 0.0
        fan = x.new_ones(x.shape[0], 1, x.shape[-2], x.shape[-1])
        aux = {
            "offset_dy": offset_dy,
            "offset_dx": offset_dx,
            "deform_offset": offset,
            "modulation_mask": mask,
            "residual": residual,
            "residual_to_input_norm": residual.norm()
            / x.norm().clamp_min(torch.finfo(x.dtype).eps),
            "offset_mean": offset_mean,
            "offset_p95": offset_p95,
            "offset_saturation_ratio": saturation_ratio,
            "invalid_sampling_ratio": _invalid_sampling_ratio(
                offset, fan, self.kernel_size
            ),
            "output_projection_norm": _projection_norm(self.expand, x),
            "offset_predictor_grad_norm": _module_gradient_norm(self.offset_mask, x),
            "fan_coverage": active.to(x.dtype).mean(),
            "max_offset": x.new_tensor(self.max_learned_offset),
        }
        return output, aux


class CTDA(nn.Module):
    """Optional C4 deformable residual guided by causal fan/transport fields."""

    variant = "polar_outward"

    def __init__(
        self,
        channels: int = 1024,
        hidden_channels: int = 128,
        groups: int = 8,
        enabled: bool = True,
        max_learned_offset: float = 2.0,
        causal_shift: float = 0.25,
        residual_scale: float = 1.0,
        radial_init_logit: float = -4.0,
        radial_direction: str = "outward",
    ) -> None:
        super().__init__()
        channels = int(channels)
        hidden_channels = int(hidden_channels)
        groups = int(groups)
        if channels <= 0 or hidden_channels <= 0:
            raise ValueError("channels and hidden_channels must be positive")
        if groups <= 0 or hidden_channels % groups:
            raise ValueError("groups must divide hidden_channels")
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.enabled = bool(enabled)
        self.max_learned_offset = float(max_learned_offset)
        self.causal_shift = float(causal_shift)
        self.residual_scale = float(residual_scale)
        self.radial_init_logit = float(radial_init_logit)
        self.radial_direction = normalize_radial_direction(radial_direction)
        self.radial_direction_sign = (
            1.0 if self.radial_direction == "outward" else -1.0
        )
        if self.max_learned_offset < 0 or not torch.isfinite(
            torch.tensor(self.max_learned_offset)
        ):
            raise ValueError("max_learned_offset must be finite and nonnegative")
        if self.causal_shift < 0 or not torch.isfinite(torch.tensor(self.causal_shift)):
            raise ValueError("causal_shift must be finite and nonnegative")
        if not torch.isfinite(torch.tensor(self.residual_scale)):
            raise ValueError("residual_scale must be finite")
        if not torch.isfinite(torch.tensor(self.radial_init_logit)):
            raise ValueError("radial_init_logit must be finite")
        self.kernel_size = 3
        kernel_points = self.kernel_size**2

        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.offset_mask = nn.Sequential(
            nn.Conv2d(hidden_channels + 4, hidden_channels, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 3 * kernel_points, 3, padding=1, bias=True),
        )
        self.deform = DeformConv2d(
            hidden_channels,
            hidden_channels,
            self.kernel_size,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.expand = nn.Conv2d(hidden_channels, channels, 1, bias=True)
        nn.init.zeros_(self.offset_mask[-1].weight)
        center_index = kernel_points // 2
        nn.init.normal_(
            self.offset_mask[-1].weight[center_index : center_index + 1],
            mean=0.0,
            std=1e-3,
        )
        nn.init.zeros_(self.offset_mask[-1].bias)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    @property
    def mechanism_predictor(self) -> nn.Module:
        return self.offset_mask

    def _output_projection_norm(self, reference: torch.Tensor) -> torch.Tensor:
        return _projection_norm(self.expand, reference)

    def _disabled_aux(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError("return_aux requires a four-dimensional feature tensor")
        batch_size, channels, height, width = x.shape
        kernel_points = self.kernel_size**2
        zero = x.sum() * 0.0
        scalar = zero.reshape(())
        return {
            "radial_offset": x.new_zeros(batch_size, kernel_points, height, width),
            "radial_logits": x.new_zeros(batch_size, kernel_points, height, width),
            "tangential_offset": x.new_zeros(batch_size, kernel_points, height, width),
            "causal_offset": x.new_zeros(batch_size, 2 * kernel_points, height, width),
            "causal_gate": x.new_zeros(batch_size, 1, height, width),
            "modulation_mask": x.new_zeros(batch_size, kernel_points, height, width),
            "fan_mask": x.new_zeros(batch_size, 1, height, width),
            "residual": x.new_zeros(batch_size, channels, height, width),
            "residual_to_input_norm": scalar,
            "offset_mean": scalar,
            "offset_p95": scalar,
            "offset_saturation_ratio": scalar,
            "invalid_sampling_ratio": scalar,
            "output_projection_norm": self._output_projection_norm(x),
            "offset_predictor_grad_norm": _module_gradient_norm(self.offset_mask, x),
            "fan_coverage": scalar,
            "max_offset": x.new_tensor(self.max_learned_offset),
            "signed_radial_offset": x.new_zeros(
                batch_size, kernel_points, height, width
            ),
            "radial_direction_sign": x.new_tensor(self.radial_direction_sign),
            "wrong_direction_sampling_ratio": scalar,
        }

    def forward(
        self,
        x: torch.Tensor,
        geometry: Any = None,
        prior: Any = None,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if type(return_aux) is not bool:
            raise TypeError("return_aux must be a boolean")
        # CUPT, PairPrior, GT, and per-image privileged fields are training
        # supervision only.  Deleting the opaque object before any branch also
        # guarantees that disabled and diagnostic calls cannot inspect it.
        del prior
        if not self.enabled:
            return (x, self._disabled_aux(x)) if return_aux else x
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"expected features [B,{self.channels},H,W], got {tuple(x.shape)}")
        geometry_map = _geometry_guidance(x, geometry)
        tangential_handedness = _tangential_handedness(
            geometry, x.shape[0], x.device, x.dtype
        )
        reduced = self.reduce(x)
        fan = geometry_map[:, 3:4].clamp(0, 1)
        reduced = reduced * fan
        prediction = self.offset_mask(torch.cat((reduced, geometry_map), dim=1))
        kernel_points = self.kernel_size**2
        radial_raw, angular_raw, mask_logits = prediction.split(
            (kernel_points, kernel_points, kernel_points), dim=1
        )
        # Polar parameterization: learned radial magnitude is nonnegative and
        # its direction is fixed by the outward/reversed experiment identity;
        # signed angular motion cannot alter that radial component.  Sigmoid
        # at a finite negative logit is small but has a non-zero derivative,
        # so radial distillation is active from identity initialization.
        radial_logits = radial_raw + self.radial_init_logit
        radial_magnitude = torch.sigmoid(radial_logits) * self.max_learned_offset
        angular_magnitude = torch.tanh(angular_raw) * self.max_learned_offset
        radial_y, radial_x = geometry_map[:, 1:2], geometry_map[:, 0:1]
        signed_radial = self.radial_direction_sign * radial_magnitude
        # The counterfactual flips only the radial basis contribution.  The
        # tangential basis stays fixed, isolating direction rather than also
        # mirroring angular orientation.
        learned_y = (
            radial_y * signed_radial
            + tangential_handedness * radial_x * angular_magnitude
        )
        learned_x = (
            radial_x * signed_radial
            - tangential_handedness * radial_y * angular_magnitude
        )
        learned_offset = torch.stack((learned_y, learned_x), dim=2).flatten(1, 2) * fan

        # torchvision offsets are interleaved as (dy, dx).  Positive causal
        # shift samples farther from the fixed deployment origin.
        causal_gate = torch.sigmoid(mask_logits).mean(dim=1, keepdim=True)
        causal_y = (
            self.radial_direction_sign
            * radial_y
            * causal_gate
            * fan
            * self.causal_shift
        )
        causal_x = (
            self.radial_direction_sign
            * radial_x
            * causal_gate
            * fan
            * self.causal_shift
        )
        causal_pair = torch.cat((causal_y, causal_x), dim=1)
        causal_offset = causal_pair.repeat(1, kernel_points, 1, 1)
        offset = learned_offset + causal_offset
        mask = torch.sigmoid(mask_logits)
        adapted = self.deform(reduced, offset, mask)
        residual = self.residual_scale * self.expand(adapted) * fan
        output = x + residual
        if not return_aux:
            return output

        pair = offset.reshape(
            x.shape[0], kernel_points, 2, x.shape[-2], x.shape[-1]
        )
        total_offset_magnitude = torch.sqrt(
            pair[:, :, 0].square() + pair[:, :, 1].square() + 1e-12
        )
        outward_projection = (
            pair[:, :, 0] * radial_y + pair[:, :, 1] * radial_x
        )
        offset_mean, offset_p95 = _masked_offset_statistics(
            total_offset_magnitude, fan
        )
        if self.max_learned_offset > 0:
            active = fan.gt(0).expand_as(radial_magnitude)
            denominator = active.sum()
            if bool(denominator):
                saturated = radial_magnitude >= 0.99 * self.max_learned_offset
                saturation_ratio = (saturated & active).to(x.dtype).sum() / denominator.to(
                    x.dtype
                )
            else:
                saturation_ratio = radial_magnitude.sum() * 0.0
        else:
            saturation_ratio = radial_magnitude.sum() * 0.0
        residual_ratio = residual.norm() / x.norm().clamp_min(
            torch.finfo(x.dtype).eps
        )
        active_samples = fan.gt(0).expand_as(outward_projection)
        active_count = active_samples.sum()
        if bool(active_count):
            wrong_direction_ratio = (
                outward_projection.lt(-1e-7) & active_samples
            ).to(x.dtype).sum() / active_count.to(x.dtype)
        else:
            wrong_direction_ratio = outward_projection.sum() * 0.0
        aux = {
            "radial_offset": radial_magnitude * fan,
            "radial_logits": radial_logits,
            "signed_radial_offset": signed_radial * fan,
            "tangential_offset": angular_magnitude * fan,
            "causal_offset": causal_offset,
            "causal_gate": causal_gate * fan,
            "modulation_mask": mask * fan,
            "fan_mask": fan,
            "residual": residual,
            "residual_to_input_norm": residual_ratio,
            "offset_mean": offset_mean,
            "offset_p95": offset_p95,
            "offset_saturation_ratio": saturation_ratio,
            "invalid_sampling_ratio": _invalid_sampling_ratio(
                offset, fan, self.kernel_size
            ),
            "output_projection_norm": self._output_projection_norm(x),
            "offset_predictor_grad_norm": _module_gradient_norm(self.offset_mask, x),
            "fan_coverage": fan.mean(),
            "max_offset": x.new_tensor(self.max_learned_offset),
            "radial_direction_sign": x.new_tensor(self.radial_direction_sign),
            "wrong_direction_sampling_ratio": wrong_direction_ratio,
        }
        return output, aux


def build_ctda_adapter(
    *,
    variant: str = "polar_outward",
    channels: int = 1024,
    hidden_channels: int = 128,
    groups: int = 8,
    enabled: bool = True,
    max_learned_offset: float = 2.0,
    causal_shift: float = 0.25,
    residual_scale: float = 1.0,
    radial_init_logit: float = -4.0,
    radial_direction: str = "outward",
) -> nn.Module:
    """Build one CTDA or control adapter."""

    variant = normalize_ctda_variant(variant)
    direction = normalize_radial_direction(radial_direction)
    common = {
        "channels": channels,
        "hidden_channels": hidden_channels,
        "groups": groups,
        "enabled": enabled,
        "residual_scale": residual_scale,
    }
    if variant == "residual_conv":
        if direction != "outward":
            raise ValueError("residual_conv has no radial direction to reverse")
        return ResidualConvAdapter(**common)
    if variant == "generic_deform":
        if direction != "outward":
            raise ValueError("generic_deform has no radial direction to reverse")
        return GenericDeformableAdapter(
            **common,
            max_learned_offset=max_learned_offset,
        )
    return CTDA(
        **common,
        max_learned_offset=max_learned_offset,
        causal_shift=causal_shift,
        radial_init_logit=radial_init_logit,
        radial_direction=direction,
    )


def loss_ctda_radial(
    aux: Mapping[str, torch.Tensor],
    target: Mapping[str, Any],
    *,
    max_offset: float | None = None,
    local_regularization: float = 0.01,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Radial distillation for one fixed center sampling point.

    The target contract is intentionally explicit:

    - ``source_offset_r_pixels_target`` is in the fixed reference raster;
    - ``matched_fraction_target``, ``source_support_target`` and
      ``source_entropy_target`` form the quality weight;
    - ``valid`` is the per-sample prior-valid vector;
    - ``geometry.reference_hw`` converts reference pixels to C4 pixels;
    - every target field supplies its own ``*_valid_mask``.

    The masks are intersected.  Other kernel points receive only a small local
    magnitude regularizer.  No target is ever passed back into ``CTDA.forward``.
    """

    if not isinstance(aux, Mapping) or not isinstance(target, Mapping):
        raise TypeError("CTDA aux and target must be mappings")
    for name in ("radial_offset", "radial_logits", "tangential_offset"):
        if name not in aux:
            raise KeyError(f"CTDA aux is missing {name}")
    radial = aux["radial_offset"]
    radial_logits = aux["radial_logits"]
    tangential = aux["tangential_offset"]
    if (
        radial.ndim != 4
        or radial_logits.shape != radial.shape
        or tangential.shape != radial.shape
    ):
        raise ValueError("CTDA radial logits/offsets must share [B,K,H,W]")
    batch_size, kernel_points, height, width = radial.shape
    center_index = kernel_points // 2

    if max_offset is None:
        if "max_offset" not in aux:
            raise KeyError("max_offset is required when CTDA aux does not record it")
        max_offset = float(torch.as_tensor(aux["max_offset"]).detach().cpu())
    max_offset = float(max_offset)
    local_regularization = float(local_regularization)
    if not torch.isfinite(torch.tensor(max_offset)) or max_offset <= 0.0:
        raise ValueError("max_offset must be finite and positive")
    if (
        not torch.isfinite(torch.tensor(local_regularization))
        or local_regularization < 0.0
    ):
        raise ValueError("local_regularization must be finite and nonnegative")

    def target_value(names: tuple[str, ...], logical_name: str) -> tuple[str, Any]:
        for name in names:
            if name in target:
                return name, target[name]
        raise KeyError(f"CTDA target is missing {logical_name}: {list(names)}")

    offset_key, offset_value = target_value(
        ("source_offset_r_pixels_target",), "source radial pixel offset"
    )
    matched_key, matched_value = target_value(
        ("source_matched_fraction_target", "matched_fraction_target"),
        "matched fraction",
    )
    support_key, support_value = target_value(
        ("source_support_target",), "source-support confidence"
    )
    entropy_key, entropy_value = target_value(
        ("source_entropy_target", "source_entropy_map"), "source entropy"
    )

    def raster(value: Any, name: str, *, nearest: bool = False) -> torch.Tensor:
        result = _resize_map(
            value,
            batch_size,
            height,
            width,
            radial.device,
            radial.dtype,
            name,
            mode="nearest" if nearest else "bilinear",
        )
        if not bool(torch.isfinite(result).all()):
            raise ValueError(f"CTDA target field {name} must be finite")
        return result

    raw_offset_pixels = raster(offset_value, offset_key, nearest=True)
    if bool((raw_offset_pixels < 0).any()):
        raise ValueError("source_offset_r_pixels_target must be nonnegative")
    matched_fraction = raster(matched_value, matched_key, nearest=True)
    source_confidence = raster(support_value, support_key, nearest=True)
    source_entropy = raster(entropy_value, entropy_key, nearest=True)
    for name, value in (
        (matched_key, matched_fraction),
        (support_key, source_confidence),
        (entropy_key, source_entropy),
    ):
        if bool((value < -1e-6).any() or (value > 1.0 + 1e-6).any()):
            raise ValueError(f"CTDA target field {name} must lie in [0,1]")
    matched_fraction = matched_fraction.clamp(0, 1)
    source_confidence = source_confidence.clamp(0, 1)
    source_entropy = source_entropy.clamp(0, 1)

    field_masks_value = target.get("field_valid_masks")
    if field_masks_value is not None and not isinstance(field_masks_value, Mapping):
        raise TypeError("field_valid_masks must be a mapping when provided")
    field_masks = field_masks_value or {}

    def field_mask(
        field_key: str, aliases: tuple[str, ...], logical_name: str
    ) -> torch.Tensor:
        candidates = (
            f"{field_key}_valid_mask",
            *aliases,
        )
        value = next((target[name] for name in candidates if name in target), None)
        if value is None:
            value = next(
                (field_masks[name] for name in (field_key, *aliases) if name in field_masks),
                None,
            )
        if value is None:
            raise KeyError(f"CTDA target is missing {logical_name} valid mask")
        return raster(value, f"{logical_name}_valid_mask", nearest=True).gt(0.5).to(
            radial.dtype
        )

    offset_valid = field_mask(
        offset_key,
        (
            "source_offset_r_target_valid_mask",
            "source_offset_r_valid_mask",
            "offset_r_valid_mask",
        ),
        "source offset",
    )
    matched_valid = field_mask(
        matched_key,
        (
            "source_matched_fraction_target_valid_mask",
            "matched_fraction_valid_mask",
        ),
        "matched fraction",
    )
    support_valid = field_mask(
        support_key,
        ("source_support_valid_mask",),
        "source support",
    )
    entropy_valid = field_mask(
        entropy_key,
        ("source_entropy_valid_mask", "entropy_valid_mask"),
        "source entropy",
    )

    if "valid" not in target:
        raise KeyError("CTDA target is missing per-sample valid")
    sample_valid = torch.as_tensor(target["valid"], device=radial.device, dtype=torch.bool)
    if sample_valid.ndim == 0:
        sample_valid = sample_valid.repeat(batch_size)
    if sample_valid.numel() != batch_size:
        raise ValueError(f"CTDA valid mask must contain exactly {batch_size} values")
    sample_valid = sample_valid.reshape(batch_size, 1, 1, 1).to(radial.dtype)

    geometry = target.get("geometry")
    if not isinstance(geometry, Mapping) or "reference_hw" not in geometry:
        raise KeyError("CTDA target geometry must provide reference_hw")
    reference_hw = torch.as_tensor(
        geometry["reference_hw"], device=radial.device, dtype=radial.dtype
    )
    if reference_hw.shape == (2,):
        reference_hw = reference_hw[None].expand(batch_size, -1)
    if reference_hw.shape != (batch_size, 2):
        raise ValueError("CTDA target reference_hw must have shape [2] or [B,2]")
    if not bool(torch.isfinite(reference_hw).all()) or bool((reference_hw <= 1).any()):
        raise ValueError("CTDA target reference_hw must be finite and greater than one")
    scale_y = (height - 1) / (reference_hw[:, 0] - 1)
    scale_x = (width - 1) / (reference_hw[:, 1] - 1)
    # MarineDebris fixed letterboxing is isotropic.  The geometric mean remains
    # well-defined if a diagnostic call uses slightly different rounded axes.
    radial_scale = torch.sqrt(scale_x * scale_y).reshape(batch_size, 1, 1, 1)
    target_c4 = raw_offset_pixels * radial_scale

    mask = sample_valid * offset_valid * matched_valid * support_valid * entropy_valid
    if "valid_prior_mask" in target:
        mask = mask * raster(
            target["valid_prior_mask"], "valid_prior_mask", nearest=True
        ).gt(0.5).to(radial.dtype)
    quality_weight = mask * matched_fraction * source_confidence * (1.0 - source_entropy)
    clipped_target = target_c4.clamp(max=max_offset)
    center_logits = radial_logits[:, center_index : center_index + 1]
    quality_denominator = quality_weight.sum()
    if bool(quality_denominator):
        radial_loss = (
            F.binary_cross_entropy_with_logits(
                center_logits,
                clipped_target / max_offset,
                reduction="none",
            )
            * quality_weight
        ).sum() / quality_denominator
    else:
        radial_loss = radial.sum() * 0.0

    mask_denominator = mask.sum()
    if bool(mask_denominator):
        clipped_ratio = (
            target_c4.gt(max_offset).to(radial.dtype) * mask
        ).sum() / mask_denominator
        target_c4_mean = (target_c4 * mask).sum() / mask_denominator
    else:
        clipped_ratio = radial.sum() * 0.0
        target_c4_mean = radial.sum() * 0.0

    other_indices = [index for index in range(kernel_points) if index != center_index]
    if other_indices and bool(mask_denominator):
        other_radial = radial[:, other_indices]
        other_tangential = tangential[:, other_indices]
        local_magnitude = torch.linalg.vector_norm(
            torch.stack((other_radial, other_tangential), dim=2), dim=2
        )
        local_mask = mask.expand(-1, len(other_indices), -1, -1)
        local_loss = (local_magnitude * local_mask).sum() / local_mask.sum()
    else:
        local_loss = radial.sum() * 0.0

    total = radial_loss + local_regularization * local_loss
    return total, {
        "radial_distillation": radial_loss,
        "local_magnitude_regularization": local_loss,
        "target_clipped_ratio": clipped_ratio,
        "target_offset_c4_mean": target_c4_mean,
        "active_weight": quality_weight.sum(),
    }


__all__ = [
    "CTDA",
    "CTDA_RADIAL_DIRECTIONS",
    "CTDA_VARIANTS",
    "GenericDeformableAdapter",
    "ResidualConvAdapter",
    "build_ctda_adapter",
    "loss_ctda_radial",
    "normalize_ctda_variant",
    "normalize_radial_direction",
]
