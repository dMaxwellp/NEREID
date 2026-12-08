"""Directional Edge-Flow v0: outward occupancy, magnitude, and divergence.

The regularizer constructs a fixed adjacent-cell graph at the supplied C4
resolution.  Every usable edge is oriented from smaller to larger sonar range.
Its incidence convention is ``-1`` at the source and ``+1`` at the destination,
so positive target divergence denotes a downstream sink.

This is the deliberately narrow first DCH-stage objective.  It must not be
described as a complete Connection--Hodge module until a verified 2-D cell
complex, B2 operator, and ``B1 @ B2 == 0`` are implemented.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from projects.cap_fls.dch_target import DCH_OCCUPANCY_THRESHOLD


@dataclass
class DCHResult:
    loss: torch.Tensor
    occupancy_loss: torch.Tensor
    magnitude_loss: torch.Tensor
    # Aggregate edge-flow diagnostic; training uses the two component losses.
    flow_loss: torch.Tensor
    divergence_loss: torch.Tensor
    occupancy_logits: torch.Tensor
    predicted_occupancy: torch.Tensor
    predicted_magnitude: torch.Tensor
    target_occupancy: torch.Tensor
    target_magnitude: torch.Tensor
    predicted_flow: torch.Tensor
    target_flow: torch.Tensor
    raw_target_flow: torch.Tensor
    predicted_divergence: torch.Tensor
    target_divergence: torch.Tensor
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    # Fan/geometric weights on the thresholded positive subgraph only.
    # Occupancy classification support is carried separately below.
    edge_weight: torch.Tensor
    occupancy_supervision: torch.Tensor
    negative_reliability: torch.Tensor
    diagnostics: dict[str, torch.Tensor]


def _origin_at_feature(
    geometry: Any,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if geometry is not None and not isinstance(geometry, Mapping):
        raise TypeError("DCH geometry must be a mapping or None")
    geometry = geometry or {}
    value = geometry.get("origin_xy", geometry.get("origin"))
    if value is None:
        origin = torch.tensor(
            [(width - 1) / 2.0, float(height - 1)], device=device, dtype=dtype
        ).repeat(batch_size, 1)
    else:
        origin = torch.as_tensor(value, device=device, dtype=dtype)
        if origin.shape == (2,):
            origin = origin[None].expand(batch_size, -1)
        if origin.shape != (batch_size, 2):
            raise ValueError("origin_xy must have shape [2] or [B,2]")
    reference = geometry.get("reference_hw")
    if reference is not None:
        reference = torch.as_tensor(reference, device=device, dtype=dtype)
        if reference.shape == (2,):
            reference = reference[None].expand(batch_size, -1)
        if reference.shape != (batch_size, 2):
            raise ValueError("reference_hw must have shape [2] or [B,2]")
        scale_x = (width - 1) / (reference[:, 1] - 1).clamp_min(1)
        scale_y = (height - 1) / (reference[:, 0] - 1).clamp_min(1)
        origin = origin * torch.stack((scale_x, scale_y), dim=1)
    return origin


def _as_raster(
    value: Any,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
    *,
    nearest: bool = False,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1, 1, 1, 1).expand(
            batch_size, 1, height, width
        )
    elif tensor.ndim == 2:
        tensor = tensor[None, None]
    elif tensor.ndim == 3:
        tensor = tensor[:, None] if tensor.shape[0] in {1, batch_size} else tensor[None]
    if tensor.ndim != 4:
        raise ValueError(f"{name} must be a raster [H,W], [B,H,W], or [B,C,H,W]")
    if tensor.shape[0] == 1 and batch_size > 1:
        tensor = tensor.expand(batch_size, -1, -1, -1)
    if tensor.shape[0] != batch_size:
        raise ValueError(f"{name} batch does not match features")
    if tensor.shape[1] != 1:
        tensor = tensor.mean(dim=1, keepdim=True)
    if tensor.shape[-2:] != (height, width):
        if nearest:
            tensor = F.interpolate(tensor, (height, width), mode="nearest")
        else:
            tensor = F.interpolate(tensor, (height, width), mode="bilinear", align_corners=False)
    return tensor[:, 0]


def build_outward_graph(
    origin: torch.Tensor, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return batch edge indices and polar displacement for a fixed grid graph."""

    device, dtype = origin.device, origin.dtype
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    index = torch.arange(height * width, device=device).reshape(height, width)
    first = torch.cat((index[:, :-1].reshape(-1), index[:-1, :].reshape(-1)))
    second = torch.cat((index[:, 1:].reshape(-1), index[1:, :].reshape(-1)))
    x_flat, y_flat = xx.reshape(-1), yy.reshape(-1)

    dx = x_flat[None] - origin[:, 0, None]
    dy = y_flat[None] - origin[:, 1, None]
    radius = torch.sqrt(dx.square() + dy.square())
    bearing = torch.atan2(dx, -dy)
    r_first, r_second = radius[:, first], radius[:, second]
    swap = r_first > r_second
    first_b = first[None].expand(origin.shape[0], -1)
    second_b = second[None].expand(origin.shape[0], -1)
    source = torch.where(swap, second_b, first_b)
    destination = torch.where(swap, first_b, second_b)
    source_r = radius.gather(1, source)
    destination_r = radius.gather(1, destination)
    delta_r = destination_r - source_r
    source_theta = bearing.gather(1, source)
    destination_theta = bearing.gather(1, destination)
    delta_theta = torch.remainder(destination_theta - source_theta + math.pi, 2 * math.pi) - math.pi
    usable = delta_r > 1e-6
    return source, destination, delta_r, delta_theta, usable


def _gather_nodes(value: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    # value [B,N,D], index [B,E]
    return value.gather(1, index[..., None].expand(-1, -1, value.shape[-1]))


def _edge_divergence(
    flow: torch.Tensor, source: torch.Tensor, destination: torch.Tensor, node_count: int
) -> torch.Tensor:
    divergence = flow.new_zeros(flow.shape[0], node_count)
    divergence.scatter_add_(1, source, -flow)
    divergence.scatter_add_(1, destination, flow)
    return divergence


_DCH_DIAGNOSTIC_NAMES = (
    "positive_edges",
    "active_edges",
    "candidate_edges",
    "raw_support_edges",
    "retained_raw_support_ratio",
    "threshold_empty",
    "occupancy_active_edges",
    "occupancy_negative_edges",
    "negative_reliability",
    "target_flow_q50",
    "target_flow_q95",
    "target_flow_max",
    "path_length",
    "flow_normalization_scale",
    "zero_predictor_loss",
    "zero_predictor_occupancy_loss",
    "zero_predictor_magnitude_loss",
    "zero_predictor_divergence_loss",
    "constant_predictor_loss",
    "constant_predictor_occupancy_loss",
    "constant_predictor_magnitude_loss",
    "constant_predictor_divergence_loss",
    "transport_relation_count",
    "represented_relation_count",
    "collapsed_relation_count",
    "unreachable_relation_count",
    "positive_representable",
)


class DCHReg(nn.Module):
    """Directional edge occupancy and positive-magnitude regularizer.

    Aggregate path flow is normalized by one frozen train-split scale before a
    positive occupancy threshold is applied. Magnitude and divergence are then
    restricted to the retained positive subgraph. Curl and connection terms
    remain disabled until a real 2-D cell complex and ``B1 @ B2 == 0`` exist.
    """

    def __init__(
        self,
        in_channels: int = 1024,
        embed_channels: int = 32,
        enabled: bool = True,
        lambda_flow: float = 0.05,
        lambda_div: float = 0.02,
        *,
        lambda_occupancy: float | None = None,
        lambda_magnitude: float | None = None,
        negative_positive_ratio: float = 3.0,
        eps_flow: float = 1e-6,
        flow_scale: float = 1.0,
        occupancy_threshold: float = DCH_OCCUPANCY_THRESHOLD,
        use_curl: bool = False,
        use_connection: bool = False,
    ) -> None:
        super().__init__()
        in_channels, embed_channels = int(in_channels), int(embed_channels)
        if in_channels <= 0 or embed_channels <= 0:
            raise ValueError("in_channels and embed_channels must be positive")
        if type(use_curl) is not bool or type(use_connection) is not bool:
            raise TypeError("use_curl and use_connection must be booleans")
        if use_curl:
            raise ValueError("use_curl must be false until a verified B2 complex exists")
        if use_connection:
            raise ValueError(
                "use_connection must be false until a verified connection objective exists"
            )
        lambda_occupancy = (
            float(lambda_flow) if lambda_occupancy is None else float(lambda_occupancy)
        )
        lambda_magnitude = (
            float(lambda_flow) if lambda_magnitude is None else float(lambda_magnitude)
        )
        weights = (
            float(lambda_flow),
            float(lambda_div),
            lambda_occupancy,
            lambda_magnitude,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in weights):
            raise ValueError("DCH loss weights must be finite and nonnegative")
        negative_positive_ratio = float(negative_positive_ratio)
        if (
            not math.isfinite(negative_positive_ratio)
            or negative_positive_ratio <= 0.0
            or negative_positive_ratio > 3.0
        ):
            raise ValueError("negative_positive_ratio must lie in (0, 3]")
        eps_flow = float(eps_flow)
        if not math.isfinite(eps_flow) or eps_flow < 0.0:
            raise ValueError("eps_flow must be finite and nonnegative")
        if isinstance(flow_scale, bool):
            raise TypeError("flow_scale must be a finite positive number")
        flow_scale = float(flow_scale)
        if not math.isfinite(flow_scale) or flow_scale <= 0.0:
            raise ValueError("flow_scale must be finite and positive")
        if isinstance(occupancy_threshold, bool):
            raise TypeError("occupancy_threshold must be a number in [0, 1]")
        occupancy_threshold = float(occupancy_threshold)
        if (
            not math.isfinite(occupancy_threshold)
            or occupancy_threshold < 0.0
            or occupancy_threshold > 1.0
        ):
            raise ValueError("occupancy_threshold must lie in [0, 1]")
        self.in_channels = in_channels
        self.enabled = bool(enabled)
        self.lambda_flow = float(lambda_flow)
        self.lambda_occupancy = lambda_occupancy
        self.lambda_magnitude = lambda_magnitude
        self.lambda_div = float(lambda_div)
        self.negative_positive_ratio = negative_positive_ratio
        self.eps_flow = eps_flow
        # Target scalars stay in the resolved run configuration rather than
        # the learned state dictionary.
        self.flow_scale = flow_scale
        self.occupancy_threshold = occupancy_threshold
        self.use_curl = False
        self.use_connection = False

        self.projection = nn.Conv2d(in_channels, embed_channels, 1, bias=False)
        self.edge_encoder = nn.Sequential(
            nn.Linear(4 * embed_channels + 2, embed_channels),
            nn.GELU(),
        )
        self.occupancy_head = nn.Linear(embed_channels, 1)
        self.magnitude_head = nn.Linear(embed_channels, 1)
        nn.init.normal_(self.occupancy_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.occupancy_head.bias, -2.0)
        nn.init.normal_(self.magnitude_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.magnitude_head.bias, -4.0)

    @staticmethod
    def _differentiable_zero(*values: torch.Tensor) -> torch.Tensor:
        if not values:
            raise ValueError("at least one tensor is required")
        return sum((value.sum() for value in values), values[0].new_zeros(())) * 0.0

    def _zero_result(self, features: torch.Tensor) -> DCHResult:
        zero = features.sum() * 0.0
        batch = features.shape[0] if features.ndim else 1
        empty_float = features.new_zeros(batch, 0)
        empty_bool = torch.empty(batch, 0, dtype=torch.bool, device=features.device)
        empty_long = torch.empty(batch, 0, dtype=torch.long, device=features.device)
        nodes = features.new_zeros(batch, 0)
        diagnostics = {
            name: features.new_zeros(batch) for name in _DCH_DIAGNOSTIC_NAMES
        }
        return DCHResult(
            loss=zero,
            occupancy_loss=zero,
            magnitude_loss=zero,
            flow_loss=zero,
            divergence_loss=zero,
            occupancy_logits=empty_float,
            predicted_occupancy=empty_float,
            predicted_magnitude=empty_float,
            target_occupancy=empty_bool,
            target_magnitude=empty_float,
            predicted_flow=empty_float,
            target_flow=empty_float,
            raw_target_flow=empty_float,
            predicted_divergence=nodes,
            target_divergence=nodes,
            edge_src=empty_long,
            edge_dst=empty_long,
            edge_weight=empty_float,
            occupancy_supervision=empty_bool,
            negative_reliability=features.new_zeros(batch),
            diagnostics=diagnostics,
        )

    @staticmethod
    def _valid_vector(value: Any, reference: torch.Tensor) -> torch.Tensor:
        valid = torch.as_tensor(value, device=reference.device, dtype=torch.bool)
        batch_size = reference.shape[0]
        if valid.ndim == 0:
            valid = valid.repeat(batch_size)
        if valid.numel() != batch_size:
            raise ValueError(f"DCH valid mask must contain exactly {batch_size} values")
        return valid.reshape(batch_size)

    def _hard_negative_mask(
        self,
        occupancy_logits: torch.Tensor,
        positive: torch.Tensor,
        active: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        selected = torch.zeros_like(active)
        for batch_index in range(active.shape[0]):
            if not bool(valid[batch_index]):
                continue
            negatives = torch.nonzero(
                active[batch_index] & ~positive[batch_index], as_tuple=False
            ).flatten()
            if negatives.numel() == 0:
                continue
            positive_count = int(positive[batch_index].sum())
            if positive_count == 0:
                # An explicit valid-empty record contributes a well-defined
                # occupancy-negative objective, and nothing to magnitude/div.
                selected[batch_index, negatives] = True
                continue
            keep = min(
                negatives.numel(),
                max(1, int(math.ceil(self.negative_positive_ratio * positive_count))),
            )
            hardness = occupancy_logits[batch_index, negatives].detach()
            order = torch.argsort(hardness, descending=True, stable=True)
            selected[batch_index, negatives[order[:keep]]] = True
        return selected

    def _mean_over_samples(
        self,
        values: torch.Tensor,
        masks: list[torch.Tensor],
        sample_selector: torch.Tensor,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        sample_losses: list[torch.Tensor] = []
        for batch_index, mask in enumerate(masks):
            if bool(sample_selector[batch_index]) and bool(mask.any()):
                sample_losses.append(values[batch_index, mask].mean())
        if sample_losses:
            return torch.stack(sample_losses).mean()
        return self._differentiable_zero(fallback)

    def _diagnostics(
        self,
        raw_target: torch.Tensor,
        target_magnitude: torch.Tensor,
        raw_support: torch.Tensor,
        positive: torch.Tensor,
        occupancy_candidate: torch.Tensor,
        positive_edge_weight: torch.Tensor,
        selected_negative: torch.Tensor,
        scale: torch.Tensor,
        valid: torch.Tensor,
        source: torch.Tensor,
        destination: torch.Tensor,
        target_divergence: torch.Tensor,
        active_nodes: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = raw_target.shape[0]
        diagnostics = {
            name: raw_target.new_zeros(batch_size) for name in _DCH_DIAGNOSTIC_NAMES
        }
        epsilon = max(torch.finfo(raw_target.dtype).eps, 1e-6)
        for batch_index in range(batch_size):
            if not bool(valid[batch_index]):
                continue
            active_mask = positive_edge_weight[batch_index].gt(0)
            candidate_mask = occupancy_candidate[batch_index]
            raw_support_mask = raw_support[batch_index] & candidate_mask
            positive_mask = positive[batch_index]
            active_count = int(active_mask.sum())
            candidate_count = int(candidate_mask.sum())
            raw_support_count = int(raw_support_mask.sum())
            positive_count = int(positive_mask.sum())
            # ``active_edges`` is the paper's thresholded divergence subgraph;
            # ``candidate_edges`` is the full fan-valid occupancy domain.
            diagnostics["active_edges"][batch_index] = float(active_count)
            diagnostics["positive_edges"][batch_index] = float(positive_count)
            diagnostics["candidate_edges"][batch_index] = float(candidate_count)
            diagnostics["raw_support_edges"][batch_index] = float(raw_support_count)
            diagnostics["retained_raw_support_ratio"][batch_index] = (
                float(positive_count) / float(raw_support_count)
                if raw_support_count
                else 0.0
            )
            diagnostics["threshold_empty"][batch_index] = float(
                raw_support_count > 0 and positive_count == 0
            )
            # Overridden below by the exported component-path diagnostic when
            # available.  Keeping this fallback finite helps synthetic tests.
            diagnostics["path_length"][batch_index] = float(positive_count)
            diagnostics["flow_normalization_scale"][batch_index] = scale[batch_index]
            if positive_count:
                values = raw_target[batch_index, positive_mask]
                # torch.quantile is not implemented for FP16 on every
                # supported backend; diagnostics stay stable under AMP.
                quantile_values = values.float()
                diagnostics["target_flow_q50"][batch_index] = torch.quantile(
                    quantile_values, 0.50
                ).to(values.dtype)
                diagnostics["target_flow_q95"][batch_index] = torch.quantile(
                    quantile_values, 0.95
                ).to(values.dtype)
                diagnostics["target_flow_max"][batch_index] = values.max()
            negative_mask = selected_negative[batch_index]
            supervision_mask = positive_mask | negative_mask
            if not bool(supervision_mask.any()):
                continue

            def occupancy_objective(probability: torch.Tensor) -> torch.Tensor:
                probability = probability.clamp(epsilon, 1.0 - epsilon)
                per_edge = -(
                    positive_mask.to(raw_target.dtype) * probability.log()
                    + (~positive_mask).to(raw_target.dtype)
                    * (1.0 - probability).log()
                )
                terms: list[torch.Tensor] = []
                if positive_count:
                    terms.append(per_edge[positive_mask].mean())
                if bool(negative_mask.any()):
                    terms.append(per_edge[negative_mask].mean())
                return torch.stack(terms).mean()

            zero_occ = occupancy_objective(raw_target.new_tensor(epsilon))
            if positive_count:
                positive_mag = target_magnitude[batch_index, positive_mask]
                zero_mag = F.l1_loss(
                    torch.zeros_like(positive_mag), positive_mag, reduction="mean"
                )
                constant_magnitude = positive_mag.mean()
                constant_mag = F.l1_loss(
                    constant_magnitude.expand_as(positive_mag),
                    positive_mag,
                    reduction="mean",
                )
            else:
                zero_mag = raw_target[batch_index].sum() * 0.0
                constant_magnitude = raw_target.new_zeros(())
                constant_mag = zero_mag

            selected_target = positive_mask[supervision_mask].to(raw_target.dtype)
            prevalence = selected_target.mean().clamp(epsilon, 1.0 - epsilon)
            constant_occ = occupancy_objective(prevalence)

            zero_div = raw_target.new_zeros(())
            constant_div = raw_target.new_zeros(())
            node_mask = active_nodes[batch_index]
            if positive_count and bool(node_mask.any()):
                zero_flow = raw_target[batch_index].new_zeros(active_mask.shape)
                constant_flow = (
                    positive_edge_weight[batch_index].to(raw_target.dtype)
                    * prevalence
                    * constant_magnitude
                )
                zero_prediction_divergence = _edge_divergence(
                    zero_flow[None],
                    source[batch_index : batch_index + 1],
                    destination[batch_index : batch_index + 1],
                    target_divergence.shape[1],
                )[0]
                constant_prediction_divergence = _edge_divergence(
                    constant_flow[None],
                    source[batch_index : batch_index + 1],
                    destination[batch_index : batch_index + 1],
                    target_divergence.shape[1],
                )[0]
                zero_div = (
                    zero_prediction_divergence - target_divergence[batch_index]
                ).abs()[node_mask].mean()
                constant_div = (
                    constant_prediction_divergence - target_divergence[batch_index]
                ).abs()[node_mask].mean()

            diagnostics["zero_predictor_occupancy_loss"][batch_index] = zero_occ
            diagnostics["zero_predictor_magnitude_loss"][batch_index] = zero_mag
            diagnostics["zero_predictor_divergence_loss"][batch_index] = zero_div
            diagnostics["zero_predictor_loss"][batch_index] = (
                self.lambda_occupancy * zero_occ
                + self.lambda_magnitude * zero_mag
                + self.lambda_div * zero_div
            )
            diagnostics["constant_predictor_occupancy_loss"][batch_index] = constant_occ
            diagnostics["constant_predictor_magnitude_loss"][batch_index] = constant_mag
            diagnostics["constant_predictor_divergence_loss"][batch_index] = constant_div
            diagnostics["constant_predictor_loss"][batch_index] = (
                self.lambda_occupancy * constant_occ
                + self.lambda_magnitude * constant_mag
                + self.lambda_div * constant_div
            )
        return diagnostics

    def forward(
        self,
        features: torch.Tensor,
        geometry: Any = None,
        prior: Mapping[str, Any] | None = None,
    ) -> DCHResult:
        if not self.enabled:
            return self._zero_result(features)
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError(
                f"expected features [B,{self.in_channels},H,W], got {tuple(features.shape)}"
            )
        if prior is None:
            raise ValueError("enabled DCH requires an explicit cached edge-flow target")
        valid = self._valid_vector(prior.get("valid", True), features)
        # Keep a graph connection to frozen C4 while leaving every DCH
        # parameter gradient as None, so AdamW truly skips all-invalid batches.
        if not bool(valid.any()):
            return self._zero_result(features)
        batch_size, _, height, width = features.shape
        # Cached edge targets are compiled on an FP64 polar graph.
        # Rebuilding that graph in AMP precision can round a slightly off-grid
        # origin onto an exact bisector, changing edge orientation/eligibility.
        # Keep discrete geometry in FP64 to match the target compiler regardless of
        # the learned feature dtype; only the continuous edge descriptors are
        # cast back to the embedding dtype below.
        origin = _origin_at_feature(
            geometry, batch_size, height, width, features.device, torch.float64
        )
        source, destination, delta_r, delta_theta, usable = build_outward_graph(
            origin, height, width
        )

        embedding = self.projection(features).flatten(2).transpose(1, 2)
        z_source = _gather_nodes(embedding, source)
        z_destination = _gather_nodes(embedding, destination)
        delta = z_destination - z_source
        edge_input = torch.cat(
            (
                z_source,
                z_destination,
                delta,
                delta.abs(),
                delta_r.to(dtype=embedding.dtype)[..., None],
                delta_theta.to(dtype=embedding.dtype)[..., None],
            ),
            dim=-1,
        )
        encoded_edge = self.edge_encoder(edge_input)
        occupancy_logits = self.occupancy_head(encoded_edge).squeeze(-1)
        predicted_occupancy = occupancy_logits.sigmoid()
        predicted_magnitude = self.magnitude_head(encoded_edge).squeeze(-1).sigmoid()
        predicted_flow = predicted_occupancy * predicted_magnitude

        flow_value = None
        flow_key = None
        for key in ("radial_edge_flow", "edge_flow"):
            if key in prior:
                flow_value, flow_key = prior[key], key
                break
        if flow_value is None:
            raise KeyError("DCH target requires an edge-specific radial_edge_flow/edge_flow")
        raw_target_flow = torch.as_tensor(
            flow_value, device=features.device, dtype=torch.float32
        )
        if raw_target_flow.ndim != 2 or raw_target_flow.shape != predicted_flow.shape:
            raise ValueError(
                f"{flow_key} must have exact graph shape {tuple(predicted_flow.shape)}"
            )
        if not bool(torch.isfinite(raw_target_flow).all()) or bool(
            (raw_target_flow < 0).any()
        ):
            raise ValueError("DCH radial target flow must be finite and nonnegative")

        fan_value = None
        if isinstance(geometry, Mapping):
            fan_value = geometry.get("fan_mask")
        if fan_value is None:
            fan_value = prior.get("fan_mask", 1.0)
        fan = _as_raster(
            fan_value,
            batch_size,
            height,
            width,
            features.device,
            torch.float32,
            "fan_mask",
            nearest=True,
        )
        if not bool(torch.isfinite(fan).all()):
            raise ValueError("DCH fan_mask must be finite")
        fan = fan.clamp(0, 1).flatten(1)
        source_fan = fan.gather(1, source)
        destination_fan = fan.gather(1, destination)
        base_edge_weight = usable.to(fan.dtype) * source_fan * destination_fan
        base_active = base_edge_weight.gt(0)
        occupancy_candidate = base_active & valid[:, None]
        # ``raw_support`` records only where aggregated path mass is
        # numerically nonzero.  It is deliberately intersected with the
        # normalized threshold below, including for the tau=0 ablation, so a
        # mathematical zero can never be relabeled as occupied by ``>=``.
        raw_support = raw_target_flow.gt(0.0)
        if bool((raw_support & ~base_active & valid[:, None]).any()):
            raise ValueError("a positive DCH target lies outside the usable fan graph")
        normalized_flow = (raw_target_flow / self.flow_scale).clamp(0.0, 1.0)
        positive = (
            raw_support
            & normalized_flow.ge(self.occupancy_threshold)
            & occupancy_candidate
        )
        target_occupancy = positive
        target_magnitude = normalized_flow * positive.to(normalized_flow.dtype)
        scale = raw_target_flow.new_full((batch_size,), self.flow_scale)

        complete_value = prior.get("dch_positive_representable")
        complete = (
            torch.ones(batch_size, dtype=torch.bool, device=features.device)
            if complete_value is None
            else self._valid_vector(complete_value, features)
        )
        transport_count: torch.Tensor | None = None
        represented_ratio: torch.Tensor | None = None
        negative_reliability = raw_target_flow.new_ones(batch_size)
        if "dch_transport_relation_count" in prior and "dch_represented_relation_count" in prior:
            transport_count = torch.as_tensor(
                prior["dch_transport_relation_count"],
                device=features.device,
                dtype=raw_target_flow.dtype,
            ).reshape(-1)
            represented_count = torch.as_tensor(
                prior["dch_represented_relation_count"],
                device=features.device,
                dtype=raw_target_flow.dtype,
            ).reshape(-1)
            if transport_count.numel() != batch_size or represented_count.numel() != batch_size:
                raise ValueError("DCH relation counts must contain one value per sample")
            if not bool(torch.isfinite(transport_count).all()) or not bool(
                torch.isfinite(represented_count).all()
            ) or bool((transport_count < 0).any()) or bool((represented_count < 0).any()):
                raise ValueError("DCH relation counts must be finite and nonnegative")
            represented_ratio = torch.where(
                transport_count > 0,
                represented_count / transport_count.clamp_min(1.0),
                torch.zeros_like(transport_count),
            ).clamp(0.0, 1.0)

        if "valid_empty" in prior:
            valid_empty = valid & self._valid_vector(prior["valid_empty"], features)
        elif "relation_valid" in prior:
            relation_valid = self._valid_vector(prior["relation_valid"], features)
            valid_empty = valid & ~relation_valid
        elif transport_count is not None:
            # Fallback for synthetic inputs; compact records carry an explicit state.
            valid_empty = valid & transport_count.eq(0) & ~raw_support.any(dim=1)
        else:
            valid_empty = valid & complete & ~raw_support.any(dim=1)
        if bool((valid_empty & raw_support.any(dim=1)).any()):
            raise ValueError("a DCH valid-empty sample cannot carry positive edge flow")
        partial = valid & ~valid_empty & ~complete
        if represented_ratio is not None:
            negative_reliability = torch.where(
                partial, represented_ratio, negative_reliability
            )

        # Complete projections (including explicit valid-empty records) know
        # the full fan graph. Partial projections know only represented paths.
        # If thresholding removes every partial positive, all DCH terms are
        # intentionally skipped rather than manufacturing a full-graph
        # negative target from incomplete evidence.
        negative_candidate = occupancy_candidate
        negative_candidate = torch.where(
            partial[:, None], raw_support & occupancy_candidate, negative_candidate
        )
        partial_threshold_empty = partial & ~positive.any(dim=1)
        negative_candidate = torch.where(
            partial_threshold_empty[:, None],
            torch.zeros_like(negative_candidate),
            negative_candidate,
        )
        selected_negative = self._hard_negative_mask(
            occupancy_logits, positive, negative_candidate, valid
        )
        occupancy_supervision = positive | selected_negative
        occupancy_pixel_loss = F.binary_cross_entropy_with_logits(
            occupancy_logits, target_occupancy.to(features.dtype), reduction="none"
        )
        known_positive = positive
        known_negative = selected_negative
        has_positive = bool(known_positive.any())
        has_negative = bool(known_negative.any())
        if has_positive and has_negative:
            # Reduce over the two known classes globally within the batch.
            # A per-sample mean would give every partial positive-only record
            # a full term while safe negatives occur only in the much rarer
            # complete records, biasing the calibrated optimum toward one.
            occupancy_loss = 0.5 * (
                occupancy_pixel_loss[known_positive].mean()
                + (
                    occupancy_pixel_loss
                    * negative_reliability[:, None].to(occupancy_pixel_loss.dtype)
                )[known_negative].mean()
            )
        elif has_negative:
            # Generator-complete valid-empty records are reliable negative-only
            # evidence and retain their occupancy objective.
            occupancy_loss = (
                occupancy_pixel_loss
                * negative_reliability[:, None].to(occupancy_pixel_loss.dtype)
            )[known_negative].mean()
        elif has_positive and bool((known_positive & complete[:, None]).any()):
            # A complete all-positive graph is also identifiable: the absence
            # of negatives is explicit rather than caused by partial coverage.
            occupancy_loss = occupancy_pixel_loss[known_positive].mean()
        else:
            # Partial path-only records contain no known negatives. Their
            # positive magnitudes/divergence remain supervised, but a one-class
            # occupancy update is not identifiable and would force collapse.
            # Connect the exact zero to C4 only, leaving DCH parameter grads
            # None for this occupancy term.
            occupancy_loss = self._differentiable_zero(features)

        magnitude_pixel_loss = F.l1_loss(
            predicted_magnitude, target_magnitude, reduction="none"
        )
        magnitude_loss = self._mean_over_samples(
            magnitude_pixel_loss,
            [positive[index] for index in range(batch_size)],
            valid,
            features,
        )
        # Compatibility name for callers that previously logged dch_flow.
        flow_loss = magnitude_loss

        # ``edge_weight`` is exclusively the thresholded positive subgraph.
        # Occupancy candidates/negatives are represented separately by
        # ``occupancy_supervision`` and never leak into divergence.
        edge_weight = base_edge_weight.to(features.dtype) * positive.to(features.dtype)
        predicted_masked = predicted_flow * edge_weight
        target_masked = target_magnitude.to(features.dtype) * edge_weight
        node_count = height * width
        predicted_div = _edge_divergence(predicted_masked, source, destination, node_count)
        target_div = _edge_divergence(target_masked, source, destination, node_count)
        active_nodes = edge_weight.new_zeros(batch_size, node_count)
        active_nodes.scatter_add_(1, source, edge_weight)
        active_nodes.scatter_add_(1, destination, edge_weight)
        active_nodes = active_nodes.gt(0)
        positive_samples = positive.any(dim=1) & valid
        divergence_values = (predicted_div - target_div).abs()
        divergence_loss = self._mean_over_samples(
            divergence_values,
            [active_nodes[index] for index in range(batch_size)],
            positive_samples,
            features,
        )

        # Do not attach zero-weight branches to the autograd graph. A numeric
        # ``0 * branch_loss`` still materializes zero parameter gradients, so
        # AdamW would advance moments and weight decay on a head that is meant
        # to be skipped (notably occupancy on partial-only D0 batches when
        # divergence is disabled).
        loss = self._differentiable_zero(features)
        if self.lambda_occupancy > 0.0:
            loss = loss + self.lambda_occupancy * occupancy_loss
        if self.lambda_magnitude > 0.0:
            loss = loss + self.lambda_magnitude * magnitude_loss
        if self.lambda_div > 0.0:
            loss = loss + self.lambda_div * divergence_loss
        diagnostics = self._diagnostics(
            raw_target_flow,
            target_magnitude,
            raw_support,
            positive,
            occupancy_candidate,
            edge_weight,
            selected_negative,
            scale,
            valid,
            source,
            destination,
            target_div,
            active_nodes,
        )
        diagnostics["occupancy_active_edges"] = occupancy_supervision.sum(dim=1).to(
            raw_target_flow.dtype
        )
        diagnostics["occupancy_negative_edges"] = selected_negative.sum(dim=1).to(
            raw_target_flow.dtype
        )
        diagnostics["negative_reliability"] = negative_reliability
        if "dch_path_length" in prior:
            exported_path_length = torch.as_tensor(
                prior["dch_path_length"],
                device=features.device,
                dtype=features.dtype,
            )
            if exported_path_length.ndim == 0:
                exported_path_length = exported_path_length.repeat(batch_size)
            if exported_path_length.numel() != batch_size:
                raise ValueError(
                    f"dch_path_length must contain exactly {batch_size} values"
                )
            exported_path_length = exported_path_length.reshape(batch_size)
            if not bool(torch.isfinite(exported_path_length).all()) or bool(
                (exported_path_length < 0).any()
            ):
                raise ValueError("dch_path_length must be finite and nonnegative")
            diagnostics["path_length"] = torch.where(
                valid, exported_path_length, torch.zeros_like(exported_path_length)
            )
        for prior_name, diagnostic_name in (
            ("dch_transport_relation_count", "transport_relation_count"),
            ("dch_represented_relation_count", "represented_relation_count"),
            ("dch_collapsed_relation_count", "collapsed_relation_count"),
            ("dch_unreachable_relation_count", "unreachable_relation_count"),
            ("dch_positive_representable", "positive_representable"),
        ):
            if prior_name not in prior:
                continue
            exported = torch.as_tensor(
                prior[prior_name], device=features.device, dtype=features.dtype
            )
            if exported.ndim == 0:
                exported = exported.repeat(batch_size)
            if exported.numel() != batch_size:
                raise ValueError(
                    f"{prior_name} must contain exactly {batch_size} values"
                )
            exported = exported.reshape(batch_size)
            if not bool(torch.isfinite(exported).all()) or bool((exported < 0).any()):
                raise ValueError(f"{prior_name} must be finite and nonnegative")
            diagnostics[diagnostic_name] = exported
        return DCHResult(
            loss=loss,
            occupancy_loss=occupancy_loss,
            magnitude_loss=magnitude_loss,
            flow_loss=flow_loss,
            divergence_loss=divergence_loss,
            occupancy_logits=occupancy_logits,
            predicted_occupancy=predicted_occupancy,
            predicted_magnitude=predicted_magnitude,
            target_occupancy=target_occupancy,
            target_magnitude=target_magnitude,
            predicted_flow=predicted_flow,
            target_flow=target_magnitude,
            raw_target_flow=raw_target_flow,
            predicted_divergence=predicted_div,
            target_divergence=target_div,
            edge_src=source,
            edge_dst=destination,
            edge_weight=edge_weight,
            occupancy_supervision=occupancy_supervision,
            negative_reliability=negative_reliability,
            diagnostics=diagnostics,
        )


def loss_dch(
    features: torch.Tensor,
    geometry: Any,
    prior: Mapping[str, Any] | None,
    *,
    module: DCHReg | None = None,
    **module_kwargs: Any,
) -> torch.Tensor:
    if module is None:
        raise ValueError("loss_dch requires a persistent, optimizer-registered DCHReg module")
    if module_kwargs:
        raise ValueError("module_kwargs are invalid when a persistent DCHReg module is supplied")
    regularizer = module
    return regularizer(features, geometry=geometry, prior=prior).loss


__all__ = ["DCHReg", "DCHResult", "build_outward_graph", "loss_dch"]
