"""Synchronized transforms for prebuilt compact supervision targets."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from projects.cap_fls.models.dch import build_outward_graph

from .augmentation import (
    AugmentSpec,
    IDENTITY_PROFILE,
    SONAR_GLOBAL_SYNC_PROFILE,
    SONAR_PHOTO_PROFILE,
    has_spatial_transform,
    homography_matrix,
    spatial_scale_and_orthogonal,
    transform_xy,
    warp_native_array,
)


_MASS_FIELDS = (
    "source_mass_map",
    "sink_mass_map",
    "matched_mass_map",
    "unmatched_mass_map",
)
_TARGET_FIELDS = (
    "source_support_target",
    "sink_support_target",
    "source_matched_fraction_target",
    "source_unmatched_fraction_target",
    "source_offset_r_target",
    "source_entropy_target",
)


def _raster(payload: Mapping[str, Any], key: str, hw: tuple[int, int]) -> torch.Tensor:
    value = payload.get(key)
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError(f"target field {key!r} must be a [H,W] tensor")
    if tuple(value.shape) != hw:
        raise ValueError(f"target field {key!r} differs from the canonical shape")
    value = value.detach().to(dtype=torch.float32, device="cpu")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"target field {key!r} contains non-finite values")
    return value[None, None]


def _warp_raster(
    payload: Mapping[str, Any],
    key: str,
    hw: tuple[int, int],
    spec: AugmentSpec | None,
    *,
    mode: str,
    preserve_sum: bool = False,
) -> torch.Tensor:
    value = _raster(payload, key, hw)
    if spec is None or not has_spatial_transform(spec):
        return value
    original = value[0, 0].numpy()
    warped = warp_native_array(
        original,
        spec,
        interpolation=cv2.INTER_NEAREST if mode == "nearest" else cv2.INTER_LINEAR,
        border_value=0,
    ).astype(np.float32, copy=False)
    if preserve_sum:
        before = float(original.astype(np.float64).sum())
        after = float(warped.astype(np.float64).sum())
        if after > 0.0:
            warped *= before / after
    if not np.isfinite(warped).all():
        raise ValueError(f"spatial transform made target field {key!r} non-finite")
    return torch.from_numpy(np.ascontiguousarray(warped))[None, None]


def _transform_point(point_xy: torch.Tensor, matrix: np.ndarray) -> torch.Tensor:
    transformed = transform_xy(point_xy.detach().cpu().numpy(), matrix)[0]
    return torch.tensor(transformed, dtype=torch.float32)


def _payload_origin(payload: Mapping[str, Any]) -> torch.Tensor:
    for container in (payload, payload.get("metadata", {})):
        if not isinstance(container, Mapping):
            continue
        for key in ("origin_xy", "sonar_origin_xy", "origin"):
            if key in container:
                origin = torch.as_tensor(container[key], dtype=torch.float32).reshape(-1)
                if origin.shape == (2,) and bool(torch.isfinite(origin).all()):
                    return origin
    raise ValueError("compact target lacks a finite origin_xy")


def _public_geometry(
    configured: Mapping[str, Any],
    spec: AugmentSpec,
    target_hw: tuple[int, int],
) -> dict[str, torch.Tensor]:
    target_h, target_w = target_hw
    reference = torch.as_tensor(
        configured.get("reference_hw", target_hw), dtype=torch.float32
    ).reshape(-1)
    expected = torch.tensor([target_h, target_w], dtype=torch.float32)
    if reference.shape != (2,) or not bool(torch.isfinite(reference).all()):
        raise ValueError("public CTDA reference_hw must be one finite [H,W] pair")
    if not torch.allclose(reference, expected, rtol=0, atol=1e-4):
        raise ValueError("public CTDA geometry must match the model input size")
    origin = torch.as_tensor(
        configured.get("origin_xy", configured.get("origin")), dtype=torch.float32
    ).reshape(-1)
    if origin.shape != (2,) or not bool(torch.isfinite(origin).all()):
        raise ValueError("public CTDA origin_xy must be one finite [x,y] pair")

    matrix = homography_matrix(spec)
    transformed_origin = _transform_point(origin, matrix)
    if "fan_mask" in configured:
        canonical = np.asarray(configured["fan_mask"], dtype=np.uint8)
        if canonical.shape != target_hw:
            raise ValueError("public CTDA fan_mask must match reference_hw")
    else:
        canonical = np.ones(target_hw, dtype=np.uint8)
        content_box = configured.get("content_box_xyxy")
        if content_box is not None:
            box = np.asarray(content_box, dtype=np.float64).reshape(-1)
            if box.shape != (4,) or not np.isfinite(box).all():
                raise ValueError("public CTDA content box must contain four finite values")
            x0, y0, x1, y1 = box.tolist()
            if not (0.0 <= x0 < x1 <= target_w and 0.0 <= y0 < y1 <= target_h):
                raise ValueError("public CTDA content box lies outside the input")
            yy, xx = np.mgrid[:target_h, :target_w]
            canonical = (
                (xx + 0.5 >= x0)
                & (xx + 0.5 < x1)
                & (yy + 0.5 >= y0)
                & (yy + 0.5 < y1)
            ).astype(np.uint8)
    transformed_fan = cv2.warpPerspective(
        canonical,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    if canonical.any() and not transformed_fan.any():
        raise RuntimeError("public CTDA support disappeared under augmentation")
    determinant = float(np.linalg.det(matrix[:2, :2]))
    if abs(determinant) <= 1e-12:
        raise ValueError("public CTDA transform is singular")
    return {
        "origin_xy": transformed_origin,
        "reference_hw": reference,
        "fan_mask": torch.from_numpy(np.ascontiguousarray(transformed_fan)),
        "tangential_handedness": torch.tensor(
            -1.0 if determinant < 0.0 else 1.0, dtype=torch.float32
        ),
        "augmentation_derived": torch.tensor(True, dtype=torch.bool),
        "target_xy_homography": torch.tensor(matrix, dtype=torch.float32),
    }


def transform_compact_target(
    payload: Mapping[str, Any],
    target_hw: Sequence[int],
    *,
    include_dch_flow: bool = False,
    dch_feature_hw: Sequence[int] | None = None,
    augment_spec: AugmentSpec | None = None,
    public_ctda_geometry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Transform one canonical compact target without consulting external state."""

    target = (int(target_hw[0]), int(target_hw[1]))
    if min(target) <= 0:
        raise ValueError("target_hw must be positive")
    fan_value = payload.get("fan_mask")
    if not isinstance(fan_value, torch.Tensor) or fan_value.ndim != 2:
        raise ValueError("compact fan_mask must be a [H,W] tensor")
    source = tuple(int(value) for value in fan_value.shape)
    if source != target:
        raise ValueError("prebuilt compact rasters must match the configured input_size")
    if augment_spec is not None:
        if augment_spec.profile_id not in {
            IDENTITY_PROFILE,
            SONAR_PHOTO_PROFILE,
            SONAR_GLOBAL_SYNC_PROFILE,
        }:
            raise ValueError(
                f"compact target cannot synchronize profile {augment_spec.profile_id!r}"
            )
        if augment_spec.source_hw != source or augment_spec.target_hw != target:
            raise ValueError("augmentation geometry differs from the compact raster")

    flags: dict[str, bool] = {}
    for key in ("valid", "relation_valid", "valid_empty", "aux_invalid", "dch_valid"):
        value = payload.get(key)
        if type(value) is not bool:
            raise ValueError(f"compact target field {key!r} must be a Python boolean")
        flags[key] = value
    if flags["valid"] is not flags["relation_valid"]:
        raise ValueError("compact valid must equal relation_valid")
    if sum(int(flags[key]) for key in ("relation_valid", "valid_empty", "aux_invalid")) != 1:
        raise ValueError("compact sample must have exactly one supervision state")
    if flags["dch_valid"] is not (flags["relation_valid"] or flags["valid_empty"]):
        raise ValueError("compact dch_valid is inconsistent with the supervision state")
    output: dict[str, Any] = {
        key: torch.tensor(value, dtype=torch.bool) for key, value in flags.items()
    }

    fan = _warp_raster(payload, "fan_mask", source, augment_spec, mode="nearest")[0].gt(0.5)
    output["fan_mask"] = fan
    for key in _MASS_FIELDS:
        output[key] = _warp_raster(
            payload, key, source, augment_spec, mode="bilinear", preserve_sum=True
        )[0].clamp_min(0.0)

    native_scale = 1.0
    native_orthogonal = np.eye(2, dtype=np.float64)
    if augment_spec is not None:
        native_scale, native_orthogonal = spatial_scale_and_orthogonal(augment_spec)
    diagonal = max(math.hypot(*target), 1.0)
    for key in _TARGET_FIELDS:
        mask_key = f"{key}_valid_mask"
        original_value = _raster(payload, key, source)
        original_mask = _raster(payload, mask_key, source).gt(0.5)
        original_has_positive = bool(((original_value > 0.0) & original_mask).any())
        transformed = _warp_raster(
            payload, key, source, augment_spec, mode="nearest"
        )[0]
        if key == "source_offset_r_target":
            transformed *= native_scale
        transformed = transformed.clamp(0.0, 1.0)
        field_mask = _warp_raster(
            payload, mask_key, source, augment_spec, mode="nearest"
        )[0].gt(0.5) & fan
        if original_has_positive and not bool(((transformed > 0.0) & field_mask).any()):
            field_mask = torch.zeros_like(field_mask)
        output[mask_key] = field_mask
        output[key] = transformed * field_mask.to(transformed.dtype)

    output["entropy_map"] = _warp_raster(
        payload, "entropy_map", source, augment_spec, mode="bilinear"
    )[0]
    theta = _raster(payload, "offset_theta", source)
    theta_sin = theta.sin()
    theta_cos = theta.cos()
    if augment_spec is not None and has_spatial_transform(augment_spec):
        sin_array = warp_native_array(
            theta_sin[0, 0].numpy(),
            augment_spec,
            interpolation=cv2.INTER_LINEAR,
            border_value=0,
        )
        cos_array = warp_native_array(
            theta_cos[0, 0].numpy(),
            augment_spec,
            interpolation=cv2.INTER_LINEAR,
            border_value=0,
        )
        vector_x = (
            native_orthogonal[0, 0] * cos_array
            + native_orthogonal[0, 1] * sin_array
        )
        vector_y = (
            native_orthogonal[1, 0] * cos_array
            + native_orthogonal[1, 1] * sin_array
        )
        theta_cos = torch.from_numpy(
            np.ascontiguousarray(vector_x.astype(np.float32, copy=False))
        )[None, None]
        theta_sin = torch.from_numpy(
            np.ascontiguousarray(vector_y.astype(np.float32, copy=False))
        )[None, None]
    output["offset_theta_map"] = torch.atan2(theta_sin, theta_cos)[0]
    output["valid_prior_mask"] = (
        _warp_raster(payload, "valid_prior_mask", source, augment_spec, mode="nearest")[0].gt(0.5)
        & fan
    )
    raw_offset = _warp_raster(
        payload, "offset_r", source, augment_spec, mode="bilinear"
    )[0]
    output["offset_r_normalized_map"] = (
        raw_offset * native_scale / diagonal
    ).clamp(0.0, 1.0)
    output["source_offset_r_pixels_target"] = (
        output["source_offset_r_target"] * diagonal
    ).clamp_min(0.0)

    matrix = (
        homography_matrix(augment_spec)
        if augment_spec is not None
        else np.eye(3, dtype=np.float64)
    )
    origin = _payload_origin(payload)
    if augment_spec is not None and has_spatial_transform(augment_spec):
        origin = _transform_point(origin, matrix)
    output["geometry"] = {
        "origin_xy": origin,
        "reference_hw": torch.tensor(target, dtype=torch.float32),
        "fan_mask": fan,
    }
    if public_ctda_geometry is not None:
        if augment_spec is None:
            raise ValueError("dynamic public CTDA geometry requires an augmentation spec")
        output["geometry"]["ctda_public_geometry"] = _public_geometry(
            public_ctda_geometry, augment_spec, target
        )
    output["transform"] = {
        "kind": (
            "native_global_sync"
            if augment_spec is not None
            and augment_spec.profile_id == SONAR_GLOBAL_SYNC_PROFILE
            else "canonical"
        ),
        "source_hw": torch.tensor(source),
        "target_hw": torch.tensor(target),
        "resized_hw": torch.tensor(target),
        "offset_xy": torch.tensor([0, 0]),
        "native_xy_homography": torch.tensor(matrix, dtype=torch.float32),
        "composed_xy_homography": torch.tensor(matrix, dtype=torch.float32),
        "reflection": torch.tensor(
            bool(augment_spec.reflection) if augment_spec is not None else False
        ),
        "spatial_fallback_identity": torch.tensor(
            bool(augment_spec.spatial.get("fallback_identity", False))
            if augment_spec is not None
            else False
        ),
    }

    if include_dch_flow:
        if dch_feature_hw is None:
            dch_feature_hw = (max(target[0] // 16, 1), max(target[1] // 16, 1))
        radial_flow, details = rasterize_transport_edge_flow(
            payload,
            target,
            origin,
            (int(dch_feature_hw[0]), int(dch_feature_hw[1])),
            fan,
            native_xy_homography=matrix,
            return_details=True,
        )
        output["radial_edge_flow"] = radial_flow
        output.update(details)
        output["dch_cache_eligible"] = output["dch_valid"].clone()
        if flags["valid_empty"]:
            dch_valid = True
        elif flags["relation_valid"]:
            dch_valid = int(details["dch_represented_relation_count"]) > 0
        else:
            dch_valid = False
        output["dch_valid"] = torch.tensor(dch_valid, dtype=torch.bool)
        if not dch_valid and flags["relation_valid"]:
            output["radial_edge_flow"] = torch.zeros_like(radial_flow)
    return output


def _component_centroids(masks: torch.Tensor) -> torch.Tensor:
    if masks.ndim != 3:
        raise ValueError("component masks must have shape [N,H,W]")
    masks = masks.to(dtype=torch.float64, device="cpu")
    count, height, width = masks.shape
    if count == 0:
        return torch.empty(0, 2, dtype=torch.float64)
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float64),
        torch.arange(width, dtype=torch.float64),
        indexing="ij",
    )
    mass = masks.flatten(1).sum(1)
    if bool((mass <= 0).any()):
        raise ValueError("component masks contain an empty component")
    return torch.stack(
        (
            (masks * xx).flatten(1).sum(1) / mass,
            (masks * yy).flatten(1).sum(1) / mass,
        ),
        dim=1,
    )


def rasterize_transport_edge_flow(
    payload: Mapping[str, Any],
    target_hw: tuple[int, int],
    transformed_origin: torch.Tensor,
    feature_hw: tuple[int, int],
    transformed_fan: torch.Tensor,
    *,
    native_xy_homography: np.ndarray | torch.Tensor | None = None,
    return_details: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compile component coupling into outward C4 graph-edge targets."""

    source_masks = payload.get("source_masks")
    sink_masks = payload.get("sink_masks")
    plan = payload.get("transport_plan")
    if not all(
        isinstance(value, torch.Tensor) for value in (source_masks, sink_masks, plan)
    ):
        raise ValueError("DCH requires source masks, sink masks, and transport plan")
    if source_masks.ndim != 3 or sink_masks.ndim != 3 or plan.ndim != 2:
        raise ValueError("DCH component arrays have invalid ranks")
    if tuple(plan.shape) != (source_masks.shape[0], sink_masks.shape[0]):
        raise ValueError("transport plan shape does not match component counts")
    if tuple(source_masks.shape[1:]) != target_hw or tuple(sink_masks.shape[1:]) != target_hw:
        raise ValueError("DCH component rasters must match the canonical input")
    source_centroid = _component_centroids(source_masks)
    sink_centroid = _component_centroids(sink_masks)
    matrix = (
        np.eye(3, dtype=np.float64)
        if native_xy_homography is None
        else np.asarray(
            torch.as_tensor(native_xy_homography, dtype=torch.float64).cpu()
        ).reshape(3, 3)
    )
    if not np.isfinite(matrix).all():
        raise ValueError("native transform must be finite")

    def transform(points: torch.Tensor) -> torch.Tensor:
        if points.numel() == 0:
            return points
        return torch.from_numpy(transform_xy(points.numpy(), matrix)).to(torch.float64)

    source_centroid = transform(source_centroid)
    sink_centroid = transform(sink_centroid)
    target_h, target_w = target_hw
    feature_h, feature_w = feature_hw
    if min(feature_h, feature_w) <= 0:
        raise ValueError("feature_hw must be positive")
    scale = torch.tensor(
        [
            (feature_w - 1) / max(target_w - 1, 1),
            (feature_h - 1) / max(target_h - 1, 1),
        ],
        dtype=torch.float64,
    )
    feature_origin = transformed_origin.to(dtype=torch.float64, device="cpu") * scale
    source_centroid *= scale
    sink_centroid *= scale
    edge_source, edge_destination, _, _, usable = build_outward_graph(
        feature_origin[None], feature_h, feature_w
    )
    edge_source = edge_source[0].cpu()
    edge_destination = edge_destination[0].cpu()
    usable = usable[0].cpu()
    flow = torch.zeros(int(edge_source.numel()), dtype=torch.float32)
    feature_fan = F.interpolate(
        transformed_fan.to(dtype=torch.float32)[None],
        (feature_h, feature_w),
        mode="nearest",
    )[0, 0].gt(0.5).flatten()
    adjacency: list[list[tuple[int, int]]] = [
        [] for _ in range(feature_h * feature_w)
    ]
    for edge_index in range(int(edge_source.numel())):
        source_node = int(edge_source[edge_index])
        destination_node = int(edge_destination[edge_index])
        if (
            bool(usable[edge_index])
            and bool(feature_fan[source_node])
            and bool(feature_fan[destination_node])
        ):
            adjacency[source_node].append((destination_node, edge_index))

    def nearest_node(point: torch.Tensor) -> int:
        x = min(max(int(round(float(point[0]))), 0), feature_w - 1)
        y = min(max(int(round(float(point[1]))), 0), feature_h - 1)
        return y * feature_w + x

    plan = plan.detach().to(dtype=torch.float64, device="cpu")
    relation_count = int(torch.count_nonzero(plan > 0))
    represented_count = 0
    collapsed_count = 0
    unreachable_count = 0
    path_steps = 0
    transported_steps = 0.0
    represented_mass = 0.0
    for source_index, sink_index in torch.nonzero(plan > 0, as_tuple=False).tolist():
        transported_mass = float(plan[source_index, sink_index])
        start = nearest_node(source_centroid[source_index])
        goal = nearest_node(sink_centroid[sink_index])
        if start == goal:
            collapsed_count += 1
            continue
        queue: deque[int] = deque([start])
        predecessor: dict[int, tuple[int, int]] = {start: (-1, -1)}
        while queue and goal not in predecessor:
            node = queue.popleft()
            for next_node, edge_index in adjacency[node]:
                if next_node not in predecessor:
                    predecessor[next_node] = (node, edge_index)
                    queue.append(next_node)
        if goal not in predecessor:
            unreachable_count += 1
            continue
        node = goal
        steps = 0
        while node != start:
            previous, edge_index = predecessor[node]
            flow[edge_index] += transported_mass
            node = previous
            steps += 1
        represented_count += 1
        path_steps += steps
        transported_steps += transported_mass * steps
        represented_mass += transported_mass
    if not return_details:
        return flow
    mean_path = path_steps / represented_count if represented_count else 0.0
    mass_weighted_path = (
        transported_steps / represented_mass if represented_mass > 0.0 else 0.0
    )
    fully_represented = (
        relation_count > 0
        and represented_count == relation_count
        and collapsed_count == 0
        and unreachable_count == 0
    )
    return flow, {
        "dch_path_length": torch.tensor(mean_path, dtype=torch.float32),
        "dch_path_steps_total": torch.tensor(float(path_steps)),
        "dch_relation_path_count": torch.tensor(represented_count, dtype=torch.int64),
        "dch_mass_weighted_path_length": torch.tensor(
            mass_weighted_path, dtype=torch.float32
        ),
        "dch_transport_relation_count": torch.tensor(relation_count, dtype=torch.int64),
        "dch_represented_relation_count": torch.tensor(
            represented_count, dtype=torch.int64
        ),
        "dch_collapsed_relation_count": torch.tensor(collapsed_count, dtype=torch.int64),
        "dch_unreachable_relation_count": torch.tensor(
            unreachable_count, dtype=torch.int64
        ),
        "dch_positive_representable": torch.tensor(
            fully_represented, dtype=torch.bool
        ),
    }


__all__ = ["rasterize_transport_edge_flow", "transform_compact_target"]
