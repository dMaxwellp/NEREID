"""Explicit source-raster polar geometry for forward-looking sonar priors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


def _origin_xy(origin_xy: Any) -> tuple[float, float]:
    origin = np.asarray(origin_xy)
    if origin.shape != (2,) or origin.dtype.kind not in "fiu":
        raise ValueError("origin_xy must contain two numeric values ordered (x, y)")
    origin = origin.astype(np.float64, copy=False)
    if not np.isfinite(origin).all():
        raise ValueError("origin_xy contains NaN or Inf")
    return float(origin[0]), float(origin[1])


def wrap_signed_angle(angle: Any) -> Any:
    """Wrap radians to ``[-pi, pi]`` (with ``-pi`` as the canonical endpoint)."""

    wrapped = (np.asarray(angle) + math.pi) % (2.0 * math.pi) - math.pi
    if np.ndim(wrapped) == 0:
        return float(wrapped)
    return wrapped


def signed_bearing(x: Any, y: Any, origin_xy: Sequence[float]) -> Any:
    """Return signed bearing using image coordinates.

    The convention is ``phi = atan2(x - cx, cy - y)``: straight up from a
    bottom-centre sonar is zero, image-right is positive, and image-left is
    negative.
    """

    cx, cy = _origin_xy(origin_xy)
    bearing = np.arctan2(np.asarray(x) - cx, cy - np.asarray(y))
    if np.ndim(bearing) == 0:
        return float(bearing)
    return bearing


def polar_grid(image_shape: Sequence[int], origin_xy: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bearing, range)`` grids in radians and source-raster pixels."""

    if len(image_shape) != 2:
        raise ValueError("image_shape must be (height, width)")
    h, w = int(image_shape[0]), int(image_shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("image_shape must be positive")
    cx, cy = _origin_xy(origin_xy)
    y, x = np.indices((h, w), dtype=np.float64)
    theta = np.arctan2(x - cx, cy - y)
    radius = np.hypot(x - cx, y - cy)
    return theta.astype(np.float32), radius.astype(np.float32)


@dataclass(frozen=True, slots=True)
class PolarMaskSummary:
    """Per-component polar bounds and centroids.

    ``centroid_polar`` columns are ``[theta_radians, range_pixels]``.
    ``theta_minmax`` endpoints are wrapped individually; a component crossing
    the -pi/pi branch cut is therefore represented by ``theta_min > theta_max``.
    """

    theta_minmax: np.ndarray
    r_minmax: np.ndarray
    centroid_polar: np.ndarray
    area: np.ndarray

    def __post_init__(self) -> None:
        count = self.area.shape[0] if isinstance(self.area, np.ndarray) and self.area.ndim == 1 else -1
        if not isinstance(self.theta_minmax, np.ndarray) or self.theta_minmax.shape != (count, 2):
            raise ValueError("theta_minmax must have shape [N, 2]")
        if not isinstance(self.r_minmax, np.ndarray) or self.r_minmax.shape != (count, 2):
            raise ValueError("r_minmax must have shape [N, 2]")
        if not isinstance(self.centroid_polar, np.ndarray) or self.centroid_polar.shape != (count, 2):
            raise ValueError("centroid_polar must have shape [N, 2]")
        if not all(array.dtype.kind == "f" for array in (self.theta_minmax, self.r_minmax, self.centroid_polar)):
            raise TypeError("polar summary coordinates must use floating dtypes")
        if not isinstance(self.area, np.ndarray) or self.area.dtype.kind not in "iu":
            raise TypeError("area must be an integer array")
        if not all(np.isfinite(array).all() for array in (self.theta_minmax, self.r_minmax, self.centroid_polar)):
            raise ValueError("polar summary contains NaN or Inf")
        if np.any(self.area <= 0):
            raise ValueError("polar summary contains an empty component")

    def to_dict(self) -> dict[str, list[Any]]:
        return {
            "theta_minmax": self.theta_minmax.tolist(),
            "r_minmax": self.r_minmax.tolist(),
            "centroid_polar": self.centroid_polar.tolist(),
            "area": self.area.tolist(),
        }


def summarize_polar_masks(masks: np.ndarray, origin_xy: Sequence[float]) -> PolarMaskSummary:
    """Summarize non-empty boolean masks in explicit sonar polar coordinates."""

    if not isinstance(masks, np.ndarray) or masks.ndim != 3:
        raise ValueError("masks must be a numpy array with shape [N, H, W]")
    if masks.dtype != np.bool_:
        raise TypeError(f"masks must have bool dtype, got {masks.dtype}")
    count, h, w = masks.shape
    if count == 0:
        return PolarMaskSummary(
            theta_minmax=np.empty((0, 2), dtype=np.float32),
            r_minmax=np.empty((0, 2), dtype=np.float32),
            centroid_polar=np.empty((0, 2), dtype=np.float32),
            area=np.empty((0,), dtype=np.int64),
        )
    if h <= 0 or w <= 0:
        raise ValueError("mask raster dimensions must be positive")

    theta_grid, radius_grid = polar_grid((h, w), origin_xy)
    cx, cy = _origin_xy(origin_xy)
    theta_minmax = np.empty((count, 2), dtype=np.float32)
    r_minmax = np.empty((count, 2), dtype=np.float32)
    centroid_polar = np.empty((count, 2), dtype=np.float32)
    areas = np.empty((count,), dtype=np.int64)

    for index, mask in enumerate(masks):
        y, x = np.nonzero(mask)
        if x.size == 0:
            raise ValueError(f"masks[{index}] is empty")
        areas[index] = x.size

        centroid_x = float(x.mean())
        centroid_y = float(y.mean())
        centroid_theta = float(signed_bearing(centroid_x, centroid_y, (cx, cy)))
        centroid_r = math.hypot(centroid_x - cx, centroid_y - cy)
        centroid_polar[index] = (centroid_theta, centroid_r)

        component_theta = theta_grid[mask].astype(np.float64, copy=False)
        relative = np.asarray(wrap_signed_angle(component_theta - centroid_theta))
        continuous = centroid_theta + relative
        theta_minmax[index, 0] = float(wrap_signed_angle(float(continuous.min())))
        theta_minmax[index, 1] = float(wrap_signed_angle(float(continuous.max())))

        component_r = radius_grid[mask]
        r_minmax[index] = (float(component_r.min()), float(component_r.max()))

    return PolarMaskSummary(theta_minmax, r_minmax, centroid_polar, areas)


def causal_edge_offsets(
    source_summary: PolarMaskSummary,
    sink_summary: PolarMaskSummary,
    candidate_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return named ``(offset_theta, offset_r)`` arrays for component edges.

    Angular offset is the wrapped sink-minus-source centroid bearing.  Radial
    offset is the conservative causal gap ``sink.r_min - source.r_max``.
    """

    if not isinstance(candidate_edges, np.ndarray) or candidate_edges.ndim != 2 or candidate_edges.shape[1] != 2:
        raise ValueError("candidate_edges must have shape [E, 2]")
    if candidate_edges.dtype.kind not in "iu":
        raise TypeError("candidate_edges must have an integer dtype")
    if candidate_edges.size == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
    if np.any(candidate_edges < 0):
        raise ValueError("candidate_edges contains a negative index")
    if np.any(candidate_edges[:, 0] >= source_summary.area.shape[0]):
        raise ValueError("candidate_edges contains an out-of-range source index")
    if np.any(candidate_edges[:, 1] >= sink_summary.area.shape[0]):
        raise ValueError("candidate_edges contains an out-of-range sink index")

    source_index = candidate_edges[:, 0]
    sink_index = candidate_edges[:, 1]
    offset_theta = wrap_signed_angle(
        sink_summary.centroid_polar[sink_index, 0]
        - source_summary.centroid_polar[source_index, 0]
    )
    offset_r = (
        sink_summary.r_minmax[sink_index, 0]
        - source_summary.r_minmax[source_index, 1]
    )
    return np.asarray(offset_theta, dtype=np.float32), np.asarray(offset_r, dtype=np.float32)


polar_mask_summaries = summarize_polar_masks


__all__ = [
    "PolarMaskSummary",
    "causal_edge_offsets",
    "polar_grid",
    "polar_mask_summaries",
    "signed_bearing",
    "summarize_polar_masks",
    "wrap_signed_angle",
]
