"""Validated schemas for component-level CAP-FLS physics priors.

Coordinates use source-raster pixels.  ``sonar_origin_xy`` is ordered ``(x,
y)``.  Bearings are radians, positive to image-right, and use the convention
``atan2(x - cx, cy - y)``.  Edge offsets are deliberately exposed as the two
named arrays ``offset_theta`` and ``offset_r``; positive ``offset_r`` means a
near/source component points to a farther/sink component.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np


PAIR_PRIOR_SCHEMA_VERSION = "pair-prior-v1"


def _require_array(name: str, value: Any, ndim: int) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(value).__name__}")
    if value.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}, got shape {value.shape}")
    return value


def _require_float_array(name: str, value: Any, ndim: int) -> np.ndarray:
    array = _require_array(name, value, ndim)
    if array.dtype.kind != "f":
        raise TypeError(f"{name} must have a floating dtype, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def _require_bool_array(name: str, value: Any, ndim: int) -> np.ndarray:
    array = _require_array(name, value, ndim)
    if array.dtype != np.bool_:
        raise TypeError(f"{name} must have bool dtype, got {array.dtype}")
    return array


def _require_bounded(name: str, array: np.ndarray, low: float, high: float) -> None:
    tolerance = 1e-6
    if array.size and (float(array.min()) < low - tolerance or float(array.max()) > high + tolerance):
        raise ValueError(f"{name} must lie in [{low}, {high}]")


def _jsonable(value: Any) -> Any:
    """Convert metadata to strict JSON-compatible Python values."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("metadata contains NaN or Inf")
        return value
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError("metadata contains an array with NaN or Inf")
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    raise TypeError(f"metadata value of type {type(value).__name__} is not JSON serializable")


@dataclass(slots=True)
class PairPrior:
    """Guarded source-to-shadow component relation prior.

    ``offset_theta`` is the wrapped signed sink-minus-source centroid bearing.
    ``offset_r`` is the causal radial gap ``sink.r_min - source.r_max`` in
    source-raster pixels.  ``pair_score`` retains the uncalibrated matcher score;
    ``confidence`` is a separately named bounded heuristic and is not asserted
    to be a calibrated probability.
    """

    source_evidence: np.ndarray
    shadow_evidence: np.ndarray
    source_masks: np.ndarray
    sink_masks: np.ndarray
    source_score: np.ndarray
    sink_score: np.ndarray
    candidate_edges: np.ndarray
    pair_score: np.ndarray
    offset_theta: np.ndarray
    offset_r: np.ndarray
    confidence: np.ndarray
    fan_mask: np.ndarray
    sonar_origin_xy: np.ndarray
    valid: bool
    invalid_reason: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, dict):
            if not isinstance(self.metadata, Mapping):
                raise TypeError("metadata must be a mapping")
            self.metadata = dict(self.metadata)
        self.validate()

    @property
    def image_shape(self) -> tuple[int, int]:
        return int(self.source_evidence.shape[0]), int(self.source_evidence.shape[1])

    @property
    def num_sources(self) -> int:
        return int(self.source_masks.shape[0])

    @property
    def num_sinks(self) -> int:
        return int(self.sink_masks.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.candidate_edges.shape[0])

    @property
    def offset(self) -> np.ndarray:
        """Return ``[delta_theta, delta_r]`` pairs for compatibility.

        Consumers should prefer the named ``offset_theta`` and ``offset_r``
        fields so the order and units cannot be confused.
        """

        return np.column_stack((self.offset_theta, self.offset_r))

    @property
    def delta_theta(self) -> np.ndarray:
        return self.offset_theta

    @property
    def delta_r(self) -> np.ndarray:
        return self.offset_r

    def validate(self) -> None:
        source_evidence = _require_float_array("source_evidence", self.source_evidence, 2)
        shadow_evidence = _require_float_array("shadow_evidence", self.shadow_evidence, 2)
        source_masks = _require_bool_array("source_masks", self.source_masks, 3)
        sink_masks = _require_bool_array("sink_masks", self.sink_masks, 3)
        fan_mask = _require_bool_array("fan_mask", self.fan_mask, 2)
        source_score = _require_float_array("source_score", self.source_score, 1)
        sink_score = _require_float_array("sink_score", self.sink_score, 1)
        pair_score = _require_float_array("pair_score", self.pair_score, 1)
        offset_theta = _require_float_array("offset_theta", self.offset_theta, 1)
        offset_r = _require_float_array("offset_r", self.offset_r, 1)
        confidence = _require_float_array("confidence", self.confidence, 1)
        origin = _require_float_array("sonar_origin_xy", self.sonar_origin_xy, 1)

        edges = _require_array("candidate_edges", self.candidate_edges, 2)
        if edges.dtype.kind not in "iu":
            raise TypeError(f"candidate_edges must have an integer dtype, got {edges.dtype}")
        if edges.shape[1] != 2:
            raise ValueError(f"candidate_edges must have shape [E, 2], got {edges.shape}")
        if origin.shape != (2,):
            raise ValueError(f"sonar_origin_xy must have shape [2], got {origin.shape}")

        image_shape = source_evidence.shape
        if shadow_evidence.shape != image_shape or fan_mask.shape != image_shape:
            raise ValueError("dense evidence maps and fan_mask must share one [H, W] shape")
        if source_masks.shape[1:] != image_shape:
            raise ValueError("source_masks spatial shape does not match the evidence maps")
        if sink_masks.shape[1:] != image_shape:
            raise ValueError("sink_masks spatial shape does not match the evidence maps")

        ns = source_masks.shape[0]
        nt = sink_masks.shape[0]
        edge_count = edges.shape[0]
        if source_score.shape != (ns,):
            raise ValueError(f"source_score must have shape [{ns}], got {source_score.shape}")
        if sink_score.shape != (nt,):
            raise ValueError(f"sink_score must have shape [{nt}], got {sink_score.shape}")
        for name, array in (
            ("pair_score", pair_score),
            ("offset_theta", offset_theta),
            ("offset_r", offset_r),
            ("confidence", confidence),
        ):
            if array.shape != (edge_count,):
                raise ValueError(f"{name} must have shape [{edge_count}], got {array.shape}")

        _require_bounded("source_evidence", source_evidence, 0.0, 1.0)
        _require_bounded("shadow_evidence", shadow_evidence, 0.0, 1.0)
        _require_bounded("source_score", source_score, 0.0, 1.0)
        _require_bounded("sink_score", sink_score, 0.0, 1.0)
        _require_bounded("confidence", confidence, 0.0, 1.0)
        _require_bounded("offset_theta", offset_theta, -math.pi, math.pi)
        if pair_score.size and float(pair_score.min()) < 0.0:
            raise ValueError("pair_score must be non-negative")

        if type(self.valid) is not bool:
            raise TypeError("valid must be a Python bool")
        if self.valid:
            if self.invalid_reason is not None:
                raise ValueError("a valid PairPrior must have invalid_reason=None")
            if image_shape[0] <= 0 or image_shape[1] <= 0:
                raise ValueError("a valid PairPrior must have a non-empty raster")
            if ns == 0 or nt == 0 or edge_count == 0:
                raise ValueError("a valid PairPrior requires source, sink, and edge components")
            if not fan_mask.any():
                raise ValueError("a valid PairPrior requires a non-empty fan_mask")
            if not source_masks.reshape(ns, -1).any(axis=1).all():
                raise ValueError("source_masks contains an empty component")
            if not sink_masks.reshape(nt, -1).any(axis=1).all():
                raise ValueError("sink_masks contains an empty component")
            if np.any(source_masks & ~fan_mask[None, :, :]):
                raise ValueError("source_masks contains pixels outside fan_mask")
            if np.any(sink_masks & ~fan_mask[None, :, :]):
                raise ValueError("sink_masks contains pixels outside fan_mask")
            if np.any(edges < 0):
                raise ValueError("candidate_edges contains a negative component index")
            if np.any(edges[:, 0] >= ns) or np.any(edges[:, 1] >= nt):
                raise ValueError("candidate_edges contains an out-of-range component index")
            if len({(int(i), int(j)) for i, j in edges.tolist()}) != edge_count:
                raise ValueError("candidate_edges contains duplicate source/sink pairs")
            if np.any(offset_r <= 0.0):
                raise ValueError("offset_r must be positive for every causal source-to-sink edge")
        else:
            if not isinstance(self.invalid_reason, str) or not self.invalid_reason.strip():
                raise ValueError("an invalid PairPrior requires a non-empty invalid_reason")

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serializable representation."""

        payload = {
            "schema_version": PAIR_PRIOR_SCHEMA_VERSION,
            "source_evidence": self.source_evidence,
            "shadow_evidence": self.shadow_evidence,
            "source_masks": self.source_masks,
            "sink_masks": self.sink_masks,
            "source_score": self.source_score,
            "sink_score": self.sink_score,
            "candidate_edges": self.candidate_edges,
            "pair_score": self.pair_score,
            "offset_theta": self.offset_theta,
            "offset_r": self.offset_r,
            "offset_columns": ["delta_theta_radians", "delta_r_pixels"],
            "offset": self.offset,
            "confidence": self.confidence,
            "fan_mask": self.fan_mask,
            "sonar_origin_xy": self.sonar_origin_xy,
            "valid": self.valid,
            "invalid_reason": self.invalid_reason,
            "metadata": self.metadata,
        }
        return _jsonable(payload)

    as_dict = to_dict


__all__ = ["PAIR_PRIOR_SCHEMA_VERSION", "PairPrior"]
