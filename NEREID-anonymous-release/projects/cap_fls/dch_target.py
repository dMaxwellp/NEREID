"""Minimal scalar configuration for thresholded DCH edge-flow targets."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


DCH_FLOW_SCALE_QUANTILE = 0.95
DCH_OCCUPANCY_THRESHOLD = 0.05


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validate_dch_config(
    section: Mapping[str, Any], *, require_flow_scale: bool
) -> None:
    """Validate only the scalar settings used by the DCH implementation."""

    if not isinstance(section, Mapping):
        raise TypeError("dch must be a mapping")
    quantile = _finite_number(
        section.get("flow_scale_quantile"), "dch.flow_scale_quantile"
    )
    if quantile != DCH_FLOW_SCALE_QUANTILE:
        raise ValueError(
            "dch.flow_scale_quantile must equal the configured global Q0.95 rule"
        )
    threshold = _finite_number(
        section.get("occupancy_threshold"), "dch.occupancy_threshold"
    )
    if not 0.0 < threshold <= 1.0:
        raise ValueError("dch.occupancy_threshold must lie in (0, 1]")
    if section.get("flow_scale") is None:
        if require_flow_scale:
            raise ValueError("DCH training requires a positive global flow_scale")
        return
    scale = _finite_number(section["flow_scale"], "dch.flow_scale")
    if scale <= 0.0:
        raise ValueError("dch.flow_scale must be positive")


__all__ = [
    "DCH_FLOW_SCALE_QUANTILE",
    "DCH_OCCUPANCY_THRESHOLD",
    "validate_dch_config",
]
