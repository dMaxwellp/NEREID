"""Minimal readers for the prebuilt branch-separated supervision arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


COMPACT_CACHE_SCHEMA = "nereid-compact-cache-v3"


def _bool_masks(
    value: np.ndarray, name: str, hw: tuple[int, int], ndim: int
) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim or tuple(array.shape[-2:]) != hw:
        raise ValueError(f"{name} has an invalid raster shape")
    return array.astype(bool, copy=False)


def _unpack_masks(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    return np.unpackbits(
        np.asarray(value, dtype=np.uint8), bitorder="little", count=count
    ).reshape(shape).astype(bool)


def _pack_masks(value: np.ndarray) -> np.ndarray:
    return np.packbits(
        np.asarray(value, dtype=bool).reshape(-1), bitorder="little"
    ).astype(np.uint8, copy=False)


@dataclass(frozen=True, slots=True)
class CompactCommonRecord:
    image_id: str
    source_hw: tuple[int, int]
    fan_mask: np.ndarray
    source_masks: np.ndarray
    sink_masks: np.ndarray
    source_ids: np.ndarray
    sink_ids: np.ndarray
    source_scores: np.ndarray
    sink_scores: np.ndarray
    relation_edges: np.ndarray
    relation_scores: np.ndarray
    relation_costs: np.ndarray
    relation_legal: np.ndarray
    relation_offsets: np.ndarray
    origin_xy: np.ndarray
    state: str

    def validate(self) -> None:
        if len(self.source_hw) != 2:
            raise ValueError("source_hw must contain exactly [height,width]")
        height, width = (int(v) for v in self.source_hw)
        if not self.image_id or min(height, width) <= 0:
            raise ValueError("compact common record lacks image identity or shape")
        fan = _bool_masks(self.fan_mask, "fan_mask", (height, width), 2)
        sources = _bool_masks(self.source_masks, "source_masks", (height, width), 3)
        sinks = _bool_masks(self.sink_masks, "sink_masks", (height, width), 3)
        source_ids = np.asarray(self.source_ids)
        sink_ids = np.asarray(self.sink_ids)
        if source_ids.ndim != 1 or source_ids.dtype.kind not in "iu":
            raise ValueError("source_ids must be a one-dimensional integer array")
        if sink_ids.ndim != 1 or sink_ids.dtype.kind not in "iu":
            raise ValueError("sink_ids must be a one-dimensional integer array")
        if sources.shape[0] != source_ids.size:
            raise ValueError("source mask/ID count mismatch")
        if sinks.shape[0] != sink_ids.size:
            raise ValueError("sink mask/ID count mismatch")
        if np.unique(source_ids).size != source_ids.size or np.unique(sink_ids).size != sink_ids.size:
            raise ValueError("component IDs must be unique within each side")
        source_scores = np.asarray(self.source_scores)
        sink_scores = np.asarray(self.sink_scores)
        if source_scores.shape != (sources.shape[0],):
            raise ValueError("source score count mismatch")
        if sink_scores.shape != (sinks.shape[0],):
            raise ValueError("sink score count mismatch")
        if (
            source_scores.dtype.kind not in "fiu"
            or sink_scores.dtype.kind not in "fiu"
            or not np.isfinite(source_scores).all()
            or not np.isfinite(sink_scores).all()
            or np.any((source_scores < 0.0) | (source_scores > 1.0))
            or np.any((sink_scores < 0.0) | (sink_scores > 1.0))
        ):
            raise ValueError("component scores must be finite values in [0,1]")

        edges = np.asarray(self.relation_edges)
        scores = np.asarray(self.relation_scores)
        costs = np.asarray(self.relation_costs)
        legal = np.asarray(self.relation_legal)
        offsets = np.asarray(self.relation_offsets)
        if (
            edges.ndim != 2
            or edges.shape[1:] != (2,)
            or edges.dtype.kind not in "iu"
            or scores.shape != (edges.shape[0], 3)
            or costs.shape != (edges.shape[0],)
            or legal.shape != (edges.shape[0],)
            or legal.dtype != np.bool_
            or offsets.shape != (edges.shape[0], 2)
        ):
            raise ValueError("relation arrays have inconsistent shapes")
        if edges.size and (
            edges[:, 0].min() < 0
            or edges[:, 0].max() >= sources.shape[0]
            or edges[:, 1].min() < 0
            or edges[:, 1].max() >= sinks.shape[0]
        ):
            raise ValueError("relation edge index is out of bounds")
        if scores.dtype.kind not in "fiu" or costs.dtype.kind not in "fiu" or offsets.dtype.kind not in "fiu":
            raise ValueError("relation scores, costs, and offsets must be numeric")
        if not all(
            np.isfinite(value).all()
            for value in (scores, costs, offsets, np.asarray(self.origin_xy))
        ):
            raise ValueError("compact common record contains non-finite values")
        if edges.shape[0] != len({(int(i), int(j)) for i, j in edges.tolist()}):
            raise ValueError("compact common record contains duplicate relation edges")
        if np.any(costs < 0.0) or np.any(offsets[:, 1] <= 0.0):
            raise ValueError("relation costs must be nonnegative and radial offsets positive")
        if scores.size and (
            np.any(scores[:, 0] < 0.0)
            or np.any((scores[:, 1:] < 0.0) | (scores[:, 1:] > 1.0))
        ):
            raise ValueError("relation scores lie outside their supported ranges")
        if np.asarray(self.origin_xy).shape != (2,):
            raise ValueError("compact origin must be one [x,y] pair")
        if self.state not in {"relation_valid", "valid_empty", "aux_invalid"}:
            raise ValueError("compact common state is invalid")
        if not fan.any():
            raise ValueError("compact common record requires a non-empty public fan")
        if sources.shape[0] and not sources.reshape(sources.shape[0], -1).any(axis=1).all():
            raise ValueError("source_masks contains an empty component")
        if sinks.shape[0] and not sinks.reshape(sinks.shape[0], -1).any(axis=1).all():
            raise ValueError("sink_masks contains an empty component")
        if sources.any() and not np.all(sources <= fan[None]):
            raise ValueError("source masks extend outside fan")
        if sinks.any() and not np.all(sinks <= fan[None]):
            raise ValueError("sink masks extend outside fan")
        if self.state == "relation_valid" and (
            sources.shape[0] == 0
            or sinks.shape[0] == 0
            or edges.shape[0] == 0
            or not legal.any()
        ):
            raise ValueError("relation_valid requires components and at least one legal edge")
        if self.state == "valid_empty" and (
            sources.shape[0] != 0 or sinks.shape[0] != 0 or edges.shape[0] != 0
        ):
            raise ValueError("valid_empty must not contain relation components")


@dataclass(frozen=True, slots=True)
class CompactUOTRecord:
    marginal: str
    plan: np.ndarray
    source_mass: np.ndarray
    sink_mass: np.ndarray

    def validate(self, common: CompactCommonRecord) -> None:
        common.validate()
        if self.marginal not in {"symmetric", "asymmetric"}:
            raise ValueError("compact UOT marginal must be symmetric or asymmetric")
        plan = np.asarray(self.plan, dtype=np.float64)
        expected = (common.source_masks.shape[0], common.sink_masks.shape[0])
        if plan.shape != expected:
            raise ValueError(f"compact UOT plan shape {plan.shape} differs from {expected}")
        source_mass = np.asarray(self.source_mass)
        sink_mass = np.asarray(self.sink_mass)
        if source_mass.shape != (expected[0],):
            raise ValueError("compact UOT source mass shape mismatch")
        if sink_mass.shape != (expected[1],):
            raise ValueError("compact UOT sink mass shape mismatch")
        for name, value in (
            ("plan", plan),
            ("source_mass", source_mass),
            ("sink_mass", sink_mass),
        ):
            if not np.isfinite(value).all() or np.any(value < 0.0):
                raise ValueError(f"compact UOT {name} must be finite and nonnegative")
        legal = np.zeros(expected, dtype=bool)
        if common.relation_edges.size:
            active = common.relation_edges[
                np.asarray(common.relation_legal, dtype=bool)
            ]
            legal[active[:, 0].astype(np.int64), active[:, 1].astype(np.int64)] = True
        if plan.size and np.any(plan[~legal] != 0.0):
            raise ValueError("compact UOT plan transports mass outside legal relations")
        if common.state == "relation_valid" and (
            not np.any(source_mass > 0.0)
            or not np.any(sink_mass > 0.0)
            or not np.any(plan > 0.0)
        ):
            raise ValueError("relation_valid requires positive UOT marginals and transport")


def save_common_record(path: str | Path, record: CompactCommonRecord) -> Path:
    record.validate()
    target = Path(path)
    if target.suffix.lower() != ".npz":
        raise ValueError("compact common record path must end in .npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        schema_version=np.asarray(f"{COMPACT_CACHE_SCHEMA}-common"),
        image_id=np.asarray(record.image_id),
        source_hw=np.asarray(record.source_hw, dtype=np.int32),
        fan_mask_packed=_pack_masks(record.fan_mask),
        source_masks_packed=_pack_masks(record.source_masks),
        source_masks_shape=np.asarray(record.source_masks.shape, dtype=np.int32),
        sink_masks_packed=_pack_masks(record.sink_masks),
        sink_masks_shape=np.asarray(record.sink_masks.shape, dtype=np.int32),
        source_ids=np.asarray(record.source_ids, dtype=np.int32),
        sink_ids=np.asarray(record.sink_ids, dtype=np.int32),
        source_scores=np.asarray(record.source_scores, dtype=np.float32),
        sink_scores=np.asarray(record.sink_scores, dtype=np.float32),
        relation_edges=np.asarray(record.relation_edges, dtype=np.int32),
        relation_scores=np.asarray(record.relation_scores, dtype=np.float32),
        relation_costs=np.asarray(record.relation_costs, dtype=np.float32),
        relation_legal=np.asarray(record.relation_legal, dtype=np.uint8),
        relation_offsets=np.asarray(record.relation_offsets, dtype=np.float32),
        origin_xy=np.asarray(record.origin_xy, dtype=np.float32),
        state=np.asarray(record.state),
    )
    return target


def save_uot_record(
    path: str | Path, record: CompactUOTRecord, *, common: CompactCommonRecord
) -> Path:
    record.validate(common)
    target = Path(path)
    if target.suffix.lower() != ".npz":
        raise ValueError("compact UOT record path must end in .npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        schema_version=np.asarray(f"{COMPACT_CACHE_SCHEMA}-uot"),
        marginal=np.asarray(record.marginal),
        plan=np.asarray(record.plan, dtype=np.float32),
        source_mass=np.asarray(record.source_mass, dtype=np.float32),
        sink_mass=np.asarray(record.sink_mass, dtype=np.float32),
    )
    return target


def load_common_record(path: str | Path) -> CompactCommonRecord:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as payload:
        required = {
            "schema_version",
            "image_id",
            "source_hw",
            "fan_mask_packed",
            "source_masks_packed",
            "source_masks_shape",
            "sink_masks_packed",
            "sink_masks_shape",
            "source_ids",
            "sink_ids",
            "source_scores",
            "sink_scores",
            "relation_edges",
            "relation_scores",
            "relation_costs",
            "relation_legal",
            "relation_offsets",
            "origin_xy",
            "state",
        }
        missing = sorted(required.difference(payload.files))
        if missing:
            raise ValueError(f"compact common file lacks fields: {missing}")
        if str(payload["schema_version"].item()) != f"{COMPACT_CACHE_SCHEMA}-common":
            raise ValueError("compact common schema mismatch")
        source_hw = tuple(int(v) for v in payload["source_hw"].tolist())
        source_shape = tuple(int(v) for v in payload["source_masks_shape"].tolist())
        sink_shape = tuple(int(v) for v in payload["sink_masks_shape"].tolist())
        record = CompactCommonRecord(
            image_id=str(payload["image_id"].item()),
            source_hw=source_hw,
            fan_mask=_unpack_masks(payload["fan_mask_packed"], source_hw),
            source_masks=_unpack_masks(payload["source_masks_packed"], source_shape),
            sink_masks=_unpack_masks(payload["sink_masks_packed"], sink_shape),
            source_ids=payload["source_ids"].astype(np.int32),
            sink_ids=payload["sink_ids"].astype(np.int32),
            source_scores=payload["source_scores"].astype(np.float32),
            sink_scores=payload["sink_scores"].astype(np.float32),
            relation_edges=payload["relation_edges"].astype(np.int32),
            relation_scores=payload["relation_scores"].astype(np.float32),
            relation_costs=payload["relation_costs"].astype(np.float32),
            relation_legal=payload["relation_legal"].astype(bool),
            relation_offsets=payload["relation_offsets"].astype(np.float32),
            origin_xy=payload["origin_xy"].astype(np.float32),
            state=str(payload["state"].item()),
        )
    record.validate()
    return record


def load_uot_record(path: str | Path, common: CompactCommonRecord) -> CompactUOTRecord:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as payload:
        required = {"schema_version", "marginal", "plan", "source_mass", "sink_mass"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise ValueError(f"compact UOT file lacks fields: {missing}")
        if str(payload["schema_version"].item()) != f"{COMPACT_CACHE_SCHEMA}-uot":
            raise ValueError("compact UOT schema mismatch")
        record = CompactUOTRecord(
            marginal=str(payload["marginal"].item()),
            plan=payload["plan"].astype(np.float32),
            source_mass=payload["source_mass"].astype(np.float32),
            sink_mass=payload["sink_mass"].astype(np.float32),
        )
    record.validate(common)
    return record


def direct_source_sink_view(common: CompactCommonRecord) -> Mapping[str, Any]:
    common.validate()
    source_target = np.zeros(common.source_hw, dtype=np.float32)
    for mask, score in zip(common.source_masks, common.source_scores, strict=True):
        source_target[mask] = np.maximum(source_target[mask], np.float32(score))
    sink_target = np.zeros(common.source_hw, dtype=np.float32)
    for mask, score in zip(common.sink_masks, common.sink_scores, strict=True):
        sink_target[mask] = np.maximum(sink_target[mask], np.float32(score))
    return {
        "image_id": common.image_id,
        "source_hw": common.source_hw,
        "fan_mask": common.fan_mask.copy(),
        "source_support_target": source_target,
        "sink_support_target": sink_target,
        "valid": common.state == "relation_valid",
    }


__all__ = [
    "COMPACT_CACHE_SCHEMA",
    "CompactCommonRecord",
    "CompactUOTRecord",
    "direct_source_sink_view",
    "load_common_record",
    "load_uot_record",
    "save_common_record",
    "save_uot_record",
]
