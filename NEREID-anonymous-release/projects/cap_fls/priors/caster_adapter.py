from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import causal_edge_offsets, summarize_polar_masks
from .schemas import PairPrior


class PriorAdapterError(ValueError):
    pass


def invalid_pair_prior(
    reason: str,
    image_shape: Sequence[int],
    *,
    sonar_origin_xy: Sequence[float],
    fan_mask: np.ndarray,
) -> PairPrior:
    height, width = (int(value) for value in image_shape)
    origin = np.asarray(sonar_origin_xy, dtype=np.float32)
    fan = np.asarray(fan_mask, dtype=bool)
    if origin.shape != (2,) or fan.shape != (height, width):
        raise PriorAdapterError("invalid empty-prior geometry")
    return PairPrior(
        source_evidence=np.zeros((height, width), dtype=np.float32),
        shadow_evidence=np.zeros((height, width), dtype=np.float32),
        source_masks=np.zeros((0, height, width), dtype=bool),
        sink_masks=np.zeros((0, height, width), dtype=bool),
        source_score=np.zeros(0, dtype=np.float32),
        sink_score=np.zeros(0, dtype=np.float32),
        candidate_edges=np.zeros((0, 2), dtype=np.int64),
        pair_score=np.zeros(0, dtype=np.float32),
        offset_theta=np.zeros(0, dtype=np.float32),
        offset_r=np.zeros(0, dtype=np.float32),
        confidence=np.zeros(0, dtype=np.float32),
        fan_mask=fan,
        sonar_origin_xy=origin,
        valid=False,
        invalid_reason=str(reason),
        metadata={"state": "valid_empty"},
    )


def _array(value: Any, dtype: Any, ndim: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=dtype)
    if result.ndim != ndim:
        raise PriorAdapterError(f"{name} must have rank {ndim}")
    if result.dtype.kind == "f" and not np.isfinite(result).all():
        raise PriorAdapterError(f"{name} contains a non-finite value")
    return result


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    union = int(np.logical_or(left, right).sum())
    return float(np.logical_and(left, right).sum() / union) if union else 0.0


def _deduplicate_sinks(
    masks: np.ndarray,
    *,
    iou_threshold: float,
    origin: np.ndarray,
    required_source_rmax: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    representatives: list[np.ndarray] = []
    required: list[float] = []
    radial_min: list[float] = []
    mapping = np.empty(masks.shape[0], dtype=np.int64)
    for old_index, mask in enumerate(masks):
        matched = None
        for index, representative in enumerate(representatives):
            if np.array_equal(mask, representative):
                matched = index
                required[index] = max(required[index], float(required_source_rmax[old_index]))
                break
        if matched is None:
            matched = len(representatives)
            representatives.append(mask.copy())
            required.append(float(required_source_rmax[old_index]))
            radial_min.append(
                float(summarize_polar_masks(mask[None], origin).r_minmax[0, 0])
            )
        mapping[old_index] = matched

    merged: list[np.ndarray] = []
    merged_required: list[float] = []
    merged_rmin: list[float] = []
    exact_to_merged = np.empty(len(representatives), dtype=np.int64)
    for index, mask in enumerate(representatives):
        matched = None
        for target, representative in enumerate(merged):
            if _iou(mask, representative) <= float(iou_threshold):
                continue
            union = np.logical_or(mask, representative)
            union_rmin = float(summarize_polar_masks(union[None], origin).r_minmax[0, 0])
            union_required = max(merged_required[target], required[index])
            if union_rmin <= union_required:
                continue
            matched = target
            merged[target] = union
            merged_rmin[target] = union_rmin
            merged_required[target] = union_required
            break
        if matched is None:
            matched = len(merged)
            merged.append(mask.copy())
            merged_required.append(required[index])
            merged_rmin.append(radial_min[index])
        exact_to_merged[index] = matched
    output = (
        np.stack(merged).astype(bool)
        if merged
        else np.zeros((0,) + masks.shape[1:], dtype=bool)
    )
    return output, exact_to_merged[mapping]


def pair_prior_from_intermediates(
    values: Mapping[str, Any], *, sink_iou_threshold: float = 0.8
) -> PairPrior:
    source_evidence = _array(values["D_o_1"], np.float32, 2, "D_o_1")
    shadow_evidence = _array(values["D_s_1"], np.float32, 2, "D_s_1")
    fan = _array(values["fan_mask"], bool, 2, "fan_mask")
    source_masks = _array(values["C_masks"], bool, 3, "C_masks")
    raw_sink_masks = _array(values["S_masks"], bool, 3, "S_masks")
    candidate_ids = _array(values["candidate_ids"], np.int64, 1, "candidate_ids")
    pair_k = _array(values["pair_k_ids"], np.int64, 1, "pair_k_ids")
    pair_l = _array(values["pair_l_ids"], np.int64, 1, "pair_l_ids")
    source_score = _array(values["pi_k"], np.float32, 1, "pi_k")
    rho = _array(values["rho_kl"], np.float32, 1, "rho_kl")
    gamma = _array(values["gamma_kl"], np.float32, 1, "gamma_kl")
    origin = _array(values["sonar_origin_xy"], np.float32, 1, "sonar_origin_xy")
    height, width = source_evidence.shape
    if (
        shadow_evidence.shape != (height, width)
        or fan.shape != (height, width)
        or source_masks.shape[1:] != (height, width)
        or raw_sink_masks.shape[1:] != (height, width)
        or origin.shape != (2,)
    ):
        raise PriorAdapterError("CASTER intermediate raster shapes disagree")
    if source_masks.shape[0] != candidate_ids.size or source_score.shape != candidate_ids.shape:
        raise PriorAdapterError("source arrays do not align")
    edge_count = pair_k.size
    if not (
        pair_l.shape == rho.shape == gamma.shape == (edge_count,)
        and raw_sink_masks.shape[0] == edge_count
    ):
        raise PriorAdapterError("relation arrays and sink masks do not align")
    if not fan.any() or np.any(source_masks & ~fan[None]) or np.any(raw_sink_masks & ~fan[None]):
        raise PriorAdapterError("component support lies outside the public fan")
    for name, array in (
        ("source evidence", source_evidence),
        ("shadow evidence", shadow_evidence),
        ("source score", source_score),
        ("sink score", rho),
    ):
        if array.size and (float(array.min()) < 0.0 or float(array.max()) > 1.0):
            raise PriorAdapterError(f"{name} lies outside [0,1]")
    if gamma.size and float(gamma.min()) < 0.0:
        raise PriorAdapterError("gamma_kl must be nonnegative")
    if edge_count == 0 or not bool(values.get("relation_valid", edge_count > 0)):
        return invalid_pair_prior(
            "no_available_component_pairs",
            (height, width),
            sonar_origin_xy=origin,
            fan_mask=fan,
        )

    id_to_source = {int(value): index for index, value in enumerate(candidate_ids)}
    if len(id_to_source) != candidate_ids.size or any(int(value) not in id_to_source for value in pair_k):
        raise PriorAdapterError("pair_k_ids contains an unknown or duplicate source ID")
    raw_source_index = np.asarray([id_to_source[int(value)] for value in pair_k], dtype=np.int64)
    raw_sink_index = np.arange(edge_count, dtype=np.int64)
    source_summary = summarize_polar_masks(source_masks, origin)
    raw_sink_summary = summarize_polar_masks(raw_sink_masks, origin)
    raw_edges = np.column_stack((raw_source_index, raw_sink_index))
    _, raw_delta_r = causal_edge_offsets(source_summary, raw_sink_summary, raw_edges)
    keep = np.flatnonzero(np.isfinite(raw_delta_r) & (raw_delta_r > 0.0))
    if keep.size == 0:
        return invalid_pair_prior(
            "no_causal_component_pairs",
            (height, width),
            sonar_origin_xy=origin,
            fan_mask=fan,
        )
    raw_source_index = raw_source_index[keep]
    raw_sink_index = raw_sink_index[keep]
    rho = rho[keep]
    gamma = gamma[keep]

    retained_source = np.asarray(sorted(set(raw_source_index.tolist())), dtype=np.int64)
    source_map = np.full(source_masks.shape[0], -1, dtype=np.int64)
    source_map[retained_source] = np.arange(retained_source.size)
    compact_source_masks = source_masks[retained_source]
    compact_source_score = source_score[retained_source]
    mapped_source = source_map[raw_source_index]

    retained_sink = np.asarray(sorted(set(raw_sink_index.tolist())), dtype=np.int64)
    sink_map = np.full(raw_sink_masks.shape[0], -1, dtype=np.int64)
    sink_map[retained_sink] = np.arange(retained_sink.size)
    retained_masks = raw_sink_masks[retained_sink]
    required_rmax = np.full(retained_sink.size, -np.inf, dtype=np.float64)
    for source_index, sink_index in zip(raw_source_index, raw_sink_index, strict=True):
        local_sink = int(sink_map[int(sink_index)])
        required_rmax[local_sink] = max(
            required_rmax[local_sink], float(source_summary.r_minmax[int(source_index), 1])
        )
    sink_masks, retained_to_compact = _deduplicate_sinks(
        retained_masks,
        iou_threshold=float(sink_iou_threshold),
        origin=origin,
        required_source_rmax=required_rmax,
    )
    raw_to_compact_sink = np.full(raw_sink_masks.shape[0], -1, dtype=np.int64)
    raw_to_compact_sink[retained_sink] = retained_to_compact
    mapped_sink = raw_to_compact_sink[raw_sink_index]

    confidence_raw = np.clip(
        source_score[raw_source_index].astype(np.float64)
        * rho.astype(np.float64)
        * gamma.astype(np.float64),
        0.0,
        1.0,
    )
    edge_values: dict[tuple[int, int], tuple[float, float]] = {}
    sink_score = np.zeros(sink_masks.shape[0], dtype=np.float32)
    for index, edge in enumerate(zip(mapped_source, mapped_sink, strict=True)):
        key = (int(edge[0]), int(edge[1]))
        previous = edge_values.get(key, (0.0, 0.0))
        edge_values[key] = (
            max(previous[0], float(gamma[index])),
            max(previous[1], float(confidence_raw[index])),
        )
        sink_score[key[1]] = max(float(sink_score[key[1]]), float(rho[index]))
    ordered_edges = sorted(edge_values)
    candidate_edges = np.asarray(ordered_edges, dtype=np.int64).reshape(-1, 2)
    pair_score = np.asarray([edge_values[edge][0] for edge in ordered_edges], dtype=np.float32)
    confidence = np.asarray([edge_values[edge][1] for edge in ordered_edges], dtype=np.float32)
    compact_source_summary = summarize_polar_masks(compact_source_masks, origin)
    compact_sink_summary = summarize_polar_masks(sink_masks, origin)
    offset_theta, offset_r = causal_edge_offsets(
        compact_source_summary, compact_sink_summary, candidate_edges
    )
    if np.any(offset_r <= 0.0) or not np.isfinite(offset_r).all():
        raise PriorAdapterError("sink compaction violated causal radial ordering")
    return PairPrior(
        source_evidence=source_evidence,
        shadow_evidence=shadow_evidence,
        source_masks=compact_source_masks,
        sink_masks=sink_masks,
        source_score=compact_source_score,
        sink_score=sink_score,
        candidate_edges=candidate_edges,
        pair_score=pair_score,
        offset_theta=offset_theta.astype(np.float32),
        offset_r=offset_r.astype(np.float32),
        confidence=confidence,
        fan_mask=fan,
        sonar_origin_xy=origin,
        valid=True,
        invalid_reason=None,
        metadata={
            "state": "relation_valid",
            "source_ids": candidate_ids[retained_source].tolist(),
            "sink_ids": list(range(sink_masks.shape[0])),
        },
    )


__all__ = ["PriorAdapterError", "invalid_pair_prior", "pair_prior_from_intermediates"]
