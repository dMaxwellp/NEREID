"""Canonical loaders for compact CUPT/DCH supervision.

The common image/segmentation augmentation is rendered before any auxiliary
record is inspected. An auxiliary component can therefore invalidate only
its own loss mask; it cannot alter the accepted image transform or fallback.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from projects.cap_fls.dch_target import DCH_FLOW_SCALE_QUANTILE
from projects.cap_fls.priors.compact_cache_v3 import (
    COMPACT_CACHE_SCHEMA,
    CompactCommonRecord,
    CompactUOTRecord,
    direct_source_sink_view,
    load_common_record,
    load_uot_record,
)

from .augmentation import (
    AugmentSpec,
    SONAR_GLOBAL_SYNC_PROFILE,
    has_spatial_transform,
    warp_native_array,
)
from .canonical import CanonicalSegmentationDataset
from .shape_contract import c4_hw_for_input, require_c4_alignment
from .target_transform import transform_compact_target


def _linear_quantile_float64(values: np.ndarray, quantile: float) -> float:
    """Return NumPy/R-7 linear quantile without a version-dependent API call."""

    ordered = np.sort(np.asarray(values, dtype=np.float64), kind="mergesort")
    if ordered.ndim != 1 or ordered.size == 0:
        raise ValueError("DCH flow-scale calibration has no positive edge flow")
    position = (ordered.size - 1) * float(quantile)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


def _augmentation_telemetry(
    spec: AugmentSpec,
    valid: torch.Tensor,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    spatial = spec.spatial
    photometric = spec.photometric
    result: dict[str, Any] = {
        "profile_id": str(settings["profile_id"]),
        "algorithm_version": str(settings["algorithm_version"]),
        "fallback_identity": torch.tensor(
            bool(spatial.get("fallback_identity", False)), dtype=torch.bool
        ),
        "horizontal_flip": torch.tensor(bool(spatial.get("horizontal_flip", False))),
        "rotation_enabled": torch.tensor(bool(spatial.get("rotation_enabled", False))),
        "scale_enabled": torch.tensor(bool(spatial.get("scale_enabled", False))),
        "effective_scale": torch.tensor(
            float(spatial.get("effective_scale", 1.0)), dtype=torch.float32
        ),
        "rotation_degrees": torch.tensor(
            float(spatial.get("rotation_degrees", 0.0)), dtype=torch.float32
        ),
        "valid_fraction": valid.to(dtype=torch.float32).mean(),
    }
    defaults = {
        "gain": 1.0,
        "brightness": 0.0,
        "contrast": 1.0,
        "gamma": 1.0,
        "speckle": 0.0,
        "sensor_noise": 0.0,
        "blur": 0.0,
        "sharpen": 0.0,
    }
    value_names = {
        "gain": "gain",
        "brightness": "brightness_delta",
        "contrast": "contrast",
        "gamma": "gamma",
        "speckle": "speckle_std",
        "sensor_noise": "sensor_noise_std",
        "blur": "blur_sigma",
        "sharpen": "sharpen_amount",
    }
    for operation, default in defaults.items():
        result[f"{operation}_enabled"] = torch.tensor(
            bool(photometric.get(f"{operation}_enabled", False)), dtype=torch.bool
        )
        result[f"{operation}_value"] = torch.tensor(
            float(photometric.get(value_names[operation], default)), dtype=torch.float32
        )
    return result


def _mass_map(masks: np.ndarray, masses: np.ndarray) -> np.ndarray:
    shape = tuple(int(v) for v in masks.shape[1:])
    if masks.shape[0] == 0:
        return np.zeros(shape, dtype=np.float32)
    areas = masks.reshape(masks.shape[0], -1).sum(axis=1, dtype=np.float64)
    density = np.divide(
        masses,
        areas,
        out=np.zeros_like(masses, dtype=np.float64),
        where=areas > 0.0,
    )
    return np.tensordot(density, masks.astype(np.float64), axes=(0, 0)).astype(
        np.float32
    )


def _component_value_map(
    masks: np.ndarray, values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    shape = tuple(int(v) for v in masks.shape[1:])
    numerator = np.zeros(shape, dtype=np.float64)
    denominator = np.zeros(shape, dtype=np.float64)
    for mask, value, weight in zip(masks, values, weights):
        if float(weight) <= 0.0 or not np.any(mask):
            continue
        numerator[mask] += float(value) * float(weight)
        denominator[mask] += float(weight)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0.0,
    ).astype(np.float32)


def _component_support_map(masks: np.ndarray, scores: np.ndarray) -> np.ndarray:
    output = np.zeros(tuple(int(v) for v in masks.shape[1:]), dtype=np.float32)
    for mask, score in zip(masks, scores):
        if np.any(mask):
            output[mask] = np.maximum(output[mask], np.float32(np.clip(score, 0, 1)))
    return output


def _active_union(masks: np.ndarray, active: np.ndarray) -> np.ndarray:
    if masks.shape[0] == 0 or not np.any(active):
        return np.zeros(tuple(int(v) for v in masks.shape[1:]), dtype=bool)
    return np.any(masks[np.asarray(active, dtype=bool)], axis=0)


def compact_record_to_payload(
    common: CompactCommonRecord, uot: CompactUOTRecord
) -> dict[str, Any]:
    """Decode compact-v3 into the established learnable-target-v2 contract."""

    common.validate()
    uot.validate(common)
    sources = np.asarray(common.source_masks, dtype=bool)
    sinks = np.asarray(common.sink_masks, dtype=bool)
    fan = np.asarray(common.fan_mask, dtype=bool)
    source_mass = np.asarray(uot.source_mass, dtype=np.float64)
    sink_mass = np.asarray(uot.sink_mass, dtype=np.float64)
    plan = np.asarray(uot.plan, dtype=np.float64)

    legal = np.zeros(plan.shape, dtype=bool)
    dense_theta = np.zeros(plan.shape, dtype=np.float64)
    dense_r = np.zeros(plan.shape, dtype=np.float64)
    seen_edges: set[tuple[int, int]] = set()
    for edge, offset, edge_legal in zip(
        common.relation_edges, common.relation_offsets, common.relation_legal, strict=True
    ):
        source_index, sink_index = (int(edge[0]), int(edge[1]))
        edge_key = (source_index, sink_index)
        if edge_key in seen_edges:
            raise ValueError("compact common contains a duplicate relation edge")
        seen_edges.add(edge_key)
        legal[source_index, sink_index] = bool(edge_legal)
        dense_theta[source_index, sink_index] = float(offset[0])
        dense_r[source_index, sink_index] = float(offset[1])
    illegal_mass = plan[~legal]
    if illegal_mass.size and np.any(illegal_mass != 0.0):
        raise ValueError("compact UOT plan transports mass outside common relation edges")

    matched_source = plan.sum(axis=1)
    matched_sink = plan.sum(axis=0)
    unmatched_source = np.maximum(source_mass - matched_source, 0.0)
    unmatched_sink = np.maximum(sink_mass - matched_sink, 0.0)
    source_offset_r = np.divide(
        np.sum(plan * dense_r, axis=1),
        matched_source,
        out=np.zeros_like(matched_source),
        where=matched_source > 0.0,
    )
    source_offset_theta = np.divide(
        np.sum(plan * dense_theta, axis=1),
        matched_source,
        out=np.zeros_like(matched_source),
        where=matched_source > 0.0,
    )
    entropy = np.zeros_like(matched_source)
    for source_index in range(plan.shape[0]):
        neighbors = int(np.count_nonzero(legal[source_index]))
        total = float(matched_source[source_index])
        if neighbors <= 1 or total <= 0.0:
            continue
        probability = plan[source_index, legal[source_index]] / total
        probability = probability[probability > 0.0]
        if probability.size:
            entropy[source_index] = np.clip(
                -np.sum(probability * np.log(probability + 1e-12))
                / math.log(neighbors),
                0.0,
                1.0,
            )

    matched_fraction = np.divide(
        matched_source,
        source_mass,
        out=np.zeros_like(matched_source),
        where=source_mass > 0.0,
    ).clip(0.0, 1.0)
    unmatched_fraction = np.divide(
        unmatched_source,
        source_mass,
        out=np.zeros_like(unmatched_source),
        where=source_mass > 0.0,
    ).clip(0.0, 1.0)
    diagonal = max(math.hypot(*common.source_hw), 1.0)
    normalized_source_offset = np.clip(source_offset_r / diagonal, 0.0, 1.0)
    source_active = source_mass > 0.0
    matched_active = matched_source > 0.0
    relation_valid = common.state == "relation_valid"
    valid_empty = common.state == "valid_empty"
    aux_invalid = common.state == "aux_invalid"
    support_valid = fan.copy() if relation_valid else np.zeros_like(fan)
    fraction_valid = _active_union(sources, source_active) & relation_valid
    matched_valid = _active_union(sources, matched_active) & relation_valid
    source_union = sources.any(axis=0) if sources.shape[0] else np.zeros_like(fan)
    sink_union = sinks.any(axis=0) if sinks.shape[0] else np.zeros_like(fan)

    matched_source_map = _mass_map(sources, matched_source)
    matched_sink_map = _mass_map(sinks, matched_sink)
    unmatched_source_map = _mass_map(sources, unmatched_source)
    unmatched_sink_map = _mass_map(sinks, unmatched_sink)
    payload: dict[str, Any] = {
        "valid": relation_valid,
        "relation_valid": relation_valid,
        "valid_empty": valid_empty,
        "aux_invalid": aux_invalid,
        "dch_valid": relation_valid or valid_empty,
        "fan_mask": torch.from_numpy(fan.copy()),
        "source_masks": torch.from_numpy(sources.copy()),
        "sink_masks": torch.from_numpy(sinks.copy()),
        "transport_plan": torch.from_numpy(plan.astype(np.float32)),
        "source_mass_map": torch.from_numpy(_mass_map(sources, source_mass)),
        "sink_mass_map": torch.from_numpy(_mass_map(sinks, sink_mass)),
        "matched_mass_map": torch.from_numpy(matched_source_map + matched_sink_map),
        "unmatched_mass_map": torch.from_numpy(
            unmatched_source_map + unmatched_sink_map
        ),
        "offset_r": torch.from_numpy(
            _component_value_map(sources, source_offset_r, matched_source)
        ),
        "offset_theta": torch.from_numpy(
            _component_value_map(sources, source_offset_theta, matched_source)
        ),
        "entropy_map": torch.from_numpy(
            _component_value_map(sources, entropy, matched_source)
        ),
        "valid_prior_mask": torch.from_numpy(
            (fan & (source_union | sink_union) & relation_valid).copy()
        ),
        "source_support_target": torch.from_numpy(
            _component_support_map(sources, np.asarray(common.source_scores))
        ),
        "sink_support_target": torch.from_numpy(
            _component_support_map(sinks, np.asarray(common.sink_scores))
        ),
        "source_matched_fraction_target": torch.from_numpy(
            _component_value_map(
                sources, matched_fraction, source_active.astype(np.float64)
            )
        ),
        "source_unmatched_fraction_target": torch.from_numpy(
            _component_value_map(
                sources, unmatched_fraction, source_active.astype(np.float64)
            )
        ),
        "source_offset_r_target": torch.from_numpy(
            _component_value_map(
                sources, normalized_source_offset, matched_active.astype(np.float64)
            )
        ),
        "source_entropy_target": torch.from_numpy(
            _component_value_map(sources, entropy, matched_active.astype(np.float64))
        ),
        "source_support_target_valid_mask": torch.from_numpy(support_valid.copy()),
        "sink_support_target_valid_mask": torch.from_numpy(support_valid.copy()),
        "source_matched_fraction_target_valid_mask": torch.from_numpy(
            fraction_valid.copy()
        ),
        "source_unmatched_fraction_target_valid_mask": torch.from_numpy(
            fraction_valid.copy()
        ),
        "source_offset_r_target_valid_mask": torch.from_numpy(matched_valid.copy()),
        "source_entropy_target_valid_mask": torch.from_numpy(matched_valid.copy()),
        "origin_xy": torch.from_numpy(np.asarray(common.origin_xy, dtype=np.float32)),
        "metadata": {
            "image_id": common.image_id,
            "origin_xy": np.asarray(common.origin_xy, dtype=np.float32).tolist(),
            "compact_schema_version": COMPACT_CACHE_SCHEMA,
            "marginal": uot.marginal,
        },
    }
    return payload


def _warp_direct_raster(
    value: Any, spec: AugmentSpec, *, is_mask: bool = False
) -> np.ndarray:
    array = np.asarray(value)
    if tuple(array.shape) != spec.source_hw:
        raise ValueError("R1 direct raster differs from the accepted common spec")
    if not has_spatial_transform(spec):
        return array.copy()
    warped = warp_native_array(
        array.astype(np.uint8) if is_mask else array.astype(np.float32),
        spec,
        interpolation=cv2.INTER_NEAREST,
        border_value=0,
    )
    return warped.astype(bool) if is_mask else warped.astype(np.float32)


def compact_direct_target(
    common: CompactCommonRecord, spec: AugmentSpec
) -> dict[str, Any]:
    """Render the allowlisted R1 view under an already accepted common spec."""

    view = direct_source_sink_view(common)
    if tuple(view["source_hw"]) != spec.source_hw or spec.target_hw != spec.source_hw:
        raise ValueError("R1 direct target requires the canonical working coordinate")
    fan = _warp_direct_raster(view["fan_mask"], spec, is_mask=True)
    valid = bool(view["valid"])
    output: dict[str, Any] = {
        "valid": torch.tensor(valid, dtype=torch.bool),
        "fan_mask": torch.from_numpy(np.ascontiguousarray(fan)),
        "transform": {
            "kind": (
                "native_global_sync"
                if spec.profile_id == SONAR_GLOBAL_SYNC_PROFILE
                else "identity"
            ),
            "native_xy_homography": torch.tensor(
                spec.native_xy_homography, dtype=torch.float32
            ).reshape(3, 3),
            "spatial_fallback_identity": torch.tensor(
                bool(spec.spatial.get("fallback_identity", False)), dtype=torch.bool
            ),
        },
    }
    for field in ("source_support_target", "sink_support_target"):
        original = np.asarray(view[field], dtype=np.float32)
        transformed = _warp_direct_raster(original, spec)
        field_valid = fan.copy() if valid else np.zeros_like(fan)
        if np.any(original > 0.0) and not np.any(transformed > 0.0):
            field_valid[:] = False
        output[field] = torch.from_numpy(np.ascontiguousarray(transformed))
        output[f"{field}_valid_mask"] = torch.from_numpy(
            np.ascontiguousarray(field_valid)
        )
    return output


class _CanonicalPriorBase(Dataset):
    def __init__(
        self,
        canonical_root: str | Path,
        cache_root: str | Path,
        split: str,
        *,
        input_size: Sequence[int],
        num_classes: int,
        ignore_index: int,
        augmentation_profile: str | None = None,
        augmentation: Mapping[str, Any] | None = None,
        normalization: Mapping[str, Any] | None = None,
        seed: int = 1,
        ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> None:
        self.split = str(split)
        self.base = CanonicalSegmentationDataset(
            canonical_root,
            split,
            input_size=input_size,
            num_classes=num_classes,
            ignore_index=ignore_index,
            augmentation_profile=augmentation_profile,
            augmentation=augmentation,
            normalization=normalization,
            seed=seed,
            ids=ids,
            limit=limit,
        )
        self.ids = self.base.ids
        self.input_size = self.base.input_size
        self.num_classes = self.base.num_classes
        self.ignore_index = self.base.ignore_index
        self.augmentation_profile = self.base.augmentation_profile
        self.augmentation_settings = self.base.augmentation_settings
        self.cache_root = Path(cache_root)
        self._common_layer = "common"
        common_root = self.cache_root / self._common_layer
        if not common_root.is_dir():
            raise FileNotFoundError(common_root)

    def __len__(self) -> int:
        return len(self.base)

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def _common(self, image_id: str) -> CompactCommonRecord:
        common = load_common_record(
            self.cache_root / self._common_layer / f"{image_id}.npz"
        )
        if common.image_id != image_id:
            raise ValueError("compact common image_id differs from canonical sample")
        if common.source_hw != self.input_size:
            raise ValueError("compact common raster differs from canonical working shape")
        return common


class CanonicalControlDataset(Dataset):
    """R0 wrapper that preserves the same per-sample augmentation telemetry."""

    def __init__(self, canonical_root: str | Path, split: str, **kwargs: Any) -> None:
        self.base = CanonicalSegmentationDataset(canonical_root, split, **kwargs)
        self.ids = self.base.ids
        self.input_size = self.base.input_size
        self.num_classes = self.base.num_classes
        self.ignore_index = self.base.ignore_index
        self.augmentation_profile = self.base.augmentation_profile
        self.augmentation_settings = self.base.augmentation_settings

    def __len__(self) -> int:
        return len(self.base)

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def getitem_with_spec(self, index: int):
        image, target, image_id, spec, valid = self.base.getitem_with_spec(index)
        metadata = {
            "sample_id": image_id,
            "sample_keys": image_id,
            "augmentation_telemetry": _augmentation_telemetry(
                spec, valid, self.augmentation_settings
            ),
        }
        return image, target, image_id, spec, valid, metadata

    def __getitem__(self, index: int):
        image, target, image_id, _spec, _valid, metadata = self.getitem_with_spec(index)
        return image, target, image_id, metadata


class CanonicalDirectPriorDataset(_CanonicalPriorBase):
    """R1 loader exposing only the compact common direct-support view."""

    def getitem_with_spec(self, index: int):
        image, target, image_id, spec, valid = self.base.getitem_with_spec(index)
        prior = compact_direct_target(self._common(image_id), spec)
        prior["sample_id"] = image_id
        prior["sample_keys"] = image_id
        prior["augmentation_telemetry"] = _augmentation_telemetry(
            spec, valid, self.augmentation_settings
        )
        return image, target, image_id, spec, valid, prior

    def __getitem__(self, index: int):
        image, target, image_id, _spec, _valid, prior = self.getitem_with_spec(index)
        return image, target, image_id, prior


class CanonicalCompactPriorDataset(_CanonicalPriorBase):
    """R2/A3 loader joining common supervision with one explicit UOT branch."""

    def __init__(
        self,
        canonical_root: str | Path,
        cache_root: str | Path,
        split: str,
        *,
        marginal: str,
        include_dch_flow: bool = False,
        dch_feature_hw: Sequence[int] | None = None,
        public_ctda_geometry: Mapping[str, Any] | None = None,
        use_canonical_public_geometry: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(canonical_root, cache_root, split, **kwargs)
        if marginal not in {"symmetric", "asymmetric"}:
            raise ValueError("compact loader marginal must be symmetric or asymmetric")
        self.marginal = marginal
        layer_key = f"uot_{marginal}"
        self._uot_layer = layer_key
        uot_root = self.cache_root / self._uot_layer
        if not uot_root.is_dir():
            raise FileNotFoundError(uot_root)
        self.include_dch_flow = bool(include_dch_flow)
        resolved_c4 = c4_hw_for_input(self.input_size)
        if dch_feature_hw is not None:
            require_c4_alignment(dch_feature_hw, resolved_c4, label="loader argument")
        self.dch_feature_hw = resolved_c4
        self.public_ctda_geometry = (
            dict(public_ctda_geometry) if public_ctda_geometry is not None else None
        )
        self.use_canonical_public_geometry = bool(use_canonical_public_geometry)
        if self.public_ctda_geometry is not None and self.use_canonical_public_geometry:
            raise ValueError("choose configured or canonical public CTDA geometry, not both")

    def _public_geometry(self, image_id: str) -> Mapping[str, Any] | None:
        configured = self.public_ctda_geometry
        if self.use_canonical_public_geometry:
            return self.base.load_public_geometry(image_id)
        if configured is None:
            return None
        per_sample = configured.get("per_sample")
        if isinstance(per_sample, Mapping):
            value = per_sample.get(image_id)
            if not isinstance(value, Mapping):
                raise ValueError(f"public CTDA geometry is missing sample {image_id}")
            return value
        return configured

    def _uot(self, image_id: str, common: CompactCommonRecord) -> CompactUOTRecord:
        uot = load_uot_record(
            self.cache_root / self._uot_layer / f"{image_id}.npz", common
        )
        if uot.marginal != self.marginal:
            raise ValueError("compact UOT branch marginal identity mismatch")
        return uot

    def identity_dch_projection(self, index: int) -> dict[str, Any]:
        """Read one DCH target in canonical identity coordinates.

        This path intentionally reads only compact common/UOT records.  It does
        not load an image or segmentation mask, sample augmentation parameters,
        or consult a DataLoader/sampler.
        """

        if not self.include_dch_flow:
            raise ValueError("identity DCH projection requires include_dch_flow=True")
        image_id = self.ids[index]
        common = self._common(image_id)
        payload = compact_record_to_payload(common, self._uot(image_id, common))
        projected = transform_compact_target(
            payload,
            self.input_size,
            include_dch_flow=True,
            dch_feature_hw=self.dch_feature_hw,
            augment_spec=None,
            public_ctda_geometry=None,
        )
        flow = projected.get("radial_edge_flow")
        if not isinstance(flow, torch.Tensor):
            raise ValueError("identity DCH projection lacks radial_edge_flow")
        return {
            "sample_id": image_id,
            "radial_edge_flow": flow,
            "dch_valid": projected["dch_valid"],
            "dch_positive_representable": projected[
                "dch_positive_representable"
            ],
        }

    def getitem_with_spec(self, index: int):
        image, target, image_id, spec, valid = self.base.getitem_with_spec(index)
        common = self._common(image_id)
        payload = compact_record_to_payload(common, self._uot(image_id, common))
        prior = transform_compact_target(
            payload,
            self.input_size,
            include_dch_flow=self.include_dch_flow,
            dch_feature_hw=self.dch_feature_hw,
            augment_spec=spec,
            public_ctda_geometry=self._public_geometry(image_id),
        )
        prior["dch_feature_hw"] = torch.tensor(self.dch_feature_hw, dtype=torch.int64)
        prior["sample_id"] = image_id
        prior["sample_keys"] = image_id
        prior["compact_marginal"] = self.marginal
        prior["augmentation_telemetry"] = _augmentation_telemetry(
            spec, valid, self.augmentation_settings
        )
        return image, target, image_id, spec, valid, prior

    def __getitem__(self, index: int):
        image, target, image_id, _spec, _valid, prior = self.getitem_with_spec(index)
        return image, target, image_id, prior


def _validate_dch_calibration_population(
    dataset: CanonicalCompactPriorDataset,
) -> None:
    if not isinstance(dataset, CanonicalCompactPriorDataset):
        raise TypeError("DCH flow-scale calibration requires CanonicalCompactPriorDataset")
    if dataset.split != "train":
        raise ValueError("DCH flow-scale calibration is restricted to split='train'")
    if not dataset.include_dch_flow:
        raise ValueError("DCH flow-scale calibration requires include_dch_flow=True")
    if dataset.marginal not in {"symmetric", "asymmetric"}:
        raise ValueError("DCH flow-scale calibration has an invalid marginal identity")

    if dataset.ids != dataset.base.split_ids:
        raise ValueError("DCH flow-scale calibration requires the full canonical train split")
    for image_id in dataset.ids:
        for path in (
            dataset.cache_root / dataset._common_layer / f"{image_id}.npz",
            dataset.cache_root / dataset._uot_layer / f"{image_id}.npz",
        ):
            if not path.is_file():
                raise FileNotFoundError(path)


def calibrate_dch_flow_scale(
    dataset: CanonicalCompactPriorDataset,
    *,
    quantile: float = DCH_FLOW_SCALE_QUANTILE,
) -> float:
    """Calibrate one frozen DCH flow scale from the full identity train view."""

    quantile = float(quantile)
    if not math.isfinite(quantile) or quantile != DCH_FLOW_SCALE_QUANTILE:
        raise ValueError(
            "DCH flow-scale quantile must equal the frozen canonical "
            f"quantile {DCH_FLOW_SCALE_QUANTILE}"
        )
    _validate_dch_calibration_population(dataset)

    positive_chunks: list[np.ndarray] = []
    flow_shape: tuple[int, ...] | None = None
    for index, expected_id in enumerate(dataset.ids):
        projected = dataset.identity_dch_projection(index)
        image_id = str(projected.get("sample_id", ""))
        if image_id != expected_id:
            raise ValueError("identity DCH projection changed canonical sample order")
        flow = projected.get("radial_edge_flow")
        if not isinstance(flow, torch.Tensor):
            raise ValueError("identity DCH projection lacks a tensor edge flow")
        if flow.dtype != torch.float32:
            raise ValueError("identity DCH edge flow must use float32 storage")
        raw_array = np.ascontiguousarray(
            flow.detach().cpu().numpy().astype("<f4", copy=False)
        )
        array = raw_array.astype(np.float64)
        if array.ndim != 1 or array.size == 0:
            raise ValueError("identity DCH edge flow must be a non-empty vector")
        if not np.isfinite(array).all():
            raise ValueError("identity DCH edge flow contains a non-finite value")
        if np.any(array < 0.0):
            raise ValueError("identity DCH edge flow contains a negative value")
        if flow_shape is None:
            flow_shape = tuple(int(value) for value in array.shape)
        elif tuple(array.shape) != flow_shape:
            raise ValueError("identity DCH edge-flow shape varies across train samples")

        dch_valid = torch.as_tensor(projected.get("dch_valid"), dtype=torch.bool)
        if dch_valid.numel() != 1:
            raise ValueError("identity DCH projection has a non-scalar dch_valid")
        is_valid = bool(dch_valid.item())
        positive = array[array > 0.0]
        if positive.size and not is_valid:
            raise ValueError("invalid identity DCH sample contains positive edge flow")
        if positive.size:
            positive_chunks.append(positive)

    if not positive_chunks:
        raise ValueError("DCH flow-scale calibration has no positive edge flow")
    positive_values = np.concatenate(positive_chunks).astype(np.float64, copy=False)
    flow_scale = _linear_quantile_float64(positive_values, quantile)
    if not math.isfinite(flow_scale) or flow_scale <= 0.0:
        raise ValueError("DCH flow-scale calibration produced a non-positive scale")
    if flow_shape is None:
        raise ValueError("DCH flow-scale calibration has an empty train population")

    return flow_scale


__all__ = [
    "CanonicalCompactPriorDataset",
    "CanonicalControlDataset",
    "CanonicalDirectPriorDataset",
    "calibrate_dch_flow_scale",
    "compact_direct_target",
    "compact_record_to_payload",
]
