from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from projects.cap_fls.caster import generate_intermediates, load_parameters
from projects.cap_fls.config import load_config, resolve_path
from projects.cap_fls.data.canonical import CanonicalGeometry
from projects.cap_fls.priors.caster_adapter import pair_prior_from_intermediates
from projects.cap_fls.priors.causal_uot import CausalUOTConfig, CUPTResult, solve_causal_uot
from projects.cap_fls.priors.compact_cache_v3 import (
    CompactCommonRecord,
    CompactUOTRecord,
    save_common_record,
    save_uot_record,
)


def _read_ids(root: Path, split: str) -> list[str]:
    path = root / "ImageSets" / "Segmentation" / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"split {split!r} must contain unique sample IDs")
    return ids


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return np.asarray(opened.convert("L"), dtype=np.uint8)


def _canonical_caster_input(root: Path, image_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    geometry_path = root / "geometry" / f"{image_id}.json"
    if not geometry_path.is_file():
        raise FileNotFoundError(geometry_path)
    geometry = CanonicalGeometry.from_dict(json.loads(geometry_path.read_text(encoding="utf-8")))
    fan = _read_gray(root / "acoustic_fan" / f"{image_id}.png") > 0
    content = _read_gray(root / "caster_gray_content" / f"{image_id}.png")
    if fan.shape != geometry.target_hw or content.shape != geometry.content_hw:
        raise ValueError(f"canonical CASTER input shape mismatch for {image_id}")
    x0, y0, x1, y1 = geometry.content_box_xyxy
    gray = np.zeros(geometry.target_hw, dtype=np.uint8)
    gray[y0:y1, x0:x1] = content
    if not fan.any() or np.any(fan & ~np.pad(
        np.ones(geometry.content_hw, dtype=bool),
        ((y0, geometry.target_hw[0] - y1), (x0, geometry.target_hw[1] - x1)),
    )):
        raise ValueError(f"public fan is invalid for {image_id}")
    origin = np.asarray([x0 + 0.5 * (x1 - x0), float(y1 - 1)], dtype=np.float32)
    return gray, fan, origin


def _solver_config(settings: Mapping[str, Any], marginal: str) -> CausalUOTConfig:
    if settings.get("implementation") not in {None, "POT"}:
        raise ValueError("uot.implementation must be 'POT'")
    if settings.get("dtype") not in {None, "float64"}:
        raise ValueError("uot.dtype must be 'float64'")
    branch = dict(settings["branches"][marginal])
    names = {item.name for item in fields(CausalUOTConfig)}
    values = {name: settings[name] for name in names if name in settings}
    values.update(branch)
    return CausalUOTConfig(**values)


def _validate_result_for_prior(prior: Any, result: CUPTResult) -> None:
    result.validate()
    expected = (int(prior.num_sources), int(prior.num_sinks))
    if (
        np.asarray(result.transport_plan).shape != expected
        or np.asarray(result.cost_matrix).shape != expected
        or np.asarray(result.legal_mask).shape != expected
        or np.asarray(result.source_mass).shape != (expected[0],)
        or np.asarray(result.sink_mass).shape != (expected[1],)
    ):
        raise ValueError("causal UOT result shape differs from its PairPrior")
    if bool(result.valid) != bool(prior.valid):
        raise ValueError("causal UOT validity differs from its PairPrior")
    expected_status = "ok" if prior.valid else "invalid_prior"
    if result.status != expected_status:
        raise ValueError(
            f"PairPrior state requires UOT status {expected_status!r}, got {result.status!r}"
        )


def common_from_prior(image_id: str, prior: Any, result: CUPTResult) -> CompactCommonRecord:
    _validate_result_for_prior(prior, result)
    edge_count = int(prior.num_edges)
    relation_scores = (
        np.column_stack(
            (
                prior.pair_score,
                prior.confidence,
                np.ones(edge_count, dtype=np.float32),
            )
        ).astype(np.float32)
        if edge_count
        else np.zeros((0, 3), dtype=np.float32)
    )
    if edge_count:
        source_index = prior.candidate_edges[:, 0]
        sink_index = prior.candidate_edges[:, 1]
        relation_costs = np.asarray(result.cost_matrix, dtype=np.float32)[source_index, sink_index]
        relation_legal = np.asarray(result.legal_mask, dtype=bool)[source_index, sink_index]
    else:
        relation_costs = np.zeros(0, dtype=np.float32)
        relation_legal = np.zeros(0, dtype=bool)
    state = "relation_valid" if prior.valid else str(prior.metadata.get("state", "aux_invalid"))
    if state not in {"relation_valid", "valid_empty", "aux_invalid"}:
        raise ValueError(f"unsupported PairPrior state: {state!r}")
    record = CompactCommonRecord(
        image_id=str(image_id),
        source_hw=prior.image_shape,
        fan_mask=np.asarray(prior.fan_mask, dtype=bool),
        source_masks=np.asarray(prior.source_masks, dtype=bool),
        sink_masks=np.asarray(prior.sink_masks, dtype=bool),
        source_ids=np.asarray(
            prior.metadata.get("source_ids", np.arange(prior.num_sources)), dtype=np.int32
        ),
        sink_ids=np.asarray(
            prior.metadata.get("sink_ids", np.arange(prior.num_sinks)), dtype=np.int32
        ),
        source_scores=np.asarray(prior.source_score, dtype=np.float32),
        sink_scores=np.asarray(prior.sink_score, dtype=np.float32),
        relation_edges=np.asarray(prior.candidate_edges, dtype=np.int32),
        relation_scores=relation_scores,
        relation_costs=relation_costs,
        relation_legal=relation_legal,
        relation_offsets=np.column_stack((prior.offset_theta, prior.offset_r)).astype(np.float32)
        if edge_count
        else np.zeros((0, 2), dtype=np.float32),
        origin_xy=np.asarray(prior.sonar_origin_xy, dtype=np.float32),
        state=state,
    )
    record.validate()
    return record


def uot_from_result(result: CUPTResult, marginal: str) -> CompactUOTRecord:
    return CompactUOTRecord(
        marginal=marginal,
        plan=np.asarray(result.transport_plan, dtype=np.float32),
        source_mass=np.asarray(result.source_mass, dtype=np.float32),
        sink_mass=np.asarray(result.sink_mass, dtype=np.float32),
    )


def prepare_split(
    canonical_root: Path,
    output_root: Path,
    image_ids: Sequence[str],
    config: Mapping[str, Any],
    params: Mapping[str, Any],
    v10_bundle: Mapping[str, Any],
) -> dict[str, int]:
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    caster_config = config["caster"]
    symmetric_config = _solver_config(config["uot"], "symmetric")
    asymmetric_config = _solver_config(config["uot"], "asymmetric")
    counts = {"relation_valid": 0, "valid_empty": 0}
    expected_hw = tuple(int(value) for value in config["data"]["input_size"])
    for position, image_id in enumerate(image_ids, start=1):
        gray, fan, origin = _canonical_caster_input(canonical_root, image_id)
        if gray.shape != expected_hw:
            raise ValueError(f"canonical shape differs from configured input_size for {image_id}")
        _enhanced, values = generate_intermediates(
            gray,
            fan,
            image_id,
            dict(params),
            dict(v10_bundle),
            profile=str(caster_config["profile"]),
        )
        values = dict(values)
        generated_fan = np.asarray(values.get("fan_mask"), dtype=bool)
        if generated_fan.shape != fan.shape or not np.array_equal(generated_fan, fan):
            raise ValueError(f"CASTER intermediates changed the public fan for {image_id}")
        values["sonar_origin_xy"] = origin
        prior = pair_prior_from_intermediates(
            values, sink_iou_threshold=float(caster_config["relation"]["sink_dedup_iou"])
        )
        symmetric = solve_causal_uot(prior, symmetric_config)
        asymmetric = solve_causal_uot(prior, asymmetric_config)
        _validate_result_for_prior(prior, symmetric)
        _validate_result_for_prior(prior, asymmetric)
        if not np.array_equal(symmetric.legal_mask, asymmetric.legal_mask) or not np.allclose(
            symmetric.cost_matrix, asymmetric.cost_matrix, rtol=0.0, atol=1e-12
        ):
            raise ValueError("UOT branches must share one cost matrix and legal support")
        common = common_from_prior(image_id, prior, symmetric)
        symmetric_record = uot_from_result(symmetric, "symmetric")
        asymmetric_record = uot_from_result(asymmetric, "asymmetric")
        symmetric_record.validate(common)
        asymmetric_record.validate(common)
        save_common_record(output_root / "common" / f"{image_id}.npz", common)
        save_uot_record(
            output_root / "uot_symmetric" / f"{image_id}.npz",
            symmetric_record,
            common=common,
        )
        save_uot_record(
            output_root / "uot_asymmetric" / f"{image_id}.npz",
            asymmetric_record,
            common=common,
        )
        counts[common.state] = counts.get(common.state, 0) + 1
        if position == 1 or position % 50 == 0 or position == len(image_ids):
            print(f"[{position}/{len(image_ids)}] {image_id}: {common.state}", flush=True)
    return counts


def prepare_supervision(
    config: Mapping[str, Any],
    *,
    canonical_root: Path,
    split_outputs: Mapping[str, Path],
    limit: int | None = None,
) -> dict[str, dict[str, int]]:
    params, v10_bundle = load_parameters(
        resolve_path(config["caster"]["v12_parameters"]),
        resolve_path(config["caster"]["v10_parameters"]),
    )
    pending: dict[str, tuple[Path, list[str]]] = {}
    for split, output in split_outputs.items():
        ids = _read_ids(canonical_root, split)
        if limit is not None:
            if int(limit) <= 0:
                raise ValueError("limit must be positive")
            ids = ids[: int(limit)]
        target = Path(output)
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty output: {target}")
        pending[split] = (target, ids)
    return {
        split: prepare_split(canonical_root, target, ids, config, params, v10_bundle)
        for split, (target, ids) in pending.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hyperparameters.json")
    parser.add_argument("--canonical-root", default="")
    parser.add_argument("--train-output", default="")
    parser.add_argument("--val-output", default="")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    canonical_root = resolve_path(args.canonical_root or config["paths"]["canonical_root"])
    split_outputs = {
        "train": resolve_path(args.train_output or config["paths"]["train_cache_root"]),
        "val": resolve_path(args.val_output or config["paths"]["val_cache_root"]),
    }
    result = prepare_supervision(
        config, canonical_root=canonical_root, split_outputs=split_outputs, limit=args.limit
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


__all__ = [
    "common_from_prior",
    "prepare_split",
    "prepare_supervision",
    "uot_from_result",
]
