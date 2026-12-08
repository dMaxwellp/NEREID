from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from projects.cap_fls.config import PROJECT_ROOT, load_config
from projects.cap_fls.data import CanonicalSegmentationDataset, seed_worker
from projects.cap_fls.metrics import SegmentationMetrics
from projects.cap_fls.runtime import autocast_context, build_model, set_seed


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping):
        raise TypeError(f"configuration section {name!r} must be an object")
    return value


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    if isinstance(value, list):
        return [_move(item, device) for item in value]
    return value


class PublicGeometryDataset(Dataset):
    def __init__(
        self,
        canonical_root: Path,
        split: str,
        *,
        input_size: Sequence[int],
        num_classes: int,
        ignore_index: int,
        normalization: Mapping[str, Any],
        seed: int,
    ) -> None:
        self.base = CanonicalSegmentationDataset(
            canonical_root,
            split,
            input_size=input_size,
            num_classes=num_classes,
            ignore_index=ignore_index,
            augmentation_profile="identity",
            normalization=normalization,
            seed=seed,
        )
        self.ids = self.base.ids

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, target, image_id, _spec, valid = self.base.getitem_with_spec(index)
        public = self.base.load_public_geometry(image_id)
        reference_hw = tuple(int(value) for value in public["reference_hw"])
        if reference_hw != self.base.input_size:
            raise ValueError(f"public geometry shape differs for {image_id}")
        fan = np.asarray(public["fan_mask"], dtype=np.bool_)
        valid_array = valid.numpy().astype(bool, copy=False)
        if fan.shape != valid_array.shape or np.any(fan & ~valid_array):
            raise ValueError(f"public geometry fan is invalid for {image_id}")
        geometry = {
            "ctda_public_geometry": {
                "origin_xy": torch.tensor(public["origin_xy"], dtype=torch.float32),
                "reference_hw": torch.tensor(reference_hw, dtype=torch.float32),
                "fan_mask": torch.from_numpy(np.ascontiguousarray(fan)),
                "tangential_handedness": torch.tensor(1.0, dtype=torch.float32),
                "augmentation_derived": torch.tensor(True, dtype=torch.bool),
            }
        }
        return image, target, image_id, geometry


def _checkpoint_state(path: Path) -> Mapping[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must be a mapping")
    state = payload.get("model", payload)
    if not isinstance(state, Mapping) or not state:
        raise TypeError("checkpoint model state must be a non-empty mapping")
    return state


def _load_deployment_state(model: torch.nn.Module, state: Mapping[str, Any]) -> None:
    target = model.state_dict()
    missing = sorted(set(target).difference(state))
    if missing:
        raise ValueError(f"checkpoint lacks deployment keys: {missing[:8]}")
    projected: dict[str, torch.Tensor] = {}
    for name, expected in target.items():
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"checkpoint value {name!r} is not a tensor")
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(
                f"checkpoint tensor {name!r} has shape/dtype "
                f"{tuple(value.shape)}/{value.dtype}, expected "
                f"{tuple(expected.shape)}/{expected.dtype}"
            )
        projected[name] = value
    model.load_state_dict(projected, strict=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    root = PROJECT_ROOT if args.root is None else Path(args.root).resolve()
    config = load_config(_resolve(root, args.config))
    paths = _section(config, "paths")
    data = _section(config, "data")
    experiment = _section(config, "experiment")
    evaluation = _section(config, "evaluation")
    if evaluation.get("metric") != "mean_iou":
        raise ValueError("evaluation.metric must be 'mean_iou'")
    if evaluation.get("metric_space") != "canonical_480x320":
        raise ValueError("evaluation.metric_space must be 'canonical_480x320'")
    if _section(config, "train").get("amp_dtype") != "float16":
        raise ValueError("train.amp_dtype must be 'float16'")
    canonical_root = _resolve(
        root, args.canonical_root or paths["canonical_root"]
    )
    checkpoint_path = _resolve(root, args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    split = str(args.split or evaluation["final_split"])
    if split not in {"test", "val"}:
        raise ValueError("inference split must be test or val")

    seed = int(experiment["seed"])
    set_seed(seed, bool(experiment["deterministic"]))
    requested_device = str(args.device or _section(config, "train")["device"])
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference was requested but CUDA is unavailable")
    device = torch.device(requested_device)
    model = build_model(config, for_training=False)
    _load_deployment_state(model, _checkpoint_state(checkpoint_path))
    model.to(device).eval()

    dataset = PublicGeometryDataset(
        canonical_root,
        split,
        input_size=data["input_size"],
        num_classes=int(data["num_classes"]),
        ignore_index=int(data["ignore_index"]),
        normalization=data["normalization"],
        seed=seed,
    )
    if len(dataset.ids) != len(set(dataset.ids)):
        raise ValueError("canonical split contains duplicate sample IDs")
    workers = int(evaluation["num_workers"] if args.workers is None else args.workers)
    batch_size = int(
        evaluation["batch_size"] if args.batch_size is None else args.batch_size
    )
    if batch_size <= 0 or workers < 0:
        raise ValueError("batch size must be positive and workers non-negative")
    options: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "drop_last": False,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": False,
    }
    if workers:
        options["prefetch_factor"] = 1
    loader = DataLoader(dataset, **options)
    metric = SegmentationMetrics(int(data["num_classes"]), int(data["ignore_index"]))
    amp = bool(evaluation["amp"] if args.amp is None else args.amp)
    amp = amp and device.type == "cuda"
    processed = 0
    expected_hw = tuple(int(value) for value in data["input_size"])
    with torch.inference_mode():
        for images, targets, image_ids, geometry in loader:
            if tuple(images.shape[1:]) != (3, *expected_hw):
                raise ValueError(f"unexpected inference image shape {tuple(images.shape)}")
            images = images.to(device, non_blocking=True)
            geometry = _move(geometry, device)
            with autocast_context(device, amp):
                logits = model(images, geometry=geometry, return_aux=False)
            if not isinstance(logits, torch.Tensor):
                raise TypeError("deployment model did not return a tensor")
            expected_shape = (images.shape[0], int(data["num_classes"]), *expected_hw)
            if tuple(logits.shape) != expected_shape:
                raise ValueError(f"unexpected deployment output shape {tuple(logits.shape)}")
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("deployment output contains a non-finite value")
            metric.update_predictions(logits.argmax(1).cpu(), targets)
            processed += len(image_ids)
    if processed != len(dataset):
        raise RuntimeError("inference did not cover the complete split")
    values = metric.compute()
    if not math.isfinite(float(values["miou"])):
        raise FloatingPointError("canonical mIoU is non-finite")
    result = {
        "split": split,
        "samples": processed,
        "miou": float(values["miou"]),
        "fg_miou": float(values["fg_miou"]),
        "mpa": float(values["mpa"]),
        "pixel_accuracy": float(values["pixel_accuracy"]),
    }
    output = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        output_path = _resolve(root, args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)
    return result


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a NEREID-MD checkpoint.")
    parser.add_argument("--root")
    parser.add_argument("--config", default="configs/hyperparameters.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--canonical-root")
    parser.add_argument("--split")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--output")
    return parser


def main() -> None:
    run(build_argparser().parse_args())


if __name__ == "__main__":
    main()
