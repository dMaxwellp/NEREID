from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from projects.cap_fls.config import load_config, resolve_path
from projects.cap_fls.data.canonical import CanonicalGeometry
from projects.cap_fls.data.public_fan import detect_acoustic_fan


RAW_RESAMPLE = Image.Resampling.LANCZOS
MASK_RESAMPLE = Image.Resampling.NEAREST


def _index_files(directory: Path, suffixes: Sequence[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"missing source directory: {directory}")
    allowed = {suffix.lower() for suffix in suffixes}
    indexed: dict[str, Path] = {}
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        if path.stem in indexed:
            raise ValueError(f"duplicate source ID {path.stem!r} in {directory}")
        indexed[path.stem] = path
    if not indexed:
        raise ValueError(f"no supported source files in {directory}")
    return indexed


def make_splits(ids: Sequence[str], counts: Mapping[str, Any], seed: int) -> dict[str, list[str]]:
    ordered = sorted(str(value) for value in ids)
    random.Random(int(seed)).shuffle(ordered)
    train_count = int(counts["train"])
    val_count = int(counts["val"])
    test_count = int(counts["test"])
    if len(ordered) != train_count + val_count + test_count:
        raise ValueError("configured split counts do not match trainval")
    return {
        "train": ordered[:train_count],
        "val": ordered[train_count : train_count + val_count],
        "test": ordered[train_count + val_count :],
        "trainval": ordered,
    }


def rgb_to_caster_gray(rgb: np.ndarray) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.uint8)
    gray = (
        value[..., 0].astype(np.float64) * 0.299
        + value[..., 1].astype(np.float64) * 0.587
        + value[..., 2].astype(np.float64) * 0.114
    )
    return np.floor(gray + 0.5).clip(0, 255).astype(np.uint8)


def _save_png(path: Path, array: np.ndarray, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode=mode).save(path, format="PNG", optimize=False)


def materialize_sample(
    image_id: str,
    image_path: Path,
    mask_path: Path,
    output_root: Path,
    *,
    target_hw: Sequence[int],
    resize_policy: str,
    ignore_index: int,
    num_classes: int,
    fan_config: Mapping[str, Any],
    collect_statistics: bool,
) -> tuple[int, float, float, np.ndarray]:
    with Image.open(image_path) as opened:
        rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as opened:
        mask = np.asarray(opened, dtype=np.uint8)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if rgb.shape[:2] != mask.shape:
        raise ValueError(f"raw image and mask shapes differ for {image_id}")
    labels = np.unique(mask)
    if labels.size and (int(labels.min()) < 0 or int(labels.max()) >= int(num_classes)):
        raise ValueError(f"mask contains an out-of-range class for {image_id}: {labels.tolist()}")

    geometry = CanonicalGeometry.create(rgb.shape[:2], target_hw, resize_policy)
    content_h, content_w = geometry.content_hw
    resized_rgb = np.asarray(
        Image.fromarray(rgb, mode="RGB").resize((content_w, content_h), RAW_RESAMPLE),
        dtype=np.uint8,
    )
    resized_mask = np.asarray(
        Image.fromarray(mask, mode="L").resize((content_w, content_h), MASK_RESAMPLE),
        dtype=np.uint8,
    )
    left, top, right, bottom = geometry.padding_ltrb
    canonical_rgb = (
        np.pad(resized_rgb, ((top, bottom), (left, right), (0, 0)), mode="edge")
        if any((left, top, right, bottom))
        else resized_rgb.copy()
    )
    canonical_mask = np.full(geometry.target_hw, int(ignore_index), dtype=np.uint8)
    valid = np.zeros(geometry.target_hw, dtype=bool)
    x0, y0, x1, y1 = geometry.content_box_xyxy
    canonical_mask[y0:y1, x0:x1] = resized_mask
    valid[y0:y1, x0:x1] = True
    fan = detect_acoustic_fan(canonical_rgb, valid, fan_config)
    gray_content = rgb_to_caster_gray(resized_rgb)

    _save_png(output_root / "raw" / f"{image_id}.png", canonical_rgb, "RGB")
    _save_png(output_root / "mask" / f"{image_id}.png", canonical_mask, "L")
    _save_png(output_root / "valid" / f"{image_id}.png", valid.astype(np.uint8) * 255, "L")
    _save_png(output_root / "acoustic_fan" / f"{image_id}.png", fan.astype(np.uint8) * 255, "L")
    _save_png(output_root / "caster_gray_content" / f"{image_id}.png", gray_content, "L")
    geometry_path = output_root / "geometry" / f"{image_id}.json"
    geometry_path.parent.mkdir(parents=True, exist_ok=True)
    geometry_path.write_text(json.dumps(geometry.to_dict(), sort_keys=True), encoding="utf-8")

    histogram = np.zeros(int(num_classes), dtype=np.int64)
    if not collect_statistics:
        return 0, 0.0, 0.0, histogram
    valid_labels = canonical_mask[valid]
    histogram += np.bincount(valid_labels, minlength=int(num_classes))[: int(num_classes)]
    gray_canvas = np.zeros(geometry.target_hw, dtype=np.uint8)
    gray_canvas[y0:y1, x0:x1] = gray_content
    values = gray_canvas[fan].astype(np.float64) / 255.0
    return int(values.size), float(values.sum()), float(np.square(values).sum()), histogram


def prepare_dataset(
    raw_root: str | Path,
    output_root: str | Path,
    config: Mapping[str, Any],
    *,
    workers: int = 4,
) -> dict[str, Any]:
    raw = Path(raw_root)
    output = Path(output_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    split_config = config["split"]
    if split_config.get("method") != "sorted_then_python_random_shuffle":
        raise ValueError("unsupported split method")
    dataset = config["dataset"]
    if dataset.get("name") not in {None, "MarineDebris"}:
        raise ValueError("dataset.name must be 'MarineDebris'")
    if dataset.get("layout") != "ImagesMasks":
        raise ValueError("dataset.layout must be 'ImagesMasks'")
    image_files = _index_files(raw / "Images", (".png", ".jpg", ".jpeg"))
    mask_files = _index_files(raw / "Masks", (".png",))
    image_ids = set(image_files)
    mask_ids = set(mask_files)
    if image_ids != mask_ids:
        missing_images = sorted(mask_ids - image_ids)[:5]
        missing_masks = sorted(image_ids - mask_ids)[:5]
        raise ValueError(
            "Images and Masks must contain identical IDs; "
            f"missing images={missing_images}, missing masks={missing_masks}"
        )
    splits = make_splits(image_ids, split_config["counts"], int(split_config["seed"]))
    split_root = output / "ImageSets" / "Segmentation"
    split_root.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (split_root / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    data_config = config["data"]
    preprocessing = config["preprocessing"]
    fixed_preprocessing = {
        "resize_policy": "exact_resize",
        "image_interpolation": "lanczos",
        "mask_interpolation": "nearest",
        "image_padding": "edge",
        "caster_grayscale": "round_half_up_bt601",
    }
    for name, expected in fixed_preprocessing.items():
        if preprocessing.get(name) != expected:
            raise ValueError(f"preprocessing.{name} must be {expected!r}")
    if preprocessing["acoustic_fan"].get("largest_component") is not True:
        raise ValueError("preprocessing.acoustic_fan.largest_component must be true")
    train_ids = set(splits["train"])
    def run_one(image_id: str):
        return materialize_sample(
            image_id,
            image_files[image_id],
            mask_files[image_id],
            output,
            target_hw=data_config["input_size"],
            resize_policy=str(preprocessing["resize_policy"]),
            ignore_index=int(data_config["ignore_index"]),
            num_classes=int(data_config["num_classes"]),
            fan_config=preprocessing["acoustic_fan"],
            collect_statistics=image_id in train_ids,
        )

    worker_count = max(1, int(workers))
    if worker_count == 1:
        rows = [run_one(image_id) for image_id in splits["trainval"]]
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            rows = list(executor.map(run_one, splits["trainval"]))
    count = sum(row[0] for row in rows)
    total = sum(row[1] for row in rows)
    total_square = sum(row[2] for row in rows)
    histogram = np.sum([row[3] for row in rows], axis=0, dtype=np.int64)
    if count <= 0:
        raise ValueError("training fan support is empty")
    mean = total / count
    std = max(total_square / count - mean * mean, 0.0) ** 0.5
    return {
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "train_fan_mean": mean,
        "train_fan_std": std,
        "train_class_histogram": histogram.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hyperparameters.json")
    parser.add_argument("--raw-root", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = load_config(args.config)
    raw_root = resolve_path(args.raw_root or config["paths"]["raw_dataset_root"])
    output_root = resolve_path(args.output or config["paths"]["canonical_root"])
    result = prepare_dataset(raw_root, output_root, config, workers=args.workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


__all__ = ["make_splits", "materialize_sample", "prepare_dataset", "rgb_to_caster_gray"]
