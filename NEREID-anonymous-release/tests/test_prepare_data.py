from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from projects.cap_fls.tools.prepare_data import make_splits, prepare_dataset


def _write_public_dataset(root: Path, image_ids: list[str]) -> None:
    image_root = root / "Images"
    mask_root = root / "Masks"
    image_root.mkdir(parents=True)
    mask_root.mkdir(parents=True)
    for index, image_id in enumerate(image_ids):
        image = np.zeros((20, 16, 3), dtype=np.uint8)
        for row in range(3, 19):
            half_width = max(1, (19 - row) // 2 + 2)
            image[row, 8 - half_width : 8 + half_width + 1] = 80 + index * 20
        mask = np.zeros((20, 16), dtype=np.uint8)
        mask[8:14, 6:10] = 1
        Image.fromarray(image, mode="RGB").save(image_root / f"{image_id}.png")
        Image.fromarray(mask, mode="L").save(mask_root / f"{image_id}.png")


def test_split_is_deterministic_disjoint_and_complete() -> None:
    ids = [f"sample-{index}" for index in range(12)]
    first = make_splits(ids[::-1], {"train": 8, "val": 2, "test": 2}, 1)
    second = make_splits(ids, {"train": 8, "val": 2, "test": 2}, 1)
    assert first == second
    assert not (set(first["train"]) & set(first["val"]))
    assert not (set(first["train"]) & set(first["test"]))
    assert not (set(first["val"]) & set(first["test"]))
    assert set(first["train"] + first["val"] + first["test"]) == set(ids)


def test_public_images_masks_to_canonical_smoke(tmp_path: Path) -> None:
    raw = tmp_path / "watertank-segmentation"
    output = tmp_path / "canonical"
    image_ids = ["a", "b", "c"]
    _write_public_dataset(raw, image_ids)
    config = {
        "dataset": {"layout": "ImagesMasks"},
        "split": {
            "method": "sorted_then_python_random_shuffle",
            "counts": {"train": 1, "val": 1, "test": 1},
            "seed": 1,
        },
        "data": {"input_size": [16, 12], "num_classes": 2, "ignore_index": 2},
        "preprocessing": {
            "resize_policy": "exact_resize",
            "image_interpolation": "lanczos",
            "mask_interpolation": "nearest",
            "image_padding": "edge",
            "caster_grayscale": "round_half_up_bt601",
            "acoustic_fan": {
                "rgb_distance_threshold": 6.0,
                "closing_size": 5,
                "largest_component": True,
                "fill_holes": True,
                "sector_hull_from_content_bottom_center": True,
            },
        },
    }
    result = prepare_dataset(raw, output, config, workers=1)
    assert result["split_counts"] == {"train": 1, "val": 1, "test": 1, "trainval": 3}
    assert np.isfinite(result["train_fan_mean"])
    assert result["train_fan_std"] >= 0.0
    for image_id in image_ids:
        for directory in (
            "raw",
            "mask",
            "valid",
            "acoustic_fan",
            "caster_gray_content",
        ):
            assert (output / directory / f"{image_id}.png").is_file()
        geometry = json.loads((output / "geometry" / f"{image_id}.json").read_text())
        assert geometry["target_hw"] == [16, 12]
