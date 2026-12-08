"""Direct readers for the prebuilt canonical image assets."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augmentation import (
    AugmentSpec,
    IDENTITY_PROFILE,
    SONAR_GLOBAL_SYNC_PROFILE,
    SONAR_PHOTO_PROFILE,
    apply_sonar_photometric,
    augmentation_profile_settings,
    normalize_augmentation_profile,
    replace_spatial_with_identity,
    sample_augment_spec,
    support_survives_spatial_transform,
    warp_native_array,
)


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


@dataclass(frozen=True, slots=True)
class CanonicalGeometry:
    """Pixel-centre mapping recorded for one canonical sample."""

    policy: str
    source_hw: tuple[int, int]
    target_hw: tuple[int, int]
    ideal_scale: float
    content_hw: tuple[int, int]
    scale_xy: tuple[float, float]
    padding_ltrb: tuple[int, int, int, int]
    content_box_xyxy: tuple[int, int, int, int]

    @classmethod
    def create(
        cls, source_hw: Sequence[int], target_hw: Sequence[int], policy: str
    ) -> "CanonicalGeometry":
        source_h, source_w = (int(value) for value in source_hw)
        target_h, target_w = (int(value) for value in target_hw)
        if min(source_h, source_w, target_h, target_w) <= 0:
            raise ValueError("canonical geometry dimensions must be positive")
        normalized = str(policy)
        if normalized == "exact_resize":
            content_h, content_w = target_h, target_w
            ideal_scale = min(target_w / source_w, target_h / source_h)
        elif normalized == "letterbox":
            ideal_scale = min(target_w / source_w, target_h / source_h)
            content_w = max(1, _round_half_up(source_w * ideal_scale))
            content_h = max(1, _round_half_up(source_h * ideal_scale))
        else:
            raise ValueError("canonical resize policy must be exact_resize or letterbox")
        if content_h > target_h or content_w > target_w:
            raise ValueError("rounded canonical content exceeds its target canvas")
        remaining_w = target_w - content_w
        remaining_h = target_h - content_h
        left = remaining_w // 2
        top = remaining_h // 2
        right = remaining_w - left
        bottom = remaining_h - top
        return cls(
            policy=normalized,
            source_hw=(source_h, source_w),
            target_hw=(target_h, target_w),
            ideal_scale=float(ideal_scale),
            content_hw=(content_h, content_w),
            scale_xy=(content_w / source_w, content_h / source_h),
            padding_ltrb=(left, top, right, bottom),
            content_box_xyxy=(left, top, left + content_w, top + content_h),
        )

    def forward_xy(self, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        value = np.asarray(points, dtype=np.float64)
        if value.ndim == 1:
            value = value[None]
        if value.ndim != 2 or value.shape[1] != 2 or not np.isfinite(value).all():
            raise ValueError("points must be finite [N,2] x/y coordinates")
        sx, sy = self.scale_xy
        left, top, _, _ = self.padding_ltrb
        output = value.copy()
        output[:, 0] = (value[:, 0] + 0.5) * sx - 0.5 + left
        output[:, 1] = (value[:, 1] + 0.5) * sy - 0.5 + top
        return output

    def inverse_xy(self, points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        value = np.asarray(points, dtype=np.float64)
        if value.ndim == 1:
            value = value[None]
        if value.ndim != 2 or value.shape[1] != 2 or not np.isfinite(value).all():
            raise ValueError("points must be finite [N,2] x/y coordinates")
        sx, sy = self.scale_xy
        left, top, _, _ = self.padding_ltrb
        output = value.copy()
        output[:, 0] = (value[:, 0] + 0.5 - left) / sx - 0.5
        output[:, 1] = (value[:, 1] + 0.5 - top) / sy - 0.5
        return output

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for key in (
            "source_hw",
            "target_hw",
            "content_hw",
            "scale_xy",
            "padding_ltrb",
            "content_box_xyxy",
        ):
            result[key] = list(result[key])
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CanonicalGeometry":
        return cls(
            policy=str(value["policy"]),
            source_hw=tuple(int(v) for v in value["source_hw"]),
            target_hw=tuple(int(v) for v in value["target_hw"]),
            ideal_scale=float(value["ideal_scale"]),
            content_hw=tuple(int(v) for v in value["content_hw"]),
            scale_xy=tuple(float(v) for v in value["scale_xy"]),
            padding_ltrb=tuple(int(v) for v in value["padding_ltrb"]),
            content_box_xyxy=tuple(int(v) for v in value["content_box_xyxy"]),
        )


class CanonicalSegmentationDataset(Dataset):
    """Load one split from the canonical directory layout."""

    def __init__(
        self,
        canonical_root: str | Path,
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
        self.root = Path(canonical_root)
        self.split = str(split)
        dimensions = tuple(int(value) for value in input_size)
        if len(dimensions) != 2 or min(dimensions) <= 0:
            raise ValueError("canonical input_size must be a positive height/width pair")
        self.input_size = dimensions
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        if self.num_classes <= 0:
            raise ValueError("canonical num_classes must be positive")
        if self.ignore_index < 0:
            raise ValueError("canonical ignore_index must be nonnegative")

        split_path = self.root / "ImageSets" / "Segmentation" / f"{self.split}.txt"
        if not split_path.is_file():
            raise FileNotFoundError(split_path)
        split_ids = [
            line.strip()
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not split_ids:
            raise ValueError(f"canonical split file is empty: {split_path}")
        if len(split_ids) != len(set(split_ids)):
            raise ValueError(f"canonical split contains duplicate sample IDs: {split_path}")
        unsafe = [
            image_id
            for image_id in split_ids
            if image_id in {".", ".."}
            or Path(image_id).name != image_id
            or "/" in image_id
            or "\\" in image_id
        ]
        if unsafe:
            raise ValueError(f"canonical split contains unsafe sample IDs: {unsafe[:10]}")
        self.split_ids = split_ids
        if ids is None:
            self.ids = list(split_ids)
        else:
            self.ids = [str(value) for value in ids]
            if not self.ids or len(self.ids) != len(set(self.ids)):
                raise ValueError("explicit canonical ids must be non-empty and unique")
            split_set = set(split_ids)
            unknown = [image_id for image_id in self.ids if image_id not in split_set]
            if unknown:
                raise ValueError(
                    f"explicit canonical ids are outside split {self.split!r}: {unknown[:10]}"
                )
        if limit is not None:
            if int(limit) <= 0:
                raise ValueError("limit must be positive")
            self.ids = self.ids[: int(limit)]

        self.augmentation_profile = normalize_augmentation_profile(augmentation_profile)
        self.augmentation = dict(augmentation or {})
        self.augmentation_settings = augmentation_profile_settings(
            self.augmentation_profile, self.augmentation
        )
        normalization_config = dict(normalization or {})
        profile = str(normalization_config.get("profile", "none"))
        if profile == "none":
            self.image_mean = None
            self.image_std = None
        elif profile in {"imagenet1k", "train_acoustic_fan_grayscale"}:
            if profile == "train_acoustic_fan_grayscale":
                if normalization_config.get("channels") != "rgb_repeated_grayscale":
                    raise ValueError(
                        "grayscale normalization channels must be rgb_repeated_grayscale"
                    )
                if normalization_config.get("statistics_split") != "train":
                    raise ValueError("normalization statistics_split must be train")
            mean = tuple(float(value) for value in normalization_config.get("mean", ()))
            std = tuple(float(value) for value in normalization_config.get("std", ()))
            if len(mean) != 3 or len(std) != 3:
                raise ValueError("image normalization requires three RGB mean/std values")
            if not all(math.isfinite(value) for value in (*mean, *std)) or not all(
                value > 0.0 for value in std
            ):
                raise ValueError("image normalization values must be finite with std > 0")
            if profile == "train_acoustic_fan_grayscale" and (
                len(set(mean)) != 1 or len(set(std)) != 1
            ):
                raise ValueError(
                    "grayscale normalization must repeat one mean/std across RGB"
                )
            self.image_mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
            self.image_std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        else:
            raise ValueError(f"unsupported image normalization profile {profile!r}")
        self.normalization_profile = profile
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.ids)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def load_canonical_sample(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        image_id = self.ids[index]
        with Image.open(self.root / "raw" / f"{image_id}.png") as opened:
            image = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        with Image.open(self.root / "mask" / f"{image_id}.png") as opened:
            mask = np.asarray(opened, dtype=np.uint8)
        with Image.open(self.root / "valid" / f"{image_id}.png") as opened:
            valid = np.asarray(opened, dtype=np.uint8) > 0
        if tuple(image.shape[:2]) != self.input_size:
            raise ValueError(
                f"canonical raw shape for {image_id} is {image.shape[:2]}, expected {self.input_size}"
            )
        if mask.shape != self.input_size or valid.shape != self.input_size:
            raise ValueError(f"canonical mask/valid shape mismatch for {image_id}")
        if np.any(mask[~valid] != self.ignore_index):
            raise ValueError(f"canonical padding is not ignore_index for {image_id}")
        return image, mask, valid, image_id

    def load_acoustic_fan(self, image_id: str, valid: np.ndarray) -> np.ndarray:
        with Image.open(self.root / "acoustic_fan" / f"{image_id}.png") as opened:
            fan = np.asarray(opened, dtype=np.uint8) > 0
        if fan.shape != self.input_size or np.any(fan & ~valid):
            raise ValueError(f"public acoustic fan is not contained by content valid: {image_id}")
        return fan

    def load_public_geometry(self, image_id: str) -> dict[str, Any]:
        """Derive the public CTDA origin from per-sample geometry and fan files."""

        path = self.root / "geometry" / f"{image_id}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise ValueError(f"canonical geometry must be a mapping: {image_id}")
        geometry = CanonicalGeometry.from_dict(value)
        if geometry.target_hw != self.input_size:
            raise ValueError(f"canonical geometry target shape differs for {image_id}")
        numeric = np.asarray(
            [geometry.ideal_scale, *geometry.scale_xy, *geometry.content_box_xyxy],
            dtype=np.float64,
        )
        if not np.isfinite(numeric).all() or geometry.ideal_scale <= 0.0:
            raise ValueError(f"canonical geometry contains invalid values: {image_id}")
        x0, y0, x1, y1 = geometry.content_box_xyxy
        height, width = self.input_size
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"canonical geometry content box is out of bounds: {image_id}")
        with Image.open(self.root / "valid" / f"{image_id}.png") as opened:
            valid = np.asarray(opened, dtype=np.uint8) > 0
        fan = self.load_acoustic_fan(image_id, valid)
        origin = np.asarray([x0 + 0.5 * (x1 - x0), float(y1 - 1)], dtype=np.float32)
        return {
            "origin_xy": origin,
            "reference_hw": self.input_size,
            "content_box_xyxy": geometry.content_box_xyxy,
            "fan_mask": fan,
        }

    def sample_spec(self, image_id: str) -> AugmentSpec:
        return sample_augment_spec(
            self.augmentation_profile,
            experiment_seed=self.seed,
            epoch=self.epoch,
            image_id=image_id,
            source_hw=self.input_size,
            target_hw=self.input_size,
            configured=self.augmentation,
        )

    def getitem_with_spec(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, str, AugmentSpec, torch.Tensor]:
        image, mask, valid, image_id = self.load_canonical_sample(index)
        fan = self.load_acoustic_fan(image_id, valid)
        spec = self.sample_spec(image_id)
        if spec.profile_id == SONAR_GLOBAL_SYNC_PROFILE:
            supports = [
                mask == label
                for label in np.unique(mask)
                if 0 < int(label) < self.num_classes
            ]
            supports.extend((valid, fan))
            if not support_survives_spatial_transform(supports, spec):
                spec = replace_spatial_with_identity(spec)
        if spec.profile_id in {SONAR_PHOTO_PROFILE, SONAR_GLOBAL_SYNC_PROFILE}:
            image = apply_sonar_photometric(image, spec)
        if spec.profile_id == SONAR_GLOBAL_SYNC_PROFILE:
            image = warp_native_array(
                image,
                spec,
                interpolation=cv2.INTER_LINEAR,
                border_value=tuple(int(v) for v in np.median(image, axis=(0, 1))),
            )
            mask = warp_native_array(
                mask,
                spec,
                interpolation=cv2.INTER_NEAREST,
                border_value=self.ignore_index,
            )
            valid = warp_native_array(
                valid.astype(np.uint8),
                spec,
                interpolation=cv2.INTER_NEAREST,
                border_value=0,
            ).astype(bool)
            mask[~valid] = self.ignore_index
        elif spec.profile_id not in {IDENTITY_PROFILE, SONAR_PHOTO_PROFILE}:
            raise ValueError(f"unsupported canonical augmentation profile {spec.profile_id}")

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        ).float().div_(255.0)
        if self.image_mean is not None and self.image_std is not None:
            image_tensor.sub_(self.image_mean).div_(self.image_std)
        target = mask.astype(np.int64, copy=True)
        invalid_label = (target < 0) | (
            (target >= self.num_classes) & (target != self.ignore_index)
        )
        target[invalid_label] = self.ignore_index
        return (
            image_tensor,
            torch.from_numpy(target),
            image_id,
            spec,
            torch.from_numpy(np.ascontiguousarray(valid)),
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image, target, image_id, _, _ = self.getitem_with_spec(index)
        return image, target, image_id


__all__ = ["CanonicalGeometry", "CanonicalSegmentationDataset"]
