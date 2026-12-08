"""Deterministic, supervision-synchronous sonar augmentation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Sampler


# Keep augmentation sampling deterministic for a fixed seed and epoch.
AUGMENTATION_ALGORITHM_VERSION = "phase-h-augment-v1"
GLOBAL_SYNC_ALGORITHM_VERSION = "phase-h-global-sync-v1"
IDENTITY_PROFILE = "identity"
SONAR_PHOTO_PROFILE = "sonar_photo_v1"
SONAR_GLOBAL_SYNC_PROFILE = "sonar_global_sync_v1"
SUPPORTED_PROFILES = {
    IDENTITY_PROFILE,
    SONAR_PHOTO_PROFILE,
    SONAR_GLOBAL_SYNC_PROFILE,
}


SONAR_PHOTO_V1_DEFAULTS: dict[str, float] = {
    "gain_probability": 0.80,
    "gain_min": 0.92,
    "gain_max": 1.08,
    "brightness_probability": 0.60,
    "brightness_delta_min": -0.03,
    "brightness_delta_max": 0.03,
    "contrast_probability": 0.80,
    "contrast_min": 0.92,
    "contrast_max": 1.08,
    "gamma_probability": 0.50,
    "gamma_min": 0.92,
    "gamma_max": 1.08,
    "speckle_probability": 0.35,
    "speckle_std_min": 0.005,
    "speckle_std_max": 0.025,
    "sensor_noise_probability": 0.35,
    "sensor_noise_std_min": 0.002,
    "sensor_noise_std_max": 0.012,
    "blur_probability": 0.10,
    "blur_sigma_min": 0.20,
    "blur_sigma_max": 0.60,
    "sharpen_probability": 0.10,
    "sharpen_amount_min": 0.05,
    "sharpen_amount_max": 0.20,
}


# Hue/saturation are absent because the
# MarineDebris frames are true grayscale encoded as RGB; creating chroma is a
# domain shift, not a sonar nuisance.  CLAHE is intentionally absent because
# its tile-local, non-linear mapping can reverse cross-tile highlight/shadow
# ordering used by CUPT.  All enabled photometric operations act on the whole
# frame and use conservative amplitudes already supported by the P1 control.
SONAR_GLOBAL_SYNC_V1_DEFAULTS: dict[str, float] = {
    **SONAR_PHOTO_V1_DEFAULTS,
    "horizontal_flip_probability": 0.50,
    "rotation_probability": 0.60,
    "rotation_degrees_min": -3.0,
    "rotation_degrees_max": 3.0,
    "scale_probability": 0.60,
    "scale_min": 0.94,
    "scale_max": 1.00,
    "fit_margin_pixels": 1.0,
}


_IDENTITY_HOMOGRAPHY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
_PHOTOMETRIC_PROFILES = {SONAR_PHOTO_PROFILE, SONAR_GLOBAL_SYNC_PROFILE}


@dataclass(frozen=True, slots=True)
class AugmentSpec:
    profile_id: str
    algorithm_version: str
    experiment_seed: int
    epoch: int
    image_id: str
    sample_seed: int
    noise_seed: int
    photometric: dict[str, float | bool]
    spatial: dict[str, float | bool]
    native_xy_homography: tuple[float, ...]
    reflection: bool
    source_hw: tuple[int, int]
    target_hw: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EpochShuffleSampler(Sampler[int]):
    """Epoch-addressable shuffle order that resumes without RNG replay."""

    def __init__(self, data_source: Any, seed: int) -> None:
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(
            _sample_seed(self.seed, self.epoch, "__sampler__", "shuffle")
        )
        yield from torch.randperm(len(self.data_source), generator=generator).tolist()

    def __len__(self) -> int:
        return len(self.data_source)


def normalize_augmentation_profile(profile_id: str | None) -> str:
    if profile_id is None:
        return IDENTITY_PROFILE
    normalized = str(profile_id).strip().lower()
    if normalized not in SUPPORTED_PROFILES:
        raise ValueError(
            f"augmentation profile must be one of {sorted(SUPPORTED_PROFILES)}, "
            f"got {profile_id!r}"
        )
    return normalized


def _validate_settings(result: dict[str, float]) -> dict[str, float]:
    probability_names = [name for name in result if name.endswith("_probability")]
    for name in probability_names:
        if not math.isfinite(result[name]) or not 0.0 <= result[name] <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1]")
    ranges = (
        ("gain_min", "gain_max", 0.0, False),
        ("brightness_delta_min", "brightness_delta_max", -1.0, False),
        ("contrast_min", "contrast_max", 0.0, False),
        ("gamma_min", "gamma_max", 0.0, False),
        ("speckle_std_min", "speckle_std_max", 0.0, True),
        ("sensor_noise_std_min", "sensor_noise_std_max", 0.0, True),
        ("blur_sigma_min", "blur_sigma_max", 0.0, True),
        ("sharpen_amount_min", "sharpen_amount_max", 0.0, True),
    )
    for low_name, high_name, lower, inclusive in ranges:
        low, high = result[low_name], result[high_name]
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError(f"invalid augmentation range {low_name}/{high_name}")
        if low < lower or (not inclusive and low == lower and lower == 0.0):
            raise ValueError(f"{low_name} is outside its valid range")
    if not -1.0 <= result["brightness_delta_min"] <= result["brightness_delta_max"] <= 1.0:
        raise ValueError("brightness deltas must lie in [-1, 1]")
    return result


def resolve_sonar_photo_config(
    configured: Mapping[str, Any] | None,
) -> dict[str, float]:
    result = dict(SONAR_PHOTO_V1_DEFAULTS)
    if configured:
        unknown = sorted(set(configured).difference(result))
        if unknown:
            raise ValueError(f"unknown sonar_photo_v1 settings: {unknown}")
        result.update({str(key): float(value) for key, value in configured.items()})
    return _validate_settings(result)


def resolve_global_sync_config(
    configured: Mapping[str, Any] | None,
) -> dict[str, float]:
    result = dict(SONAR_GLOBAL_SYNC_V1_DEFAULTS)
    if configured:
        unknown = sorted(set(configured).difference(result))
        if unknown:
            raise ValueError(f"unknown sonar_global_sync_v1 settings: {unknown}")
        result.update({str(key): float(value) for key, value in configured.items()})
    _validate_settings({key: result[key] for key in SONAR_PHOTO_V1_DEFAULTS})
    for name in (
        "horizontal_flip_probability",
        "rotation_probability",
        "scale_probability",
    ):
        if not math.isfinite(result[name]) or not 0.0 <= result[name] <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1]")
    for low_name, high_name in (
        ("rotation_degrees_min", "rotation_degrees_max"),
        ("scale_min", "scale_max"),
    ):
        low, high = result[low_name], result[high_name]
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError(f"invalid augmentation range {low_name}/{high_name}")
    if result["rotation_degrees_min"] < -5.0 or result["rotation_degrees_max"] > 5.0:
        raise ValueError("synchronized rotation is safety-capped to [-5, 5] degrees")
    if not 0.90 <= result["scale_min"] <= result["scale_max"] <= 1.0:
        raise ValueError("synchronized scale must lie in [0.90, 1.0]")
    margin = result["fit_margin_pixels"]
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("fit_margin_pixels must be finite and non-negative")
    return result


def augmentation_profile_settings(
    profile_id: str,
    configured: Mapping[str, Any] | None,
) -> dict[str, Any]:
    normalized = normalize_augmentation_profile(profile_id)
    if normalized == SONAR_PHOTO_PROFILE:
        parameters = resolve_sonar_photo_config(configured)
    elif normalized == SONAR_GLOBAL_SYNC_PROFILE:
        parameters = resolve_global_sync_config(configured)
    else:
        parameters = {}
    payload = {
        "algorithm_version": (
            GLOBAL_SYNC_ALGORITHM_VERSION
            if normalized == SONAR_GLOBAL_SYNC_PROFILE
            else AUGMENTATION_ALGORITHM_VERSION
        ),
        "profile_id": normalized,
        "parameters": parameters,
        "seed_rule": "experiment_seed + epoch + sample_name",
        "spatial_transform": (
            "fit-contained native homography"
            if normalized == SONAR_GLOBAL_SYNC_PROFILE
            else "identity"
        ),
    }
    return payload


def _algorithm_version(profile_id: str) -> str:
    return (
        GLOBAL_SYNC_ALGORITHM_VERSION
        if profile_id == SONAR_GLOBAL_SYNC_PROFILE
        else AUGMENTATION_ALGORITHM_VERSION
    )


def _sample_seed(
    experiment_seed: int, epoch: int, image_id: str, profile_id: str
) -> int:
    token = 0
    for value in f"{image_id}\0{profile_id}\0{_algorithm_version(profile_id)}".encode(
        "utf-8"
    ):
        token = (token * 257 + int(value) + 1) & ((1 << 63) - 1)
    return (
        int(experiment_seed) * 1_000_003
        + int(epoch) * 97_409
        + token
    ) & ((1 << 63) - 1)


def _fit_contained_homography(
    source_hw: tuple[int, int],
    *,
    horizontal_flip: bool,
    rotation_degrees: float,
    requested_scale: float,
    margin_pixels: float,
) -> tuple[np.ndarray, float, float]:
    """Return a centered similarity transform whose full source stays visible."""

    height, width = source_hw
    if min(height, width) <= 1:
        raise ValueError("global spatial augmentation needs source dimensions > 1")
    theta = math.radians(float(rotation_degrees))
    cosine, sine = abs(math.cos(theta)), abs(math.sin(theta))
    span_w = cosine * (width - 1) + sine * (height - 1)
    span_h = sine * (width - 1) + cosine * (height - 1)
    available_w = (width - 1) - 2.0 * float(margin_pixels)
    available_h = (height - 1) - 2.0 * float(margin_pixels)
    if available_w <= 0.0 or available_h <= 0.0:
        raise ValueError("fit margin leaves no spatial augmentation canvas")
    fit_scale = min(available_w / max(span_w, 1e-12), available_h / max(span_h, 1e-12), 1.0)
    effective_scale = min(float(requested_scale), fit_scale)
    if effective_scale <= 0.0:
        raise ValueError("computed spatial scale is non-positive")

    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    affine = cv2.getRotationMatrix2D(center, float(rotation_degrees), effective_scale)
    homography = np.eye(3, dtype=np.float64)
    homography[:2] = affine
    if horizontal_flip:
        flip = np.array(
            [[-1.0, 0.0, width - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        homography = homography @ flip

    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]],
        dtype=np.float64,
    )
    transformed = transform_xy(corners, homography)
    tolerance = 1e-7
    if (
        transformed[:, 0].min() < -tolerance
        or transformed[:, 0].max() > width - 1 + tolerance
        or transformed[:, 1].min() < -tolerance
        or transformed[:, 1].max() > height - 1 + tolerance
    ):
        raise RuntimeError("fit-contained homography unexpectedly truncates source corners")
    return homography, effective_scale, fit_scale


def sample_augment_spec(
    profile_id: str,
    *,
    experiment_seed: int,
    epoch: int,
    image_id: str,
    source_hw: Sequence[int],
    target_hw: Sequence[int],
    configured: Mapping[str, Any] | None = None,
) -> AugmentSpec:
    normalized = normalize_augmentation_profile(profile_id)
    source = tuple(int(value) for value in source_hw)
    target = tuple(int(value) for value in target_hw)
    if len(source) != 2 or len(target) != 2 or min(*source, *target) <= 0:
        raise ValueError("source_hw and target_hw must be positive height/width pairs")
    sample_seed = _sample_seed(
        experiment_seed, epoch, str(image_id), normalized
    )
    rng = np.random.default_rng(sample_seed)
    noise_seed = int(rng.integers(0, np.iinfo(np.int64).max, endpoint=False))
    photometric: dict[str, float | bool] = {}
    spatial: dict[str, float | bool] = {}
    homography = np.eye(3, dtype=np.float64)
    reflection = False

    if normalized in _PHOTOMETRIC_PROFILES:
        settings = (
            resolve_global_sync_config(configured)
            if normalized == SONAR_GLOBAL_SYNC_PROFILE
            else resolve_sonar_photo_config(configured)
        )

        def draw(operation: str, value_name: str, identity: float) -> float:
            enabled = bool(rng.random() < settings[f"{operation}_probability"])
            photometric[f"{operation}_enabled"] = enabled
            if not enabled:
                return identity
            return float(
                rng.uniform(
                    settings[f"{value_name}_min"], settings[f"{value_name}_max"]
                )
            )

        photometric.update(
            {
                "gain": draw("gain", "gain", 1.0),
                "brightness_delta": draw("brightness", "brightness_delta", 0.0),
                "contrast": draw("contrast", "contrast", 1.0),
                "gamma": draw("gamma", "gamma", 1.0),
                "speckle_std": draw("speckle", "speckle_std", 0.0),
                "sensor_noise_std": draw(
                    "sensor_noise", "sensor_noise_std", 0.0
                ),
                "blur_sigma": draw("blur", "blur_sigma", 0.0),
                "sharpen_amount": draw("sharpen", "sharpen_amount", 0.0),
            }
        )
        if normalized == SONAR_GLOBAL_SYNC_PROFILE:
            reflection = bool(rng.random() < settings["horizontal_flip_probability"])
            rotation_enabled = bool(rng.random() < settings["rotation_probability"])
            rotation = (
                float(rng.uniform(settings["rotation_degrees_min"], settings["rotation_degrees_max"]))
                if rotation_enabled
                else 0.0
            )
            scale_enabled = bool(rng.random() < settings["scale_probability"])
            requested_scale = (
                float(rng.uniform(settings["scale_min"], settings["scale_max"]))
                if scale_enabled
                else 1.0
            )
            homography, effective_scale, fit_scale = _fit_contained_homography(
                (source[0], source[1]),
                horizontal_flip=reflection,
                rotation_degrees=rotation,
                requested_scale=requested_scale,
                margin_pixels=settings["fit_margin_pixels"],
            )
            spatial = {
                "horizontal_flip": reflection,
                "rotation_enabled": rotation_enabled,
                "rotation_degrees": rotation,
                "scale_enabled": scale_enabled,
                "requested_scale": requested_scale,
                "effective_scale": effective_scale,
                "fit_scale": fit_scale,
                "fit_margin_pixels": settings["fit_margin_pixels"],
                "fallback_identity": False,
            }

    return AugmentSpec(
        profile_id=normalized,
        algorithm_version=_algorithm_version(normalized),
        experiment_seed=int(experiment_seed),
        epoch=int(epoch),
        image_id=str(image_id),
        sample_seed=sample_seed,
        noise_seed=noise_seed,
        photometric=photometric,
        spatial=spatial,
        native_xy_homography=tuple(float(value) for value in homography.reshape(-1)),
        reflection=reflection,
        source_hw=(source[0], source[1]),
        target_hw=(target[0], target[1]),
    )


def homography_matrix(spec: AugmentSpec) -> np.ndarray:
    matrix = np.asarray(spec.native_xy_homography, dtype=np.float64)
    if matrix.size != 9 or not np.isfinite(matrix).all():
        raise ValueError("AugmentSpec native_xy_homography must contain nine finite values")
    matrix = matrix.reshape(3, 3)
    if not np.allclose(matrix[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-10):
        raise ValueError("only affine native homographies are supported")
    return matrix


def transform_xy(points: np.ndarray | Sequence[Sequence[float]], homography: np.ndarray) -> np.ndarray:
    value = np.asarray(points, dtype=np.float64)
    if value.ndim == 1:
        value = value[None]
    if value.ndim != 2 or value.shape[1] != 2:
        raise ValueError("points must have shape [N,2]")
    homogeneous = np.concatenate((value, np.ones((len(value), 1))), axis=1)
    transformed = homogeneous @ np.asarray(homography, dtype=np.float64).T
    return transformed[:, :2] / transformed[:, 2:3]


def has_spatial_transform(spec: AugmentSpec) -> bool:
    return not np.allclose(
        homography_matrix(spec), np.eye(3), rtol=0.0, atol=1e-12
    )


def spatial_scale_and_orthogonal(spec: AugmentSpec) -> tuple[float, np.ndarray]:
    linear = homography_matrix(spec)[:2, :2]
    singular = np.linalg.svd(linear, compute_uv=False)
    scale = float(singular.mean())
    if scale <= 0.0 or not np.allclose(singular, scale, rtol=1e-6, atol=1e-8):
        raise ValueError("native homography must be isotropic")
    orthogonal = linear / scale
    if not np.allclose(orthogonal.T @ orthogonal, np.eye(2), rtol=1e-6, atol=1e-6):
        raise ValueError("native homography linear part is not a scaled orthogonal matrix")
    return scale, orthogonal


def replace_spatial_with_identity(spec: AugmentSpec) -> AugmentSpec:
    """Deterministically retain photometric noise while disabling unsafe geometry."""

    spatial = dict(spec.spatial)
    spatial.update(
        {
            "horizontal_flip": False,
            "rotation_enabled": False,
            "rotation_degrees": 0.0,
            "scale_enabled": False,
            "requested_scale": 1.0,
            "effective_scale": 1.0,
            "fit_scale": 1.0,
            "fallback_identity": True,
        }
    )
    return replace(
        spec,
        spatial=spatial,
        native_xy_homography=_IDENTITY_HOMOGRAPHY,
        reflection=False,
    )


def warp_native_array(
    value: np.ndarray,
    spec: AugmentSpec,
    *,
    interpolation: int,
    border_value: float | tuple[float, ...] = 0.0,
) -> np.ndarray:
    array = np.asarray(value)
    if tuple(array.shape[:2]) != spec.source_hw:
        raise ValueError(
            f"native array shape {array.shape[:2]} differs from AugmentSpec {spec.source_hw}"
        )
    if not has_spatial_transform(spec):
        return array.copy()
    height, width = spec.source_hw
    return cv2.warpPerspective(
        array,
        homography_matrix(spec),
        (width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def support_survives_spatial_transform(
    masks: Sequence[np.ndarray | torch.Tensor], spec: AugmentSpec
) -> bool:
    """Check that every non-empty discrete support remains non-empty."""

    if not has_spatial_transform(spec):
        return True
    for mask in masks:
        value = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
        if value.ndim != 2 or tuple(value.shape) != spec.source_hw:
            raise ValueError("support masks must be native [H,W] rasters")
        binary = value.astype(bool)
        if binary.any():
            warped = warp_native_array(
                binary.astype(np.uint8), spec, interpolation=cv2.INTER_NEAREST
            )
            if not np.asarray(warped).astype(bool).any():
                return False
    return True


def apply_sonar_photometric(image: np.ndarray, spec: AugmentSpec) -> np.ndarray:
    """Apply the frozen global photometric pipeline in native coordinates."""

    value = np.asarray(image)
    if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
        raise ValueError("sonar photometric input must be an RGB uint8 array")
    if tuple(value.shape[:2]) != spec.source_hw:
        raise ValueError(
            f"image shape {value.shape[:2]} differs from AugmentSpec {spec.source_hw}"
        )
    if spec.profile_id == IDENTITY_PROFILE:
        return value
    if spec.profile_id not in _PHOTOMETRIC_PROFILES:
        raise ValueError(f"profile {spec.profile_id!r} does not use this photometric pipeline")

    parameters = spec.photometric
    transformed = value.astype(np.float32) / 255.0
    transformed = transformed * float(parameters["gain"])
    transformed = transformed + float(parameters["brightness_delta"])
    mean = transformed.mean(axis=(0, 1), keepdims=True)
    transformed = (
        transformed - mean
    ) * float(parameters["contrast"]) + mean
    transformed = np.clip(transformed, 0.0, 1.0)
    transformed = transformed ** float(parameters["gamma"])

    noise_rng = np.random.default_rng(spec.noise_seed)
    speckle_std = float(parameters["speckle_std"])
    if speckle_std > 0.0:
        speckle = noise_rng.normal(
            0.0, speckle_std, size=(*transformed.shape[:2], 1)
        ).astype(np.float32)
        transformed = transformed * (1.0 + speckle)
    sensor_std = float(parameters["sensor_noise_std"])
    if sensor_std > 0.0:
        sensor_noise = noise_rng.normal(
            0.0, sensor_std, size=(*transformed.shape[:2], 1)
        ).astype(np.float32)
        transformed = transformed + sensor_noise

    blur_sigma = float(parameters["blur_sigma"])
    if blur_sigma > 0.0:
        transformed = cv2.GaussianBlur(
            transformed, (3, 3), sigmaX=blur_sigma, sigmaY=blur_sigma
        )
    sharpen_amount = float(parameters["sharpen_amount"])
    if sharpen_amount > 0.0:
        local_blur = cv2.GaussianBlur(
            transformed, (3, 3), sigmaX=0.5, sigmaY=0.5
        )
        transformed = transformed + sharpen_amount * (transformed - local_blur)
    return np.rint(np.clip(transformed, 0.0, 1.0) * 255.0).astype(np.uint8)


__all__ = [
    "AUGMENTATION_ALGORITHM_VERSION",
    "GLOBAL_SYNC_ALGORITHM_VERSION",
    "AugmentSpec",
    "EpochShuffleSampler",
    "IDENTITY_PROFILE",
    "SONAR_GLOBAL_SYNC_PROFILE",
    "SONAR_GLOBAL_SYNC_V1_DEFAULTS",
    "SONAR_PHOTO_PROFILE",
    "SONAR_PHOTO_V1_DEFAULTS",
    "apply_sonar_photometric",
    "augmentation_profile_settings",
    "has_spatial_transform",
    "homography_matrix",
    "normalize_augmentation_profile",
    "replace_spatial_with_identity",
    "resolve_global_sync_config",
    "resolve_sonar_photo_config",
    "sample_augment_spec",
    "spatial_scale_and_orthogonal",
    "support_survives_spatial_transform",
    "transform_xy",
    "warp_native_array",
]
