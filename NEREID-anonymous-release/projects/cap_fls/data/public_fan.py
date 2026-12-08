from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np
from scipy import ndimage as ndi


def _validate_inputs(image: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(image)
    support = np.asarray(valid, dtype=bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("fan detection requires an RGB uint8 image")
    if support.shape != rgb.shape[:2] or not support.any():
        raise ValueError("valid support must be a non-empty image-sized mask")
    return rgb, support


def _dominant_border_colour(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    height, width = valid.shape
    border_width = max(2, int(round(min(height, width) * 0.04)))
    border = np.zeros_like(valid)
    border[:border_width] = True
    border[-border_width:] = True
    border[:, :border_width] = True
    border[:, -border_width:] = True
    pixels = rgb[border & valid]
    if pixels.shape[0] < 16:
        pixels = rgb[valid]
    quantised = (pixels.astype(np.uint16) // 4).astype(np.int16)
    colours, counts = np.unique(quantised, axis=0, return_counts=True)
    selected = colours[int(np.argmax(counts))]
    return np.median(pixels[np.all(quantised == selected[None], axis=1)], axis=0).astype(
        np.float32
    )


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index


def _nominal_origin(valid: np.ndarray) -> tuple[int, int]:
    y, x = np.nonzero(valid)
    if x.size == 0:
        raise ValueError("valid support is empty")
    return int(np.floor(0.5 * (x.min() + x.max() + 1.0))), int(y.max())


def _fit_sector_hull(component: np.ndarray, valid: np.ndarray) -> np.ndarray:
    y, x = np.nonzero(component)
    if x.size < 3:
        return component.copy()
    origin_x, origin_y = _nominal_origin(valid)
    points = np.column_stack((x, y)).astype(np.int32)
    points = np.concatenate(
        (points, np.asarray([[origin_x, origin_y]], dtype=np.int32)), axis=0
    )
    hull = cv2.convexHull(points.reshape(-1, 1, 2))
    fitted = np.zeros_like(valid, dtype=np.uint8)
    cv2.fillConvexPoly(fitted, hull, 1)
    return fitted.astype(bool) & valid


def detect_acoustic_fan(
    image: np.ndarray, valid: np.ndarray, config: Mapping[str, Any]
) -> np.ndarray:
    rgb, support = _validate_inputs(image, valid)
    threshold = float(config["rgb_distance_threshold"])
    closing_size = int(config["closing_size"])
    if threshold <= 0.0 or closing_size <= 0 or closing_size % 2 == 0:
        raise ValueError("fan threshold must be positive and closing_size must be odd")
    background = _dominant_border_colour(rgb, support)
    distance = np.linalg.norm(rgb.astype(np.float32) - background[None, None], axis=2)
    seed = (distance >= threshold) & support
    structure = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (closing_size, closing_size)
    )
    closed = cv2.morphologyEx(
        seed.astype(np.uint8), cv2.MORPH_CLOSE, structure, iterations=1
    ).astype(bool)
    fan = _largest_component(closed & support)
    if bool(config.get("fill_holes", True)):
        fan = ndi.binary_fill_holes(fan).astype(bool) & support
    if bool(config.get("sector_hull_from_content_bottom_center", True)):
        fan = _fit_sector_hull(fan, support)
    if not fan.any() or np.any(fan & ~support):
        raise ValueError("fan detector produced invalid support")
    return np.ascontiguousarray(fan)


__all__ = ["detect_acoustic_fan"]
