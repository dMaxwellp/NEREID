from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

def _make_odd(x: int) -> int:
    x = int(max(1, x))
    return x if x % 2 == 1 else x + 1

def _rounded_key_value(x: Optional[float], ndigits: int=5):
    if x is None:
        return None
    return round(float(x), ndigits)

@dataclass
class GeometryCache:
    h: int
    w: int
    cx: float
    cy: float
    Y: np.ndarray
    X: np.ndarray
    r: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    theta: np.ndarray
    theta_bin_180: np.ndarray
    polar_cache: Dict[Tuple[int, bytes], Dict[str, np.ndarray]] = field(default_factory=dict)
    ray_map_cache: Dict[Tuple, Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]] = field(default_factory=dict)

    def get_polar_cache(self, mask: np.ndarray, angle_bins_inst: int=180) -> Dict[str, np.ndarray]:
        m = np.asarray(mask, dtype=bool)
        key = (int(angle_bins_inst), np.packbits(m.reshape(-1)).tobytes())
        cached = self.polar_cache.get(key)
        if cached is not None:
            return cached
        bin_w = 360.0 / float(angle_bins_inst)
        theta_bin = np.floor(self.theta / bin_w).astype(np.int32)
        theta_bin = np.clip(theta_bin, 0, angle_bins_inst - 1)
        flat_mask = m.reshape(-1)
        theta_bin_flat = theta_bin.reshape(-1)
        bin_to_idx = []
        for b in range(int(angle_bins_inst)):
            idx = np.flatnonzero((theta_bin_flat == b) & flat_mask)
            bin_to_idx.append(idx)
        out = {'r': self.r, 'theta': self.theta, 'theta_bin': theta_bin, 'r_flat': self.r.reshape(-1), 'theta_flat': self.theta.reshape(-1), 'theta_bin_flat': theta_bin_flat, 'mask_flat': flat_mask, 'bin_to_idx': bin_to_idx, 'angle_bins_inst': int(angle_bins_inst), 'bin_w': float(bin_w)}
        self.polar_cache[key] = out
        return out

    def get_ray_maps(self, direction: int=+1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, steps: int=7, weighted: bool=True, meters_per_pixel: Optional[float]=None, min_dist_m: Optional[float]=None, max_dist_m: Optional[float]=None) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        key = (int(direction), _rounded_key_value(min_dist_base, 4), _rounded_key_value(max_dist_base, 4), _rounded_key_value(dist_slope_min, 5), _rounded_key_value(dist_slope_max, 5), int(max(1, steps)), bool(weighted), _rounded_key_value(meters_per_pixel, 8), _rounded_key_value(min_dist_m, 8), _rounded_key_value(max_dist_m, 8))
        cached = self.ray_map_cache.get(key)
        if cached is not None:
            return cached
        if direction not in (+1, -1):
            raise ValueError('direction must be +1 (outward) or -1 (inward).')
        r_px = np.maximum(self.r, 1e-06)
        if meters_per_pixel is not None and meters_per_pixel > 0:
            r_metric = r_px * float(meters_per_pixel)
            min_base_px = float(min_dist_m) / float(meters_per_pixel) if min_dist_m is not None else float(min_dist_base)
            max_base_px = float(max_dist_m) / float(meters_per_pixel) if max_dist_m is not None else float(max_dist_base)
            d_min = min_base_px + float(dist_slope_min) * r_metric / float(meters_per_pixel)
            d_max = max_base_px + float(dist_slope_max) * r_metric / float(meters_per_pixel)
        else:
            d_min = float(min_dist_base) + float(dist_slope_min) * r_px
            d_max = float(max_dist_base) + float(dist_slope_max) * r_px
        steps = int(max(1, steps))
        if weighted and steps >= 2:
            t_grid = np.linspace(0.0, 1.0, steps, dtype=np.float32)
            mu = 0.5
            sigma = 0.28
            w_step = np.exp(-0.5 * ((t_grid - mu) / sigma) ** 2).astype(np.float32)
            w_step = w_step / (w_step.max() + 1e-06)
        else:
            w_step = np.ones((steps,), dtype=np.float32)
        xs_list: List[np.ndarray] = []
        ys_list: List[np.ndarray] = []
        for i in range(steps):
            t = 0.0 if steps == 1 else i / (steps - 1)
            d_cur = d_min + t * (d_max - d_min)
            xs = self.X + int(direction) * d_cur * self.ux
            ys = self.Y + int(direction) * d_cur * self.uy
            xs_list.append(xs.astype(np.float32))
            ys_list.append(ys.astype(np.float32))
        out = (xs_list, ys_list, w_step.astype(np.float32))
        self.ray_map_cache[key] = out
        return out

@lru_cache(maxsize=16)
def get_geometry_cache(h: int, w: int, cx: float, cy: float) -> GeometryCache:
    h = int(h)
    w = int(w)
    cx = float(cx)
    cy = float(cy)
    y, x = np.mgrid[:h, :w]
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    dx = x - cx
    dy = y - cy
    r = np.hypot(dx, dy).astype(np.float32)
    r_safe = np.maximum(r, 1e-06)
    ux = (dx / r_safe).astype(np.float32)
    uy = (dy / r_safe).astype(np.float32)
    theta = ((np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0).astype(np.float32)
    theta_bin_180 = np.floor(theta / 2.0).astype(np.int32)
    theta_bin_180 = np.clip(theta_bin_180, 0, 179)
    return GeometryCache(h=h, w=w, cx=cx, cy=cy, Y=y, X=x, r=r, ux=ux, uy=uy, theta=theta, theta_bin_180=theta_bin_180)

def search_map_along_ray_cached(src_map: np.ndarray, geom: GeometryCache, direction: int=+1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, steps: int=7, lateral_radius: int=3, weighted: bool=True, meters_per_pixel: Optional[float]=None, min_dist_m: Optional[float]=None, max_dist_m: Optional[float]=None, lateral_radius_m: Optional[float]=None) -> np.ndarray:
    src_arr = np.asarray(src_map, dtype=np.float32)
    if src_arr.shape != (geom.h, geom.w):
        raise ValueError('src_map shape must match geometry cache shape')
    lat_px = int(lateral_radius)
    if meters_per_pixel is not None and meters_per_pixel > 0 and (lateral_radius_m is not None):
        lat_px = int(max(1, np.round(float(lateral_radius_m) / float(meters_per_pixel))))
    if lat_px > 0:
        ksz = _make_odd(2 * int(lat_px) + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        src = cv2.dilate(src_arr, kernel)
    else:
        src = src_arr
    xs_list, ys_list, w_step = geom.get_ray_maps(direction=direction, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, steps=steps, weighted=weighted, meters_per_pixel=meters_per_pixel, min_dist_m=min_dist_m, max_dist_m=max_dist_m)
    resp = np.zeros((geom.h, geom.w), dtype=np.float32)
    for xs, ys, wi in zip(xs_list, ys_list, w_step):
        sampled = cv2.remap(src, xs, ys, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        resp = np.maximum(resp, sampled * float(wi))
    return resp.astype(np.float32)
