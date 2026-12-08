import csv
import glob
import json
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from . import v5 as base_v5
from . import v7_persistent_saliency as topo_v7
from . import v8_copula_ptl_shadow as causal_v8
try:
    from .fast_runtime_cache import search_map_along_ray_cached
except Exception:
    search_map_along_ray_cached = None

def _safe_quantile(vals: np.ndarray, q: float, default: float=0.0) -> float:
    vals = np.asarray(vals)
    if vals.size == 0:
        return float(default)
    return float(np.quantile(vals, q))

def _normalize_map01(arr: np.ndarray, mask: Optional[np.ndarray]=None, q: float=0.995, eps: float=1e-06) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    if mask is None:
        valid = np.isfinite(out)
    else:
        valid = np.asarray(mask, dtype=bool) & np.isfinite(out)
    out[~np.isfinite(out)] = 0.0
    vals = out[valid]
    if vals.size == 0:
        return np.zeros_like(out, dtype=np.float32)
    scale = _safe_quantile(vals[vals > 0], q, default=float(vals.max()))
    if scale <= eps:
        scale = float(vals.max())
    if scale <= eps:
        return np.zeros_like(out, dtype=np.float32)
    out = np.clip(out / float(scale), 0.0, 1.0)
    if mask is not None:
        out[~np.asarray(mask, dtype=bool)] = 0.0
    return out.astype(np.float32)

def _to_u8_gray(arr01: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(arr01, dtype=np.float32), 0.0, 1.0)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

def _to_u8_rgb(arr01_rgb: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(arr01_rgb, dtype=np.float32), 0.0, 1.0)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

def _quantize01(arr01: np.ndarray, bins: int) -> np.ndarray:
    arr = np.asarray(arr01, dtype=np.float32)
    return np.clip(np.floor(np.clip(arr, 0.0, 1.0) * bins), 0, bins - 1).astype(np.int32)

def _mutual_info_discrete(x: np.ndarray, y: np.ndarray, x_bins: Optional[int]=None, y_bins: Optional[int]=None) -> float:
    x = np.asarray(x, dtype=np.int64).ravel()
    y = np.asarray(y, dtype=np.int64).ravel()
    if x.size == 0:
        return 0.0
    if x_bins is None:
        x_bins = int(x.max()) + 1
    if y_bins is None:
        y_bins = int(y.max()) + 1
    joint = np.zeros((x_bins, y_bins), dtype=np.float64)
    np.add.at(joint, (x, y), 1.0)
    total = float(joint.sum())
    if total <= 0:
        return 0.0
    joint /= total
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    prod = px @ py
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log2(joint[nz] / np.maximum(prod[nz], 1e-12))))

def _conditional_mutual_info_discrete(y: np.ndarray, m: np.ndarray, i: np.ndarray, m_bins: int, i_bins: int, y_bins: int) -> float:
    y = np.asarray(y, dtype=np.int64).ravel()
    m = np.asarray(m, dtype=np.int64).ravel()
    i = np.asarray(i, dtype=np.int64).ravel()
    if y.size == 0:
        return 0.0
    joint = np.zeros((y_bins, m_bins, i_bins), dtype=np.float64)
    np.add.at(joint, (y, m, i), 1.0)
    total = float(joint.sum())
    if total <= 0:
        return 0.0
    joint /= total
    p_yi = joint.sum(axis=1)
    p_mi = joint.sum(axis=0)
    p_i = joint.sum(axis=(0, 1))
    out = 0.0
    for yy in range(y_bins):
        for mm in range(m_bins):
            for ii in range(i_bins):
                p = float(joint[yy, mm, ii])
                if p <= 0.0:
                    continue
                denom = float(p_yi[yy, ii] * p_mi[mm, ii])
                numer = float(p * p_i[ii])
                if denom > 0.0 and numer > 0.0:
                    out += p * np.log2(numer / denom)
    return float(out)

def _fisher_ratio_binary(values: np.ndarray, label_binary: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    label_binary = np.asarray(label_binary, dtype=bool).ravel()
    pos = values[label_binary]
    neg = values[~label_binary]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    return float((pos.mean() - neg.mean()) ** 2 / (pos.var() + neg.var() + 1e-09))

def _extract_object_mask_from_color_gt(gt_bgr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt_bgr, dtype=np.uint8)
    red = (gt[:, :, 2] > 200) & (gt[:, :, 1] < 80) & (gt[:, :, 0] < 80)
    return red & np.asarray(valid_mask, dtype=bool)

def _extract_class_map_from_color_gt(gt_bgr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt_bgr, dtype=np.uint8)
    valid = np.asarray(valid_mask, dtype=bool)
    cls = np.zeros(gt.shape[:2], dtype=np.uint8)
    beige = (gt[:, :, 2] > 200) & (gt[:, :, 1] > 200) & (gt[:, :, 0] > 150)
    red = (gt[:, :, 2] > 200) & (gt[:, :, 1] < 80) & (gt[:, :, 0] < 80)
    cls[valid] = 0
    cls[beige & valid] = 1
    cls[red & valid] = 2
    return cls

def _write_metrics_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def compute_information_metrics(modality01: np.ndarray, original01: np.ndarray, valid_mask: np.ndarray, gt_bgr: np.ndarray, bins: int=16) -> Dict[str, float]:
    valid = np.asarray(valid_mask, dtype=bool)
    obj_mask = _extract_object_mask_from_color_gt(gt_bgr, valid)
    class_map = _extract_class_map_from_color_gt(gt_bgr, valid)
    m = _quantize01(np.asarray(modality01, dtype=np.float32)[valid], bins)
    i = _quantize01(np.asarray(original01, dtype=np.float32)[valid], bins)
    y_bin = obj_mask[valid].astype(np.uint8)
    y_cls = class_map[valid].astype(np.uint8)
    return {'mi_obj': _mutual_info_discrete(m, y_bin, bins, 2), 'cmi_obj_given_input': _conditional_mutual_info_discrete(y=y_bin, m=m, i=i, m_bins=bins, i_bins=bins, y_bins=2), 'mi_redundancy_input': _mutual_info_discrete(m, i, bins, bins), 'fisher_obj_bg': _fisher_ratio_binary(np.asarray(modality01, dtype=np.float32)[valid], y_bin), 'mi_3class': _mutual_info_discrete(m, y_cls, bins, 3), 'object_pixels': int(np.count_nonzero(obj_mask)), 'valid_pixels': int(np.count_nonzero(valid))}

def compute_shadow_deficit_field(base01: np.ndarray, mask: np.ndarray, sigma: float=5.0) -> np.ndarray:
    base = np.clip(np.asarray(base01, dtype=np.float32), 0.0, 1.0)
    smooth_bg = cv2.GaussianBlur(base, (0, 0), float(sigma)).astype(np.float32)
    deficit = np.clip(smooth_bg - base, 0.0, 1.0).astype(np.float32)
    deficit[~np.asarray(mask, dtype=bool)] = 0.0
    return deficit

def compute_causal_flux(obj_field01: np.ndarray, shadow_field01: np.ndarray, cx: float, cy: float, mask: np.ndarray, min_dist_base: float=3.0, max_dist_base: float=20.0, dist_slope_min: float=0.02, dist_slope_max: float=0.12, steps: int=9, lateral_radius: int=4, geom=None) -> Dict[str, np.ndarray]:
    obj = np.clip(np.asarray(obj_field01, dtype=np.float32), 0.0, 1.0)
    shd = np.clip(np.asarray(shadow_field01, dtype=np.float32), 0.0, 1.0)
    m = np.asarray(mask, dtype=bool)
    if geom is not None and search_map_along_ray_cached is not None:
        shadow_ahead = search_map_along_ray_cached(shd, geom=geom, direction=+1, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, steps=steps, lateral_radius=lateral_radius, weighted=True)
        obj_ahead = search_map_along_ray_cached(obj, geom=geom, direction=-1, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, steps=steps, lateral_radius=lateral_radius, weighted=True)
    else:
        shadow_ahead = base_v5.search_map_along_ray(shd, cx=cx, cy=cy, direction=+1, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, steps=steps, lateral_radius=lateral_radius, weighted=True)
        obj_ahead = base_v5.search_map_along_ray(obj, cx=cx, cy=cy, direction=-1, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, steps=steps, lateral_radius=lateral_radius, weighted=True)
    flux_obj = np.sqrt(np.clip(obj * shadow_ahead, 0.0, 1.0)).astype(np.float32)
    flux_shd = np.sqrt(np.clip(shd * obj_ahead, 0.0, 1.0)).astype(np.float32)
    flux = np.sqrt(np.clip(flux_obj * flux_shd, 0.0, 1.0)).astype(np.float32)
    flux[~m] = 0.0
    shadow_ahead[~m] = 0.0
    obj_ahead[~m] = 0.0
    return {'shadow_ahead': shadow_ahead.astype(np.float32), 'obj_ahead': obj_ahead.astype(np.float32), 'flux_obj': flux_obj.astype(np.float32), 'flux_shd': flux_shd.astype(np.float32), 'flux': flux.astype(np.float32)}

def extract_dense_evidence_for_v10(img_u8: np.ndarray, nlm_h: int=20, n_thresh: int=24, meters_per_pixel: Optional[float]=None, need_shadow_copula: bool=False, need_preview: bool=False, cache=None, topo_threshold: float=0.65, denoise_mode: str='nlm', tau_estimator: str='kendall', max_fit_points: int=512) -> Dict[str, np.ndarray]:
    img = np.asarray(img_u8, dtype=np.uint8)
    h, w = img.shape
    cx = w / 2.0
    cy = float(h - 1)
    geom = cache
    mask = base_v5.make_fan_mask(img, thr=1)
    eq = base_v5.range_equalize_radial(img, mask, cx=cx, cy=cy, smooth_ksize=41)
    denoise_mode = str(denoise_mode).lower()
    eq_u8 = np.clip(eq, 0, 255).astype(np.uint8)
    if denoise_mode == 'nlm':
        den = cv2.fastNlMeansDenoising(eq_u8, None, h=nlm_h, templateWindowSize=7, searchWindowSize=21).astype(np.float32)
    elif denoise_mode == 'median3':
        den = cv2.medianBlur(eq_u8, 3).astype(np.float32)
    elif denoise_mode == 'bilateral':
        den = cv2.bilateralFilter(eq_u8, 5, 20, 20).astype(np.float32)
    elif denoise_mode == 'gaussian':
        den = cv2.GaussianBlur(eq_u8, (3, 3), 0).astype(np.float32)
    elif denoise_mode == 'none':
        den = eq.astype(np.float32)
    else:
        raise ValueError(f'Unsupported denoise_mode: {denoise_mode}')
    base = base_v5.clahe_masked(den, mask, clipLimit=2.0, tileGridSize=(8, 8))
    base01 = np.clip(base / 255.0, 0.0, 1.0)
    obj_scale = base_v5.build_scale_aware_params(meters_per_pixel=meters_per_pixel, fg_size_px=7, bg_size_px=51, lateral_radius_px=4, min_dist_px=3.0, max_dist_px=20.0, fg_size_m=0.2 if meters_per_pixel else None, bg_size_m=1.5 if meters_per_pixel else None, lateral_radius_m=0.1 if meters_per_pixel else None, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.75 if meters_per_pixel else None)
    po_obj, slices_obj, obj_copula_debug = causal_v8.copula_directional_field(base, mask, cx=cx, cy=cy, look_inward=False, fg_size=obj_scale['fg_size'], bg_size=obj_scale['bg_size'], n_thresh=int(n_thresh), angle_bins=8, angle_width_deg=60.0, threshold_mode='quantile', threshold_q_low=0.55, threshold_q_high=0.995, active_q_u=0.72, active_q_v=0.72, min_active_points=48, max_fit_points=int(max_fit_points), tau_estimator=str(tau_estimator), cache=geom, theta_floor=0.18, tau_power=1.0, save_debug=need_preview)
    obj_field = _normalize_map01(po_obj, mask)
    if need_shadow_copula:
        po_shd, slices_shd, shd_copula_debug = causal_v8.copula_directional_field(255.0 - base, mask, cx=cx, cy=cy, look_inward=True, fg_size=max(9, obj_scale['fg_size']), bg_size=obj_scale['bg_size'], n_thresh=int(n_thresh), angle_bins=8, angle_width_deg=60.0, threshold_mode='quantile', threshold_q_low=0.55, threshold_q_high=0.995, active_q_u=0.72, active_q_v=0.72, min_active_points=48, max_fit_points=int(max_fit_points), tau_estimator=str(tau_estimator), cache=geom, theta_floor=0.18, tau_power=1.0, save_debug=need_preview)
        shadow_copula = _normalize_map01(po_shd, mask)
    else:
        slices_shd = []
        shd_copula_debug = {}
        shadow_copula = np.zeros_like(obj_field, dtype=np.float32)
    shadow_deficit = _normalize_map01(compute_shadow_deficit_field(base01, mask, sigma=5.0), mask)
    flux_dict = compute_causal_flux(obj_field01=obj_field, shadow_field01=shadow_deficit, cx=cx, cy=cy, mask=mask, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.12, steps=9, lateral_radius=obj_scale['lateral_radius'], geom=geom)
    flux_raw = _normalize_map01(flux_dict['flux_obj'], mask)
    topo_weight, topo_debug = build_topology_weight_map(score01=flux_raw, mask=mask, cx=cx, cy=cy, threshold=topo_threshold)
    causal_flux = _normalize_map01(flux_raw * (0.3 + 0.7 * topo_weight), mask)
    out = {'mask': mask.astype(np.uint8) * 255, 'valid': mask.astype(bool), 'base': base.astype(np.uint8), 'base01': base01.astype(np.float32), 'highlight': obj_field.astype(np.float32), 'shadow': shadow_deficit.astype(np.float32), 'flux_raw': flux_raw.astype(np.float32), 'topology': topo_weight.astype(np.float32), 'causal_flux': causal_flux.astype(np.float32)}
    if need_shadow_copula:
        out['po_shd'] = shadow_copula.astype(np.float32)
    if need_preview:
        gray_modality = _normalize_map01(0.25 * obj_field + causal_flux, mask)
        rgb_modality = np.dstack([obj_field, causal_flux, shadow_deficit]).astype(np.float32)
        rgb_modality[~mask] = 0.0
        out.update({'gray_modality': gray_modality, 'rgb_modality': rgb_modality, 'gray_u8': _to_u8_gray(gray_modality), 'rgb_u8': _to_u8_rgb(rgb_modality), 'po_obj': obj_field, 'shadow_deficit': shadow_deficit, 'topology_weight': topo_weight, 'obj_copula_debug': obj_copula_debug, 'shd_copula_debug': shd_copula_debug, 'topology_debug': topo_debug, 'slices_obj': slices_obj, 'slices_shd': slices_shd})
    return out

def build_topology_weight_map(score01: np.ndarray, mask: np.ndarray, cx: float, cy: float, threshold: float=0.65, max_area_soft: float=120.0, max_theta_soft: float=18.0, max_anisotropy_soft: float=20.0, compactness_soft: float=0.03) -> Tuple[np.ndarray, Dict]:
    score = np.clip(np.asarray(score01, dtype=np.float32), 0.0, 1.0)
    m = np.asarray(mask, dtype=bool)
    h, w = score.shape
    binary = (score >= float(threshold)) & m
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    polar = topo_v7._prepare_polar_cache(m, cx=cx, cy=cy, angle_bins_inst=180)
    wmap = np.zeros((h, w), dtype=np.float32)
    meta: List[Dict] = []
    for i in range(1, int(n)):
        region = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        shape = topo_v7._region_shape_stats(region, polar['r'], polar['theta'])
        theta_span = float(shape['theta_span_deg']) if np.isfinite(shape['theta_span_deg']) else 180.0
        anis = float(shape['anisotropy']) if np.isfinite(shape['anisotropy']) else 999.0
        compactness = float(shape['compactness']) if np.isfinite(shape['compactness']) else 0.0
        w_area = 1.0 / (1.0 + area / float(max_area_soft))
        w_span = np.exp(-0.5 * (theta_span / float(max_theta_soft)) ** 2)
        w_anis = np.exp(-0.5 * (max(0.0, anis - float(max_anisotropy_soft)) / 30.0) ** 2)
        w_comp = 1.0 - np.exp(-compactness / max(1e-06, float(compactness_soft)))
        w_reg = float(np.clip(w_area * w_span * w_anis * w_comp, 0.0, 1.0))
        wmap[region] = np.maximum(wmap[region], w_reg)
        meta.append({'id': int(i), 'area': int(area), 'theta_span_deg': float(theta_span), 'anisotropy': float(anis), 'compactness': float(compactness), 'weight': float(w_reg)})
    wmap[~m] = 0.0
    return (wmap.astype(np.float32), {'threshold': float(threshold), 'n_components': int(max(0, n - 1)), 'components': meta})

def build_dense_causal_modality(img_u8: np.ndarray, nlm_h: int=20, n_thresh: int=24, meters_per_pixel: Optional[float]=None, obj_weight: float=0.25, flux_weight: float=1.0, topo_threshold: float=0.65, save_debug: bool=False, vis_num_slices: int=8) -> Tuple[np.ndarray, np.ndarray, Dict]:
    img = np.asarray(img_u8, dtype=np.uint8)
    h, w = img.shape
    cx = w / 2.0
    cy = float(h - 1)
    mask = base_v5.make_fan_mask(img, thr=1)
    eq = base_v5.range_equalize_radial(img, mask, cx=cx, cy=cy, smooth_ksize=41)
    den = cv2.fastNlMeansDenoising(np.clip(eq, 0, 255).astype(np.uint8), None, h=nlm_h, templateWindowSize=7, searchWindowSize=21).astype(np.float32)
    base = base_v5.clahe_masked(den, mask, clipLimit=2.0, tileGridSize=(8, 8))
    base01 = np.clip(base / 255.0, 0.0, 1.0)
    obj_scale = base_v5.build_scale_aware_params(meters_per_pixel=meters_per_pixel, fg_size_px=7, bg_size_px=51, lateral_radius_px=4, min_dist_px=3.0, max_dist_px=20.0, fg_size_m=0.2 if meters_per_pixel else None, bg_size_m=1.5 if meters_per_pixel else None, lateral_radius_m=0.1 if meters_per_pixel else None, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.75 if meters_per_pixel else None)
    po_obj, slices_obj, obj_copula_debug = causal_v8.copula_directional_field(base, mask, cx=cx, cy=cy, look_inward=False, fg_size=obj_scale['fg_size'], bg_size=obj_scale['bg_size'], n_thresh=int(n_thresh), angle_bins=8, angle_width_deg=60.0, threshold_mode='quantile', threshold_q_low=0.55, threshold_q_high=0.995, active_q_u=0.72, active_q_v=0.72, min_active_points=48, max_fit_points=512, theta_floor=0.18, tau_power=1.0, save_debug=save_debug, vis_num_slices=vis_num_slices)
    po_shd, slices_shd, shd_copula_debug = causal_v8.copula_directional_field(255.0 - base, mask, cx=cx, cy=cy, look_inward=True, fg_size=max(9, obj_scale['fg_size']), bg_size=obj_scale['bg_size'], n_thresh=int(n_thresh), angle_bins=8, angle_width_deg=60.0, threshold_mode='quantile', threshold_q_low=0.55, threshold_q_high=0.995, active_q_u=0.72, active_q_v=0.72, min_active_points=48, max_fit_points=512, theta_floor=0.18, tau_power=1.0, save_debug=save_debug, vis_num_slices=vis_num_slices)
    obj_field = _normalize_map01(po_obj, mask)
    shadow_copula = _normalize_map01(po_shd, mask)
    shadow_deficit = _normalize_map01(compute_shadow_deficit_field(base01, mask, sigma=5.0), mask)
    flux_dict = compute_causal_flux(obj_field01=obj_field, shadow_field01=shadow_deficit, cx=cx, cy=cy, mask=mask, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.12, steps=9, lateral_radius=obj_scale['lateral_radius'])
    flux_raw = _normalize_map01(flux_dict['flux_obj'], mask)
    topo_weight, topo_debug = build_topology_weight_map(score01=flux_raw, mask=mask, cx=cx, cy=cy, threshold=topo_threshold)
    causal_flux = _normalize_map01(flux_raw * (0.3 + 0.7 * topo_weight), mask)
    gray_modality = _normalize_map01(float(obj_weight) * obj_field + float(flux_weight) * causal_flux, mask)
    rgb_modality = np.dstack([obj_field, causal_flux, shadow_deficit]).astype(np.float32)
    rgb_modality[~mask] = 0.0
    gray_u8 = _to_u8_gray(gray_modality)
    rgb_u8 = _to_u8_rgb(rgb_modality)
    debug = {}
    if save_debug:
        debug = {'mask': mask.astype(np.uint8) * 255, 'base': base.astype(np.uint8), 'base01': base01.astype(np.float32), 'po_obj': obj_field, 'po_shd': shadow_copula, 'shadow_deficit': shadow_deficit, 'flux_raw': flux_raw, 'topology_weight': topo_weight, 'causal_flux': causal_flux, 'gray_modality': gray_modality, 'rgb_modality': rgb_modality, 'obj_copula_debug': obj_copula_debug, 'shd_copula_debug': shd_copula_debug, 'topology_debug': topo_debug, 'slices_obj': slices_obj, 'slices_shd': slices_shd}
    return (gray_u8, rgb_u8, debug)

def evaluate_modalities(img_u8: np.ndarray, v9_gray_u8: np.ndarray, gt_bgr: Optional[np.ndarray]=None, v8_gray_u8: Optional[np.ndarray]=None, clahe_u8: Optional[np.ndarray]=None) -> List[Dict]:
    if gt_bgr is None:
        return []
    img = np.asarray(img_u8, dtype=np.uint8)
    valid = img > 0
    original01 = img.astype(np.float32) / 255.0
    if clahe_u8 is None:
        clahe_u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    modalities = {'input': img.astype(np.float32) / 255.0, 'clahe': np.asarray(clahe_u8, dtype=np.uint8).astype(np.float32) / 255.0, 'v9_gray': np.asarray(v9_gray_u8, dtype=np.uint8).astype(np.float32) / 255.0}
    if v8_gray_u8 is not None:
        modalities['v8_gray'] = np.asarray(v8_gray_u8, dtype=np.uint8).astype(np.float32) / 255.0
    rows: List[Dict] = []
    for name, modality in modalities.items():
        metrics = compute_information_metrics(modality01=modality, original01=original01, valid_mask=valid, gt_bgr=gt_bgr, bins=16)
        row = {'name': name}
        row.update(metrics)
        rows.append(row)
    rows.sort(key=lambda z: z['cmi_obj_given_input'], reverse=True)
    return rows

def save_causal_visuals(output_dir: str, name: str, gray_u8: np.ndarray, rgb_u8: np.ndarray, debug: Dict, metrics_rows: Optional[List[Dict]]=None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for sub in ['Stage1', 'Stage2', 'Stage3', 'Metrics']:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, 'Stage1', f'{name}_Base.png'), debug['base'])
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{name}_ObjCopula.png'), _to_u8_gray(debug['po_obj']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{name}_ShdCopula.png'), _to_u8_gray(debug['po_shd']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{name}_ShadowDeficit.png'), _to_u8_gray(debug['shadow_deficit']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{name}_FluxRaw.png'), _to_u8_gray(debug['flux_raw']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{name}_TopologyWeight.png'), _to_u8_gray(debug['topology_weight']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{name}_CausalFlux.png'), _to_u8_gray(debug['causal_flux']))
    cv2.imwrite(os.path.join(output_dir, f'{name}_GrayModality.png'), gray_u8)
    cv2.imwrite(os.path.join(output_dir, f'{name}_RGBModality.png'), rgb_u8[:, :, ::-1])
    if metrics_rows:
        with open(os.path.join(output_dir, 'Metrics', f'{name}_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(metrics_rows, f, ensure_ascii=False, indent=2)
        _write_metrics_csv(os.path.join(output_dir, 'Metrics', f'{name}_metrics.csv'), metrics_rows)

def _collect_image_paths(input_path: str, extensions: Tuple[str, ...]=('jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff')) -> List[str]:
    if os.path.isdir(input_path):
        paths: List[str] = []
        for ext in extensions:
            paths.extend(glob.glob(os.path.join(input_path, f'*.{ext}')))
            paths.extend(glob.glob(os.path.join(input_path, f'*.{ext.upper()}')))
        return sorted(set(paths))
    if os.path.isfile(input_path):
        return [input_path]
    return []

def _infer_gt_path(image_path: str, gt_path: Optional[str]=None) -> Optional[str]:
    if gt_path and os.path.isfile(gt_path):
        return gt_path
    stem, _ = os.path.splitext(image_path)
    cand = f'{stem}_color.png'
    if os.path.isfile(cand):
        return cand
    return None
