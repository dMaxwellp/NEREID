import itertools
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from . import v5 as base_v5
from . import v7_persistent_saliency as topo_v7
from . import v10_probabilistic_causal_modality as base_v10
try:
    from .fast_runtime_cache import search_map_along_ray_cached
except Exception:
    search_map_along_ray_cached = None

def _safe_quantile(vals: np.ndarray, q: float, default: float=0.0) -> float:
    vals = np.asarray(vals)
    if vals.size == 0:
        return float(default)
    return float(np.quantile(vals, q))

def _normalize01(arr: np.ndarray, mask: Optional[np.ndarray]=None, q: float=0.995, eps: float=1e-06) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    if mask is None:
        valid = np.isfinite(out)
    else:
        valid = np.asarray(mask, dtype=bool) & np.isfinite(out)
    out[~np.isfinite(out)] = 0.0
    vals = out[valid]
    vals = vals[vals > 0]
    if vals.size == 0:
        out[:] = 0.0
        return out.astype(np.float32)
    scale = _safe_quantile(vals, q, default=float(vals.max()))
    if scale <= eps:
        scale = float(vals.max())
    if scale <= eps:
        out[:] = 0.0
        return out.astype(np.float32)
    out = np.clip(out / float(scale), 0.0, 1.0)
    if mask is not None:
        out[~np.asarray(mask, dtype=bool)] = 0.0
    return out.astype(np.float32)

def _to_u8(arr01: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(arr01, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)

def _make_disk(radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

def _gradient_magnitude(img01: np.ndarray) -> np.ndarray:
    img = np.asarray(img01, dtype=np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)

def _binary_object_mask(gt_u8: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    return (np.asarray(gt_u8, dtype=np.uint8) > 0) & np.asarray(valid_mask, dtype=bool)

def _boundary_band(mask: np.ndarray, radius: int) -> np.ndarray:
    obj = np.asarray(mask, dtype=np.uint8)
    k = _make_disk(radius)
    dil = cv2.dilate(obj, k, iterations=1) > 0
    ero = cv2.erode(obj, k, iterations=1) > 0
    return dil & ~ero

def _mean_on(arr: np.ndarray, mask: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.asarray(arr, dtype=np.float32)[mask]))

@dataclass
class PairCache:
    image_id: str
    image_u8: np.ndarray
    gt_u8: Optional[np.ndarray]
    feature_cache: base_v10.FeatureCache
    pred: Dict[str, np.ndarray]

def _load_json(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def _extract_runtime_params(bundle: Dict) -> Tuple[Dict, Dict, str]:
    if 'tuning' in bundle:
        params = dict(bundle['tuning']['best_params'])
        v10_bundle = bundle.get('v10_bundle', {})
        constraint_mode = str(bundle.get('constraint_mode', bundle['tuning'].get('constraint_mode', 'none')))
        return (params, v10_bundle, constraint_mode)
    if 'best_params' in bundle:
        return (dict(bundle['best_params']), bundle.get('v10_bundle', {}), str(bundle.get('constraint_mode', 'none')))
    return (dict(bundle), bundle.get('v10_bundle', {}), str(bundle.get('constraint_mode', 'none')))

def build_pair_cache(image_id: str, img_u8: np.ndarray, gt_u8: Optional[np.ndarray], v10_bundle: Dict) -> PairCache:
    pred, metrics, feature_cache = base_v10.generate_for_image(img_u8=img_u8, image_id=image_id, model_bundle=v10_bundle, gt_u8=gt_u8)
    del metrics
    return PairCache(image_id=image_id, image_u8=np.asarray(img_u8, dtype=np.uint8), gt_u8=None if gt_u8 is None else np.asarray(gt_u8, dtype=np.uint8), feature_cache=feature_cache, pred=pred)

def prepare_pair_caches(image_dir: str, gt_dir: str, image_ids: Sequence[str], v10_bundle: Dict) -> List[PairCache]:
    caches: List[PairCache] = []
    for image_id in image_ids:
        img = cv2.imread(os.path.join(image_dir, image_id + '.jpg'), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(os.path.join(gt_dir, image_id + '.png'), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            continue
        caches.append(build_pair_cache(image_id, img, gt, v10_bundle))
    return caches

def _weak_shadow_pseudo_masks(cache: PairCache, radius: int=3) -> Tuple[np.ndarray, np.ndarray]:
    valid = np.asarray(cache.feature_cache.valid_mask, dtype=bool)
    gt = cache.gt_u8
    if gt is None:
        empty = np.zeros_like(valid, dtype=bool)
        return (empty, empty)
    obj = _binary_object_mask(gt, valid)
    if not np.any(obj):
        empty = np.zeros_like(valid, dtype=bool)
        return (empty, empty)
    h, w = obj.shape
    cx = w / 2.0
    cy = float(h - 1)
    polar = topo_v7._prepare_polar_cache(valid, cx=cx, cy=cy, angle_bins_inst=180)
    n, labels = cv2.connectedComponents(obj.astype(np.uint8), connectivity=8)
    band_union = np.zeros_like(obj, dtype=bool)
    for idx in range(1, int(n)):
        region = labels == idx
        if not np.any(region):
            continue
        band, meta = topo_v7._build_shadow_band_from_region(region, polar, min_dist_base=3.0, max_dist_base=20.0, dist_slope_min=0.02, dist_slope_max=0.12, angle_pad_bins=2)
        del meta
        band_union |= band & valid
    base01 = np.asarray(cache.feature_cache.feature_maps['base01'], dtype=np.float32)
    local_bg = cv2.GaussianBlur(base01, (0, 0), 4.5).astype(np.float32)
    shadow_def = _normalize01(np.clip(local_bg - base01, 0.0, 1.0), valid)
    shadow_score = _normalize01(cache.pred['shadow'] * cache.pred['transformed']['coherence'] * shadow_def, valid)
    band_vals = shadow_score[band_union]
    q = _safe_quantile(band_vals[band_vals > 0], 0.85, default=0.0) if np.any(band_union) else 0.0
    pos = band_union & (shadow_score >= max(0.1, q))
    neg = valid & ~band_union & ~cv2.dilate(obj.astype(np.uint8), _make_disk(radius), iterations=1).astype(bool)
    return (pos.astype(bool), neg.astype(bool))

def _boundary_pseudo_masks(cache: PairCache, shadow_pos: np.ndarray, radius: int=3) -> Tuple[np.ndarray, np.ndarray]:
    valid = np.asarray(cache.feature_cache.valid_mask, dtype=bool)
    gt = cache.gt_u8
    if gt is None:
        empty = np.zeros_like(valid, dtype=bool)
        return (empty, empty)
    obj = _binary_object_mask(gt, valid)
    obj_bnd = _boundary_band(obj, radius) & valid
    shd_bnd = _boundary_band(shadow_pos, max(1, radius - 1)) & valid if np.any(shadow_pos) else np.zeros_like(valid, dtype=bool)
    pos = obj_bnd | shd_bnd
    neg_support = obj | shadow_pos | cv2.dilate(pos.astype(np.uint8), _make_disk(radius), iterations=1).astype(bool)
    neg = valid & ~neg_support
    return (pos.astype(bool), neg.astype(bool))

def compute_raw_pair_fields(cache: PairCache, params: Dict[str, float], fast_cfg: Optional[Dict]=None, geom=None) -> Dict[str, np.ndarray]:
    fast_cfg = {} if fast_cfg is None else dict(fast_cfg)
    valid = np.asarray(cache.feature_cache.valid_mask, dtype=bool)
    h, w = cache.image_u8.shape
    cx = w / 2.0
    cy = float(h - 1)
    base01 = np.asarray(cache.feature_cache.feature_maps['base01'], dtype=np.float32)
    core = np.asarray(cache.pred['core'], dtype=np.float32)
    boundary = np.asarray(cache.pred['boundary'], dtype=np.float32)
    shadow = np.asarray(cache.pred['shadow'], dtype=np.float32)
    transformed = cache.pred['transformed']
    coherence = np.asarray(transformed['coherence'], dtype=np.float32)
    bg_sigma = float(params.get('bg_sigma', 4.5))
    local_bg = cv2.GaussianBlur(base01, (0, 0), bg_sigma).astype(np.float32)
    bright_excess = _normalize01(np.clip(base01 - local_bg, 0.0, 1.0), valid)
    shadow_deficit = _normalize01(np.clip(local_bg - base01, 0.0, 1.0), valid)
    obj_boundary_boost = float(params.get('obj_boundary_boost', 0.45))
    obj_seed = core * (0.55 + 0.45 * bright_excess) * (0.6 + 0.4 * coherence)
    obj_seed *= 1.0 + obj_boundary_boost * boundary
    obj_seed = _normalize01(obj_seed, valid)
    shadow_seed = shadow * (0.55 + 0.45 * shadow_deficit) * (0.6 + 0.4 * coherence)
    shadow_seed *= 1.0 + 0.15 * (1.0 - bright_excess)
    shadow_seed = _normalize01(shadow_seed, valid)
    min_dist_base = float(params.get('min_dist_base', 3.0))
    max_dist_base = float(params.get('max_dist_base', 20.0))
    dist_slope_min = float(params.get('dist_slope_min', 0.02))
    dist_slope_max = float(params.get('dist_slope_max', 0.12))
    pair_steps = int(fast_cfg.get('pair_steps', params.get('pair_steps', 9)))
    lateral_radius = int(params.get('pair_lateral_radius', 4))
    ray_search = None
    if geom is not None and search_map_along_ray_cached is not None:
        ray_search = lambda src, direction: search_map_along_ray_cached(src, geom=geom, direction=direction, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, steps=pair_steps, lateral_radius=lateral_radius, weighted=True)
    else:
        ray_search = lambda src, direction: base_v5.search_map_along_ray(src, cx=cx, cy=cy, direction=direction, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, steps=pair_steps, lateral_radius=lateral_radius, weighted=True)
    coupled_shadow_0 = ray_search(shadow_seed, +1)
    dipole_obj_0 = _normalize01(np.sqrt(np.clip(obj_seed * coupled_shadow_0, 0.0, 1.0)), valid)
    coupled_obj_0 = ray_search(dipole_obj_0, -1)
    dipole_shadow_1 = _normalize01(np.clip(shadow_seed * coupled_obj_0, 0.0, 1.0), valid)
    coupled_shadow_1 = ray_search(dipole_shadow_1, +1)
    dipole_obj_1 = _normalize01(np.sqrt(np.clip(obj_seed * coupled_shadow_1, 0.0, 1.0)), valid)
    pair_flux = _normalize01(np.sqrt(np.clip(dipole_obj_1 * dipole_shadow_1, 0.0, 1.0)), valid)
    return {'local_bg': local_bg.astype(np.float32), 'bright_excess': bright_excess.astype(np.float32), 'shadow_deficit': shadow_deficit.astype(np.float32), 'obj_seed': obj_seed.astype(np.float32), 'shadow_seed': shadow_seed.astype(np.float32), 'coupled_shadow_0': _normalize01(coupled_shadow_0, valid), 'dipole_obj_0': dipole_obj_0.astype(np.float32), 'coupled_obj_0': _normalize01(coupled_obj_0, valid), 'dipole_shadow_1': dipole_shadow_1.astype(np.float32), 'coupled_shadow_1': _normalize01(coupled_shadow_1, valid), 'dipole_obj_1': dipole_obj_1.astype(np.float32), 'pair_flux': pair_flux.astype(np.float32)}

def refine_pair_fields(cache: PairCache, raw: Dict[str, np.ndarray], params: Dict[str, float], fast_cfg: Optional[Dict]=None) -> Dict[str, np.ndarray]:
    fast_cfg = {} if fast_cfg is None else dict(fast_cfg)
    valid = np.asarray(cache.feature_cache.valid_mask, dtype=bool)
    h, w = cache.image_u8.shape
    cx = w / 2.0
    cy = float(h - 1)
    min_area = int(params.get('min_area', 22))
    shadow_min_area = int(params.get('shadow_min_area', max(12, int(round(0.8 * min_area)))))
    topk_bars = int(fast_cfg.get('topk_bars', params.get('topk_bars', 36)))
    obj_min_birth = float(params.get('obj_min_birth', 0.08))
    shadow_min_birth = float(params.get('shadow_min_birth', 0.04))
    obj_floor_mult = fast_cfg.get('h0_process_floor_obj', None)
    shd_floor_mult = fast_cfg.get('h0_process_floor_shd', None)
    h0_process_floor_obj = None if obj_floor_mult is None else float(obj_floor_mult) * obj_min_birth
    h0_process_floor_shd = None if shd_floor_mult is None else float(shd_floor_mult) * shadow_min_birth
    fallback_mode = str(fast_cfg.get('fallback_mode', 'topo_saliency'))
    obj_inst, shd_inst, labels, meta, debug = topo_v7.refine_by_persistent_topology(dipole_obj_1=raw['dipole_obj_1'], dipole_shd_1=raw['dipole_shadow_1'], mask=valid, cx=cx, cy=cy, obj_min_birth=obj_min_birth, persistence_mode='mad', persistence_lam=1.0, persistence_keep_mass=float(params.get('persistence_keep_mass', 0.92)), obj_min_persistence=float(params.get('obj_min_persistence', 0.02)), topk_bars=topk_bars, keep_essential=True, eta_reconstruct_obj=0.2, eta_reconstruct_shd=0.25, closing_ksize_obj=3, connectivity=8, min_area=min_area, max_overlap_frac=0.55, use_shape_test=True, max_theta_span_deg=float(params.get('max_theta_span_deg', 40.0)), min_compactness=0.01, max_anisotropy=80.0, require_euler_one=False, use_shadow_persistence=True, angle_bins_inst=180, angle_pad_bins=2, min_dist_base=float(params.get('min_dist_base', 3.0)), max_dist_base=float(params.get('max_dist_base', 20.0)), dist_slope_min=float(params.get('dist_slope_min', 0.02)), dist_slope_max=float(params.get('dist_slope_max', 0.12)), shadow_min_birth=shadow_min_birth, shadow_min_persistence=float(params.get('shadow_min_persistence', 0.015)), shadow_min_area=shadow_min_area, shadow_support_min=float(params.get('shadow_support_min', 0.05)), sigma_theta_deg=7.0, sigma_r=11.0, gamma_min=float(params.get('gamma_min', 0.004)), h0_process_floor_obj=h0_process_floor_obj, h0_process_floor_shd=h0_process_floor_shd, shadow_match_mode=str(fast_cfg.get('shadow_match_mode', 'persistence')), fallback_mode=fallback_mode, fallback_to_v5=False)
    obj_inst = _normalize01(obj_inst, valid)
    shd_inst = _normalize01(shd_inst, valid)
    if (len(meta) == 0 or (float(np.max(obj_inst)) <= 1e-06 and float(np.max(shd_inst)) <= 1e-06)) and fallback_mode == 'topo_saliency':
        obj_inst, obj_meta, obj_debug = topo_v7.build_persistent_saliency_map(raw['dipole_obj_1'], valid, cx=cx, cy=cy, min_birth=obj_min_birth, persistence_mode='mad', persistence_lam=1.0, keep_mass=float(params.get('persistence_keep_mass', 0.92)), min_persistence=float(params.get('obj_min_persistence', 0.02)), topk_bars=topk_bars, keep_essential=True, eta=0.2, connectivity=8, closing_ksize=3, min_area=max(10, min_area // 2), max_area_frac=0.2, use_shape_gate=False, essential_tau_ratio=0.55, blur_sigma=0.6, rescale_quantile=0.995)
        shd_inst, shd_meta, shd_debug = topo_v7.build_persistent_saliency_map(raw['dipole_shadow_1'], valid, cx=cx, cy=cy, min_birth=shadow_min_birth, persistence_mode='mad', persistence_lam=1.0, keep_mass=float(params.get('persistence_keep_mass', 0.92)), min_persistence=float(params.get('shadow_min_persistence', 0.015)), topk_bars=topk_bars, keep_essential=True, eta=0.25, connectivity=8, closing_ksize=3, min_area=max(8, shadow_min_area // 2), max_area_frac=0.2, use_shape_gate=False, essential_tau_ratio=0.55, blur_sigma=0.6, rescale_quantile=0.995)
        obj_inst = _normalize01(obj_inst * (0.6 + 0.4 * raw['coupled_shadow_1']), valid)
        shd_inst = _normalize01(shd_inst * (0.6 + 0.4 * raw['coupled_obj_0']), valid)
        meta = [{'id': 0, 'source': 'topo_saliency_fallback', 'n_obj_regions': int(len(obj_meta)), 'n_shd_regions': int(len(shd_meta))}]
        debug = {'mode': 'topo_saliency_fallback', 'obj_debug': obj_debug, 'shd_debug': shd_debug}
    elif len(meta) == 0 or (float(np.max(obj_inst)) <= 1e-06 and float(np.max(shd_inst)) <= 1e-06):
        if fallback_mode == 'v5_fast':
            obj_inst, shd_inst, labels, meta, thr_f = base_v5.refine_by_instances_from_dipole(dipole_obj_1=raw['dipole_obj_1'], dipole_shd_1=raw['dipole_shadow_1'], mask=valid, cx=cx, cy=cy, seed_quantile=0.85, seed_clip=(0.12, 0.6), closing_ksize=5, min_area=min_area, angle_bins_inst=180, min_dist_base=float(params.get('min_dist_base', 3.0)), max_dist_base=float(params.get('max_dist_base', 20.0)), dist_slope_min=float(params.get('dist_slope_min', 0.02)), dist_slope_max=float(params.get('dist_slope_max', 0.12)), per_bin_q=0.95, support_min=float(params.get('shadow_support_min', 0.05)))
            debug = {'mode': 'v5_fast_fallback', 'fallback_seed_thr': float(thr_f)}
        elif fallback_mode == 'raw_dipole':
            obj_inst = _normalize01(raw['dipole_obj_1'], valid)
            shd_inst = _normalize01(raw['dipole_shadow_1'], valid)
            labels = np.zeros_like(valid, dtype=np.uint16)
            meta = [{'id': 0, 'source': 'raw_dipole_fallback'}]
            debug = {'mode': 'raw_dipole_fallback'}
    obj_edge = _normalize01(_gradient_magnitude(obj_inst), valid)
    shd_edge = _normalize01(_gradient_magnitude(shd_inst), valid)
    pair_boundary = _normalize01((obj_edge + shd_edge) * (0.55 + 0.45 * np.asarray(cache.pred['boundary'], dtype=np.float32)), valid)
    support = _normalize01(np.maximum(obj_inst, shd_inst), valid)
    return {'paired_highlight': obj_inst.astype(np.float32), 'paired_shadow': shd_inst.astype(np.float32), 'pair_boundary': pair_boundary.astype(np.float32), 'obj_edge': obj_edge.astype(np.float32), 'shadow_edge': shd_edge.astype(np.float32), 'support': support.astype(np.float32), 'labels': labels.astype(np.uint16), 'meta': meta, 'debug': debug}

def build_enhanced_original(cache: PairCache, raw: Dict[str, np.ndarray], refined: Dict[str, np.ndarray], params: Dict[str, float]) -> Dict[str, np.ndarray]:
    valid = np.asarray(cache.feature_cache.valid_mask, dtype=bool)
    base01 = np.asarray(cache.feature_cache.feature_maps['base01'], dtype=np.float32)
    boundary = np.asarray(cache.pred['boundary'], dtype=np.float32)
    highlight = np.asarray(refined['paired_highlight'], dtype=np.float32)
    shadow = np.asarray(refined['paired_shadow'], dtype=np.float32)
    pair_boundary = np.asarray(refined['pair_boundary'], dtype=np.float32)
    support = np.asarray(refined['support'], dtype=np.float32)
    bright_excess = np.asarray(raw['bright_excess'], dtype=np.float32)
    shadow_deficit = np.asarray(raw['shadow_deficit'], dtype=np.float32)
    local_bg = np.asarray(raw['local_bg'], dtype=np.float32)
    boundary_mix = float(params.get('boundary_mix', 0.32))
    highlight_mask = _normalize01(highlight * (0.65 + 0.35 * bright_excess) * (1.0 + boundary_mix * boundary), valid)
    shadow_mask = _normalize01(shadow * (0.65 + 0.35 * shadow_deficit), valid)
    support = _normalize01(np.maximum(support, np.maximum(highlight_mask, shadow_mask)), valid)
    bg_flatten_gain = float(params.get('bg_flatten_gain', 0.18))
    highlight_gain = float(params.get('highlight_gain', 0.7))
    highlight_lift = float(params.get('highlight_lift', 0.2))
    shadow_gain = float(params.get('shadow_gain', 0.58))
    shadow_drop = float(params.get('shadow_drop', 0.18))
    edge_gain = float(params.get('edge_gain', 0.22))
    sharp_sigma = float(params.get('sharp_sigma', 1.2))
    detail = base01 - cv2.GaussianBlur(base01, (0, 0), sharp_sigma).astype(np.float32)
    pair_edge = _normalize01(pair_boundary * (0.5 + 0.5 * support), valid)
    enh = local_bg + (1.0 - bg_flatten_gain * (1.0 - support)) * (base01 - local_bg)
    enh += highlight_gain * highlight_mask * bright_excess
    enh += highlight_lift * highlight_mask * (1.0 - enh)
    enh -= shadow_gain * shadow_mask * shadow_deficit
    enh -= shadow_drop * shadow_mask * enh
    enh += edge_gain * pair_edge * detail
    enh = np.clip(enh, 0.0, 1.0).astype(np.float32)
    enh[~valid] = 0.0
    return {'enhanced': enh.astype(np.float32), 'highlight_mask': highlight_mask.astype(np.float32), 'shadow_mask': shadow_mask.astype(np.float32), 'pair_edge': pair_edge.astype(np.float32), 'support': support.astype(np.float32)}

def evaluate_pair_cache(cache: PairCache, params: Dict[str, float], constraint_mode: str='none') -> Dict[str, float]:
    raw = compute_raw_pair_fields(cache, params)
    refined = refine_pair_fields(cache, raw, params)
    enhanced = build_enhanced_original(cache, raw, refined, params)
    boundary_radius = int(params.get('boundary_radius_eval', 5))
    base_metrics = base_v10.compute_binary_modality_metrics(modality01=enhanced['enhanced'], original01=cache.feature_cache.original01, valid_mask=cache.feature_cache.valid_mask, gt_u8=cache.gt_u8, boundary_radius=boundary_radius)
    valid = np.asarray(cache.feature_cache.valid_mask, dtype=bool)
    obj = _binary_object_mask(cache.gt_u8, valid)
    obj_band = _boundary_band(obj, boundary_radius) & valid
    dil = cv2.dilate(obj.astype(np.uint8), _make_disk(boundary_radius), iterations=1) > 0
    farbg = valid & ~dil
    shadow_pos, shadow_neg = _weak_shadow_pseudo_masks(cache, radius=boundary_radius)
    boundary_pos, boundary_neg = _boundary_pseudo_masks(cache, shadow_pos=shadow_pos, radius=boundary_radius)
    delta = np.asarray(enhanced['enhanced'], dtype=np.float32) - np.asarray(cache.feature_cache.original01, dtype=np.float32)
    grad_ori = _gradient_magnitude(cache.feature_cache.original01)
    grad_enh = _gradient_magnitude(enhanced['enhanced'])
    highlight_obj_ratio = _mean_on(refined['paired_highlight'], obj) / max(_mean_on(refined['paired_highlight'], farbg), 1e-06)
    shadow_align = _mean_on(refined['paired_shadow'], shadow_pos) / max(_mean_on(refined['paired_shadow'], shadow_neg), 1e-06)
    boundary_align = _mean_on(refined['pair_boundary'], boundary_pos) / max(_mean_on(refined['pair_boundary'], boundary_neg), 1e-06)
    support_pos = obj | shadow_pos
    pair_clutter = _mean_on(refined['support'], farbg) / max(_mean_on(refined['support'], support_pos), 1e-06)
    background_drift = _mean_on(np.abs(delta), farbg)
    obj_lift = _mean_on(np.clip(delta, 0.0, 1.0), obj)
    shadow_dark = _mean_on(np.clip(-delta, 0.0, 1.0), shadow_pos)
    boundary_sharp_gain = _mean_on(grad_enh, obj_band) - _mean_on(grad_ori, obj_band)
    out = dict(base_metrics)
    out.update({'highlight_obj_ratio': float(highlight_obj_ratio), 'shadow_align_ratio': float(shadow_align), 'boundary_align_ratio': float(boundary_align), 'pair_clutter': float(pair_clutter), 'background_drift': float(background_drift), 'obj_lift': float(obj_lift), 'shadow_dark': float(shadow_dark), 'boundary_sharp_gain': float(boundary_sharp_gain), 'n_instances': float(len(refined['meta']))})
    if constraint_mode in ('weak_shadow', 'hybrid'):
        out['weak_shadow_align'] = float(shadow_align)
    else:
        out['weak_shadow_align'] = 0.0
    if constraint_mode in ('boundary_pseudo', 'hybrid'):
        out['boundary_pseudo_align'] = float(boundary_align)
    else:
        out['boundary_pseudo_align'] = 0.0
    return out

def _score_rows(rows: List[Dict[str, float]], constraint_mode: str) -> float:
    if not rows:
        return -1000000000.0
    cmi = float(np.mean([r['cmi_obj_given_input'] for r in rows]))
    fisher = float(np.mean([r['fisher_obj_bg'] for r in rows]))
    farbg = float(np.mean([r['farbg_to_obj'] for r in rows]))
    highlight_ratio = float(np.mean([r['highlight_obj_ratio'] for r in rows]))
    pair_clutter = float(np.mean([r['pair_clutter'] for r in rows]))
    background_drift = float(np.mean([r['background_drift'] for r in rows]))
    obj_lift = float(np.mean([r['obj_lift'] for r in rows]))
    boundary_sharp_gain = float(np.mean([r['boundary_sharp_gain'] for r in rows]))
    score = 0.08 * cmi + 0.05 * fisher + 0.12 * np.log1p(max(0.0, highlight_ratio)) + 0.22 * obj_lift + 0.12 * max(0.0, boundary_sharp_gain) - 0.2 * background_drift - 0.16 * pair_clutter - 0.08 * farbg
    if constraint_mode in ('weak_shadow', 'hybrid'):
        shadow_align = float(np.mean([r['shadow_align_ratio'] for r in rows]))
        shadow_dark = float(np.mean([r['shadow_dark'] for r in rows]))
        score += 0.1 * np.log1p(max(0.0, shadow_align)) + 0.18 * shadow_dark
    if constraint_mode in ('boundary_pseudo', 'hybrid'):
        boundary_align = float(np.mean([r['boundary_align_ratio'] for r in rows]))
        score += 0.1 * np.log1p(max(0.0, boundary_align))
    return float(score)

def tune_v12(caches: Sequence[PairCache], constraint_mode: str='none', max_candidates: int=12, seed: int=0) -> Dict:
    rng = np.random.default_rng(seed)
    grid = list(itertools.product([0.06, 0.08, 0.1], [0.88, 0.92, 0.96], [18, 26, 34], [34.0, 42.0], [0.05, 0.07], [0.6, 0.78], [0.5, 0.68], [0.14, 0.22], [0.18, 0.28]))
    rng.shuffle(grid)
    grid = grid[:int(max_candidates)]
    best_score = -1000000000.0
    best_rows = None
    best_params = None
    trials = []
    for idx, cand in enumerate(grid, 1):
        params = {'obj_min_birth': float(cand[0]), 'persistence_keep_mass': float(cand[1]), 'min_area': int(cand[2]), 'max_theta_span_deg': float(cand[3]), 'shadow_support_min': float(cand[4]), 'highlight_gain': float(cand[5]), 'highlight_lift': float(0.1 + 0.18 * cand[5]), 'shadow_gain': float(cand[6]), 'shadow_drop': float(0.06 + 0.18 * cand[6]), 'bg_flatten_gain': float(cand[7]), 'edge_gain': float(cand[8]), 'obj_min_persistence': 0.02, 'shadow_min_persistence': 0.015, 'shadow_min_birth': 0.04, 'shadow_min_area': int(max(12, round(0.8 * int(cand[2])))), 'boundary_mix': 0.32, 'obj_boundary_boost': 0.45, 'boundary_radius_eval': 5, 'pair_steps': 9, 'pair_lateral_radius': 4, 'min_dist_base': 3.0, 'max_dist_base': 20.0, 'dist_slope_min': 0.02, 'dist_slope_max': 0.12, 'bg_sigma': 4.5, 'sharp_sigma': 1.2, 'topk_bars': 36, 'gamma_min': 0.004}
        rows = [evaluate_pair_cache(cache, params, constraint_mode=constraint_mode) for cache in caches]
        score = _score_rows(rows, constraint_mode=constraint_mode)
        trial = {'params': params, 'score': float(score), 'mean_cmi': float(np.mean([r['cmi_obj_given_input'] for r in rows])), 'mean_highlight_ratio': float(np.mean([r['highlight_obj_ratio'] for r in rows])), 'mean_shadow_align': float(np.mean([r['shadow_align_ratio'] for r in rows])), 'mean_boundary_align': float(np.mean([r['boundary_align_ratio'] for r in rows])), 'mean_pair_clutter': float(np.mean([r['pair_clutter'] for r in rows])), 'mean_bg_drift': float(np.mean([r['background_drift'] for r in rows])), 'mean_obj_lift': float(np.mean([r['obj_lift'] for r in rows])), 'mean_shadow_dark': float(np.mean([r['shadow_dark'] for r in rows])), 'mean_boundary_sharp_gain': float(np.mean([r['boundary_sharp_gain'] for r in rows]))}
        trials.append(trial)
        print(f'[v12 Tune {idx:02d}/{len(grid)}] score={trial['score']:.4f}, hl/fg={trial['mean_highlight_ratio']:.3f}, shd={trial['mean_shadow_align']:.3f}, clutter={trial['mean_pair_clutter']:.3f}, bg_drift={trial['mean_bg_drift']:.4f}')
        if score > best_score:
            best_score = score
            best_rows = rows
            best_params = params
    return {'constraint_mode': constraint_mode, 'best_score': float(best_score), 'best_params': best_params, 'best_rows': best_rows, 'trials': trials}

def save_generation(output_dir: str, cache: PairCache, raw: Dict[str, np.ndarray], refined: Dict[str, np.ndarray], enhanced: Dict[str, np.ndarray], metrics: Dict[str, float], params: Dict[str, float], constraint_mode: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for sub in ['Stage1', 'Stage2', 'Stage3', 'Metrics']:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)
    image_id = cache.image_id
    cv2.imwrite(os.path.join(output_dir, f'{image_id}_HighlightCandidate.png'), _to_u8(refined['paired_highlight']))
    cv2.imwrite(os.path.join(output_dir, f'{image_id}_ShadowCandidate.png'), _to_u8(refined['paired_shadow']))
    cv2.imwrite(os.path.join(output_dir, f'{image_id}_EnhancedOriginal.png'), _to_u8(enhanced['enhanced']))
    pair_tensor = np.dstack([refined['paired_highlight'], refined['pair_boundary'], refined['paired_shadow']])
    cv2.imwrite(os.path.join(output_dir, f'{image_id}_PairTensor.png'), _to_u8(pair_tensor)[:, :, ::-1])
    cv2.imwrite(os.path.join(output_dir, 'Stage1', f'{image_id}_Original.png'), cache.image_u8)
    if cache.gt_u8 is not None:
        gt_vis = np.zeros((cache.gt_u8.shape[0], cache.gt_u8.shape[1], 3), dtype=np.uint8)
        gt_vis[cache.gt_u8 > 0] = (0, 0, 255)
        cv2.imwrite(os.path.join(output_dir, 'Stage1', f'{image_id}_GT.png'), gt_vis)
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_ObjSeed.png'), _to_u8(raw['obj_seed']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_ShadowSeed.png'), _to_u8(raw['shadow_seed']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_DipoleObj.png'), _to_u8(raw['dipole_obj_1']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_DipoleShadow.png'), _to_u8(raw['dipole_shadow_1']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_PairFlux.png'), _to_u8(raw['pair_flux']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_PairBoundary.png'), _to_u8(refined['pair_boundary']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_SupportMask.png'), _to_u8(enhanced['support']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_HighlightMask.png'), _to_u8(enhanced['highlight_mask']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_ShadowMask.png'), _to_u8(enhanced['shadow_mask']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_PairEdge.png'), _to_u8(enhanced['pair_edge']))
    payload = {'constraint_mode': constraint_mode, 'params': params, 'metrics': metrics, 'instances': refined['meta'], 'debug': refined['debug']}
    with open(os.path.join(output_dir, 'Metrics', f'{image_id}_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

def _build_subset(split_ids: Sequence[str], gt_dir: str, total_count: int, seed: int=0, area_bins: int=4) -> List[str]:
    return base_v10.build_stratified_subset(split_ids, gt_dir=gt_dir, total_count=total_count, seed=seed, area_bins=area_bins)
