from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .caster_modules import v5 as base_v5
from .caster_modules import v7_persistent_saliency as topo_v7
from .caster_modules import v12_causal_pair_topo_enhanced as base_v12
from .caster_modules import v12_fast_inference as fast_v12

DEFAULT_PROFILE = "baseline"
_ORIGINAL_MAKE_FAN_MASK = base_v5.make_fan_mask
_FAN_MASK_CONTEXT = threading.local()
def _contextual_make_fan_mask(img_u8: np.ndarray, thr: int=1) -> np.ndarray:
    forced = getattr(_FAN_MASK_CONTEXT, 'value', None)
    if forced is None:
        return _ORIGINAL_MAKE_FAN_MASK(img_u8, thr=thr)
    forced = np.asarray(forced, dtype=bool)
    if forced.shape != np.asarray(img_u8).shape[:2]:
        raise ValueError(f'forced public fan shape {forced.shape} differs from CASTER input {np.asarray(img_u8).shape[:2]}')
    return forced.copy()


base_v5.make_fan_mask = _contextual_make_fan_mask

@contextmanager
def forced_fan_mask(mask: np.ndarray):
    if getattr(_FAN_MASK_CONTEXT, 'value', None) is not None:
        raise RuntimeError('nested forced_fan_mask contexts are forbidden')
    value = np.asarray(mask)
    if value.ndim != 2 or value.dtype.kind not in 'bfiu':
        raise ValueError('forced public fan must be one binary [H,W] raster')
    if value.size and (not np.logical_or(value == 0, value == 1).all()):
        raise ValueError('forced public fan contains non-binary values')
    _FAN_MASK_CONTEXT.value = value.astype(bool, copy=True)
    try:
        yield
    finally:
        _FAN_MASK_CONTEXT.value = None

def _resize_to_width(img_u8: np.ndarray, work_width: Optional[int]) -> Tuple[np.ndarray, Tuple[int, int]]:
    img = np.asarray(img_u8, dtype=np.uint8)
    h0, w0 = img.shape[:2]
    if work_width is None or int(work_width) <= 0 or int(work_width) == w0:
        return (img, (h0, w0))
    scale = float(work_width) / float(w0)
    h1 = max(1, int(round(h0 * scale)))
    return (cv2.resize(img, (int(work_width), h1), interpolation=cv2.INTER_AREA).astype(np.uint8), (h0, w0))

def _resize_back(img_u8: np.ndarray, original_hw: Tuple[int, int]) -> np.ndarray:
    h0, w0 = original_hw
    if img_u8.shape[:2] == (h0, w0):
        return img_u8
    return cv2.resize(np.asarray(img_u8, dtype=np.uint8), (w0, h0), interpolation=cv2.INTER_LINEAR)

def _to_u8(arr01: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(arr01, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)

def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value

def _soft_persistence_score(value: float, reference: float) -> float:
    value = max(0.0, float(value))
    reference = max(1e-08, float(reference))
    return value / (value + reference)

def _binary_iou(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    intersection = int(np.count_nonzero(left & right))
    union = int(np.count_nonzero(left | right))
    return float(intersection / union) if union else 0.0

def _apply_shadow_candidate_diversity(candidates: List[Tuple[np.ndarray, Dict]], *, nms_iou: float, max_candidates: int) -> Tuple[List[Tuple[np.ndarray, Dict]], List[Dict]]:
    nms_iou = float(nms_iou)
    max_candidates = int(max_candidates)
    if not 0.0 <= nms_iou < 1.0:
        raise ValueError('shadow_candidate_nms_iou must lie in [0,1)')
    if max_candidates <= 0:
        raise ValueError('shadow_candidate_max_per_source must be positive')
    ordered = sorted(candidates, key=lambda item: (-float(item[1]['gamma']), tuple((int(v) for v in item[1]['creator_xy'])), int(item[1]['bar_index'])))
    kept: List[Tuple[np.ndarray, Dict]] = []
    rejected: List[Dict] = []
    for mask, info in ordered:
        overlaps = [_binary_iou(mask, kept_mask) for kept_mask, _ in kept]
        max_iou = max(overlaps, default=0.0)
        candidate_info = {**info, 'candidate_nms_iou_threshold': nms_iou, 'candidate_max_per_source': max_candidates, 'max_iou_with_higher_gamma_kept': max_iou}
        if max_iou > nms_iou:
            rejected.append({**candidate_info, 'accepted': False, 'available': False, 'reason': 'shadow_diversity_nms_iou'})
            continue
        if len(kept) >= max_candidates:
            rejected.append({**candidate_info, 'accepted': False, 'available': False, 'reason': 'shadow_candidate_cap_exceeded'})
            continue
        kept.append((np.asarray(mask, dtype=np.uint8), candidate_info))
    return (kept, rejected)

def _enumerate_persistent_shadow_components(obj_region: np.ndarray, obj_bar: Dict, shd_score: np.ndarray, valid: np.ndarray, polar: Dict, params: Dict, process_floor: Optional[float]) -> Tuple[List[Tuple[np.ndarray, Dict]], List[Dict]]:
    band_mask, band_meta = topo_v7._build_shadow_band_from_region(obj_region, polar, min_dist_base=float(params.get('min_dist_base', 3.0)), max_dist_base=float(params.get('max_dist_base', 20.0)), dist_slope_min=float(params.get('dist_slope_min', 0.02)), dist_slope_max=float(params.get('dist_slope_max', 0.12)), angle_pad_bins=2)
    band_mask = np.asarray(band_mask, dtype=bool) & np.asarray(valid, dtype=bool)
    if not np.any(band_mask):
        return ([], [{'available': False, 'reason': 'empty_shadow_band'}])
    shadow_min_birth = float(params.get('shadow_min_birth', 0.04))
    shadow_min_persistence = float(params.get('shadow_min_persistence', 0.015))
    shadow_support_min = float(params.get('shadow_support_min', 0.05))
    min_area = int(params.get('min_area', 22))
    shadow_min_area = int(params.get('shadow_min_area', max(12, int(round(0.8 * min_area)))))
    gamma_min = float(params.get('gamma_min', 0.004))
    bars, _ = topo_v7.compute_h0_persistence_unionfind(shd_score, band_mask, connectivity=8, essential_death=0.0, min_birth=shadow_min_birth, process_floor=process_floor, return_debug=False)
    if not bars:
        return ([], [{'available': False, 'reason': 'no_shadow_bars'}])
    obj_y, obj_x = (int(v) for v in obj_bar['creator_xy'])
    theta_obj = float(polar['theta'][obj_y, obj_x])
    r_target = float(band_meta['r_band_mean'])
    accepted: List[Tuple[np.ndarray, Dict]] = []
    rejected: List[Dict] = []
    for bar_index, shadow_bar in enumerate(bars):
        persistence = float(shadow_bar['persistence'])
        base = {'available': False, 'bar_index': int(bar_index), 'shadow_birth': float(shadow_bar['birth']), 'shadow_death': float(shadow_bar['death']), 'shadow_persistence': persistence, 'creator_xy': [int(v) for v in shadow_bar['creator_xy']], 'band_meta': _jsonable(band_meta)}
        if persistence < shadow_min_persistence:
            rejected.append({**base, 'reason': 'shadow_persistence_below_threshold'})
            continue
        region, tau = topo_v7.reconstruct_persistent_instance(shd_score, shadow_bar['creator_xy'], shadow_bar['death'], shadow_bar['birth'], mask=band_mask, eta=0.25, connectivity=8, closing_ksize=3, min_tau=shadow_min_birth)
        region = np.asarray(region, dtype=bool)
        area = int(region.sum())
        if area < shadow_min_area:
            rejected.append({**base, 'reason': 'shadow_area_below_threshold', 'shadow_area': area})
            continue
        source_r_max = float(np.max(np.asarray(polar['r'])[np.asarray(obj_region, dtype=bool)]))
        sink_r_min = float(np.min(np.asarray(polar['r'])[region]))
        signed_offset_r = sink_r_min - source_r_max
        if signed_offset_r <= 0.0:
            rejected.append({**base, 'accepted': False, 'available': False, 'reason': 'causal_signed_radial_nonpositive', 'shadow_area': area, 'source_r_max': source_r_max, 'sink_r_min': sink_r_min, 'signed_offset_r': signed_offset_r})
            continue
        sy, sx = (int(v) for v in shadow_bar['creator_xy'])
        theta_s = float(polar['theta'][sy, sx])
        r_s = float(polar['r'][sy, sx])
        dtheta = float(topo_v7._circ_diff_deg(theta_obj, theta_s))
        dr = abs(r_s - r_target)
        sigma_theta = float(params.get('shadow_sigma_theta_deg', 7.0))
        sigma_r = float(params.get('shadow_sigma_r', 11.0))
        if sigma_theta <= 0.0 or sigma_r <= 0.0:
            raise ValueError('shadow spatial sigmas must be positive')
        spatial = float(np.exp(-0.5 * (dtheta / sigma_theta) ** 2 - 0.5 * (dr / sigma_r) ** 2))
        support = float(np.median(shd_score[region])) if area else 0.0
        gamma = float(persistence * support * spatial)
        info = {**base, 'accepted': True, 'available': True, 'reason': 'persistent_shadow_matched', 'shadow_support': support, 'gamma': gamma, 'tau': float(tau), 'shadow_area': area, 'spatial': spatial, 'dtheta': dtheta, 'dr': dr, 'source_r_max': source_r_max, 'sink_r_min': sink_r_min, 'signed_offset_r': signed_offset_r, 'sigma_theta_deg': sigma_theta, 'sigma_r': sigma_r}
        if support < shadow_support_min:
            rejected.append({**info, 'accepted': False, 'available': False, 'reason': 'shadow_support_below_threshold'})
        elif gamma < gamma_min:
            rejected.append({**info, 'accepted': False, 'available': False, 'reason': 'gamma_below_threshold'})
        else:
            accepted.append((region.astype(np.uint8), info))
    accepted, diversity_rejected = _apply_shadow_candidate_diversity(accepted, nms_iou=float(params.get('shadow_candidate_nms_iou', 0.6)), max_candidates=int(params.get('shadow_candidate_max_per_source', 8)))
    rejected.extend(diversity_rejected)
    return (accepted, rejected)

def _recover_shadow_candidates(payload: Dict, params: Dict, profile: str) -> Tuple[List[np.ndarray], List[Dict]]:
    raw = payload.get('raw', {})
    refined = payload.get('refined', {})
    labels = np.asarray(refined.get('labels', []), dtype=np.uint16)
    valid = np.asarray(payload.get('fan_mask', []), dtype=bool)
    if labels.ndim != 2 or valid.shape != labels.shape:
        return ([], [])
    h, w = labels.shape
    polar = topo_v7._prepare_polar_cache(valid, cx=w / 2.0, cy=float(h - 1), angle_bins_inst=180)
    cfg = {} if profile == 'baseline' else fast_v12.resolve_fast_cfg({'profile': profile})
    mode = str(cfg.get('shadow_match_mode', 'persistence')).lower()
    shadow_min_birth = float(params.get('shadow_min_birth', 0.04))
    floor_mult = cfg.get('h0_process_floor_shd', None)
    process_floor = None if floor_mult is None else float(floor_mult) * shadow_min_birth
    shd_score = np.asarray(raw.get('dipole_shadow_1', []), dtype=np.float32)
    if shd_score.shape != labels.shape:
        return ([], [])
    shadows: List[np.ndarray] = []
    records: List[Dict] = []
    meta_by_id = {int(item['id']): item for item in refined.get('meta', []) if isinstance(item, dict) and 'id' in item}
    for candidate_id in [int(v) for v in np.unique(labels) if int(v) > 0]:
        item = meta_by_id.get(candidate_id, {})
        required = ('creator_xy', 'birth', 'death', 'persistence')
        if not all((key in item for key in required)):
            records.append({'k': candidate_id, 'available': False, 'reason': 'fallback_metadata_is_not_recoverable'})
            continue
        region = labels == candidate_id
        bar = {'creator_xy': tuple((int(v) for v in item['creator_xy'])), 'birth': float(item['birth']), 'death': float(item['death']), 'persistence': float(item['persistence']), 'essential': bool(item.get('essential', False))}
        if mode != 'persistence':
            records.append({'edge_id': f'k{candidate_id}:rejected:matcher', 'k': candidate_id, 'available': False, 'matcher': mode, 'reason': 'non_persistence_matcher_is_not_component_exportable'})
            continue
        accepted, rejected = _enumerate_persistent_shadow_components(region, bar, shd_score, valid, polar, params, process_floor)
        for ell, (shadow, info) in enumerate(accepted, 1):
            record = {'edge_id': f'k{candidate_id}:ell{ell}', 'k': candidate_id, 'ell': int(ell), 'available': True, 'matcher': mode, 'shadow_support': float(info['shadow_support']), 'shadow_persistence': float(info['shadow_persistence']), 'gamma': float(info['gamma']), 'reason': 'persistent_shadow_matched', 'details': _jsonable(info), 's_mask_index': len(shadows)}
            shadows.append(np.asarray(shadow, dtype=np.uint8))
            records.append(record)
        for rejection_index, info in enumerate(rejected, 1):
            records.append({'edge_id': f'k{candidate_id}:rejected:{rejection_index}', 'k': candidate_id, 'available': False, 'matcher': mode, 'reason': str(info.get('reason', 'component_candidate_rejected')), 'details': _jsonable(info)})
        if not accepted and (not rejected):
            records.append({'edge_id': f'k{candidate_id}:rejected:none', 'k': candidate_id, 'available': False, 'matcher': mode, 'reason': 'no_component_candidates'})
    return (shadows, records)

def _generate_baseline(img_u8: np.ndarray, image_id: str, params: Dict, v10_bundle: Dict, work_width: int, save_debug: bool):
    timing: Dict[str, float] = {}
    img_work, original_hw = _resize_to_width(img_u8, work_width)
    t0 = time.perf_counter()
    t = time.perf_counter()
    cache = base_v12.build_pair_cache(image_id, img_work, None, v10_bundle=v10_bundle)
    timing['v10_baseline'] = time.perf_counter() - t
    t = time.perf_counter()
    raw = base_v12.compute_raw_pair_fields(cache, params)
    timing['raw_pair_fields'] = time.perf_counter() - t
    t = time.perf_counter()
    refined = base_v12.refine_pair_fields(cache, raw, params)
    timing['refine_pair_fields'] = time.perf_counter() - t
    t = time.perf_counter()
    enhanced = base_v12.build_enhanced_original(cache, raw, refined, params)
    out_work = _to_u8(enhanced['enhanced'])
    timing['build_enhanced'] = time.perf_counter() - t
    out = _resize_back(out_work, original_hw)
    timing['elapsed_total'] = time.perf_counter() - t0
    debug = {'raw': raw, 'refined': refined, 'enhanced': enhanced, 'fan_mask': np.asarray(cache.feature_cache.valid_mask, dtype=bool)} if save_debug else {}
    return (out, timing, debug)

def _generate_fast(img_u8: np.ndarray, image_id: str, params: Dict, v10_bundle: Dict, work_width: int, save_debug: bool, profile: str):
    cfg = fast_v12.resolve_fast_cfg({'profile': profile, 'work_width': int(work_width), 'image_id': image_id})
    t0 = time.perf_counter()
    if save_debug:
        out, info = fast_v12.enhance_v12_fast(img_u8, params, v10_bundle, fast_cfg=cfg, return_debug=True, return_timing=True)
    else:
        out, info = fast_v12.enhance_v12_fast(img_u8, params, v10_bundle, fast_cfg=cfg, return_timing=True)
    timing = dict(info.get('timing', {}))
    timing['elapsed_total'] = time.perf_counter() - t0
    if save_debug:
        img_work, _ = _resize_to_width(img_u8, work_width)
        info['fan_mask'] = np.asarray(base_v5.make_fan_mask(img_work, thr=1), dtype=bool)
    return (out, timing, info if save_debug else {})

def generate_one(img_u8: np.ndarray, image_id: str, params: Dict, v10_bundle: Dict, work_width: int, save_debug: bool, profile: str=DEFAULT_PROFILE):
    if profile == 'baseline':
        return _generate_baseline(img_u8, image_id, params, v10_bundle, work_width, save_debug)
    return _generate_fast(img_u8, image_id, params, v10_bundle, work_width, save_debug, profile)

def load_parameters(v12_path: str | Path, v10_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    v12_file = Path(v12_path)
    v10_file = Path(v10_path)
    if not v12_file.is_file():
        raise FileNotFoundError(f"required formal CASTER parameters are missing: {v12_file}")
    if not v10_file.is_file():
        raise FileNotFoundError(f"required formal CASTER parameters are missing: {v10_file}")
    runtime_bundle = json.loads(v12_file.read_text(encoding="utf-8"))
    external_v10 = json.loads(v10_file.read_text(encoding="utf-8"))
    params, embedded_v10, _ = base_v12._extract_runtime_params(runtime_bundle)
    if embedded_v10 and embedded_v10 != external_v10:
        raise ValueError("v12 embedded v10 parameters differ from the formal v10 file")
    v10_bundle = external_v10 or embedded_v10
    if not isinstance(params, dict) or not isinstance(v10_bundle, dict) or not v10_bundle:
        raise ValueError("CASTER parameter files do not contain a complete runtime bundle")
    return params, v10_bundle


def intermediates_from_debug(payload: Dict, params: Dict, profile: str) -> dict[str, Any]:
    raw = payload["raw"]
    refined = payload["refined"]
    labels = np.asarray(refined["labels"], dtype=np.uint16)
    candidate_ids = np.asarray(
        [int(value) for value in np.unique(labels) if int(value) > 0], dtype=np.int32
    )
    source_masks = (
        np.stack([(labels == int(value)).astype(np.uint8) for value in candidate_ids])
        if candidate_ids.size
        else np.zeros((0,) + labels.shape, dtype=np.uint8)
    )
    shadows, records = _recover_shadow_candidates(payload, params, profile)
    sink_masks = (
        np.stack(shadows).astype(np.uint8)
        if shadows
        else np.zeros((0,) + labels.shape, dtype=np.uint8)
    )
    available = [record for record in records if bool(record.get("available", False))]
    debug = refined.get("debug", {}) if isinstance(refined.get("debug"), dict) else {}
    persistence_reference = float(
        debug.get("persistence_threshold", params.get("obj_min_persistence", 0.020))
    )
    meta_by_id = {
        int(item["id"]): item
        for item in refined.get("meta", [])
        if isinstance(item, dict) and "id" in item
    }
    persistence = np.asarray(
        [float(meta_by_id.get(int(key), {}).get("persistence", np.nan)) for key in candidate_ids],
        dtype=np.float32,
    )
    source_scores = np.asarray(
        [
            _soft_persistence_score(value, persistence_reference)
            if np.isfinite(value)
            else 0.0
            for value in persistence
        ],
        dtype=np.float32,
    )
    shadow_persistence = np.asarray(
        [float(record["shadow_persistence"]) for record in available], dtype=np.float32
    )
    sink_scores = np.asarray(
        [
            _soft_persistence_score(value, float(params.get("shadow_min_persistence", 0.015)))
            for value in shadow_persistence
        ],
        dtype=np.float32,
    )
    height, width = labels.shape
    return {
        "D_o_1": np.asarray(raw["dipole_obj_1"], dtype=np.float32),
        "D_s_1": np.asarray(raw["dipole_shadow_1"], dtype=np.float32),
        "C_labels": labels,
        "C_masks": source_masks,
        "S_masks": sink_masks,
        "candidate_ids": candidate_ids,
        "pair_k_ids": np.asarray([int(record["k"]) for record in available], dtype=np.int32),
        "pair_l_ids": np.asarray([int(record["ell"]) for record in available], dtype=np.int32),
        "persistence_k": persistence,
        "shadow_persistence_kl": shadow_persistence,
        "pi_k": source_scores,
        "rho_kl": sink_scores,
        "gamma_kl": np.asarray([float(record["gamma"]) for record in available], dtype=np.float32),
        "M_plus": np.asarray(refined["paired_highlight"], dtype=np.float32),
        "M_minus": np.asarray(refined["paired_shadow"], dtype=np.float32),
        "M_boundary": np.asarray(refined["pair_boundary"], dtype=np.float32),
        "fan_mask": np.asarray(payload["fan_mask"], dtype=np.uint8),
        "sonar_origin_xy": np.asarray([width / 2.0, float(height - 1)], dtype=np.float32),
        "relation_valid": bool(available),
        "candidate_records": [meta_by_id.get(int(key), {}) for key in candidate_ids],
        "shadow_pair_records": available,
    }


def generate_intermediates(
    gray: np.ndarray,
    fan_mask: np.ndarray,
    image_id: str,
    params: Dict,
    v10_bundle: Dict,
    *,
    profile: str = DEFAULT_PROFILE,
) -> tuple[np.ndarray, dict[str, Any]]:
    image = np.asarray(gray, dtype=np.uint8)
    fan = np.asarray(fan_mask, dtype=bool)
    if image.ndim != 2 or fan.shape != image.shape or not fan.any():
        raise ValueError("CASTER input and public fan must be aligned non-empty 2-D arrays")
    caster_input = image.copy()
    caster_input[~fan] = 0
    with forced_fan_mask(fan):
        enhanced, _, debug = generate_one(
            caster_input,
            str(image_id),
            params,
            v10_bundle,
            int(image.shape[1]),
            True,
            str(profile),
        )
    if not np.array_equal(np.asarray(debug.get("fan_mask"), dtype=bool), fan):
        raise ValueError("CASTER changed the supplied public fan")
    return enhanced, intermediates_from_debug(debug, params, str(profile))


__all__ = [
    "DEFAULT_PROFILE",
    "forced_fan_mask",
    "generate_intermediates",
    "generate_one",
    "intermediates_from_debug",
    "load_parameters",
]
