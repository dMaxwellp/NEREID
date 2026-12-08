from contextlib import contextmanager
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from . import v12_causal_pair_topo_enhanced as base_v12
from . import v10_probabilistic_causal_modality as base_v10
from .fast_runtime_cache import get_geometry_cache
FAST_SAFE = {'profile': 'safe', 'evidence_only': True, 'need_shadow_copula': False, 'minimal_v10': True, 'use_geometry_cache': True, 'h0_process_floor_obj': None, 'h0_process_floor_shd': None, 'shadow_match_mode': 'persistence', 'fallback_mode': 'topo_saliency', 'n_thresh': 24, 'pair_steps': 9, 'topk_bars': 36, 'denoise_mode': 'nlm'}
FAST_BALANCED = {'profile': 'balanced', 'evidence_only': True, 'need_shadow_copula': False, 'minimal_v10': True, 'use_geometry_cache': True, 'h0_process_floor_obj': 0.75, 'h0_process_floor_shd': 0.75, 'shadow_match_mode': 'band_quantile', 'fallback_mode': 'v5_fast', 'n_thresh': 12, 'pair_steps': 5, 'topk_bars': 18, 'denoise_mode': 'nlm'}
FAST_TURBO = {'profile': 'turbo', 'evidence_only': True, 'need_shadow_copula': False, 'minimal_v10': True, 'use_geometry_cache': True, 'h0_process_floor_obj': 1.0, 'h0_process_floor_shd': 1.0, 'shadow_match_mode': 'band_quantile', 'fallback_mode': 'raw_dipole', 'n_thresh': 8, 'pair_steps': 5, 'topk_bars': 12, 'denoise_mode': 'median3'}

@contextmanager
def timed(timing: Dict[str, float], key: str):
    import time
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timing[key] = timing.get(key, 0.0) + (time.perf_counter() - t0)

def resolve_fast_cfg(fast_cfg: Optional[Dict]=None) -> Dict:
    fast_cfg = {} if fast_cfg is None else dict(fast_cfg)
    profile = str(fast_cfg.get('profile', 'balanced')).lower()
    if profile == 'baseline':
        cfg = {'profile': 'baseline'}
    elif profile == 'safe':
        cfg = dict(FAST_SAFE)
    elif profile == 'turbo':
        cfg = dict(FAST_TURBO)
    else:
        cfg = dict(FAST_BALANCED)
    cfg.update(fast_cfg)
    return cfg

def _resize_to_width(img_u8: np.ndarray, work_width: Optional[int]) -> Tuple[np.ndarray, Tuple[int, int]]:
    img = np.asarray(img_u8, dtype=np.uint8)
    h0, w0 = img.shape[:2]
    if work_width is None or int(work_width) <= 0 or int(work_width) == w0:
        return (img, (h0, w0))
    scale = float(work_width) / float(w0)
    h1 = max(1, int(round(h0 * scale)))
    resized = cv2.resize(img, (int(work_width), h1), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.uint8), (h0, w0))

def _resize_back(img_u8: np.ndarray, original_hw: Tuple[int, int]) -> np.ndarray:
    h0, w0 = original_hw
    if img_u8.shape[:2] == (h0, w0):
        return img_u8
    return cv2.resize(np.asarray(img_u8, dtype=np.uint8), (w0, h0), interpolation=cv2.INTER_LINEAR)

def enhance_v12_fast(img_u8: np.ndarray, v12_params: Dict, v10_bundle: Dict, fast_cfg: Optional[Dict]=None, return_debug: bool=False, return_timing: bool=False):
    cfg = resolve_fast_cfg(fast_cfg)
    timing: Dict[str, float] = {}
    img_work, original_hw = _resize_to_width(np.asarray(img_u8, dtype=np.uint8), cfg.get('work_width', None))
    h, w = img_work.shape[:2]
    cx = w / 2.0
    cy = float(h - 1)
    geom = get_geometry_cache(h, w, cx, cy) if bool(cfg.get('use_geometry_cache', True)) else None
    with timed(timing, 'v10_fast'):
        pred, _, feature_cache = base_v10.generate_for_image_fast(img_u8=img_work, image_id=str(cfg.get('image_id', 'inference')), model_bundle=v10_bundle, gt_u8=None, fast_cfg=cfg, geom=geom)
    cache = base_v12.PairCache(image_id=str(cfg.get('image_id', 'inference')), image_u8=img_work, gt_u8=None, feature_cache=feature_cache, pred=pred)
    with timed(timing, 'raw_pair_fields'):
        raw = base_v12.compute_raw_pair_fields(cache, v12_params, fast_cfg=cfg, geom=geom)
    with timed(timing, 'refine_pair_fields'):
        refined = base_v12.refine_pair_fields(cache, raw, v12_params, fast_cfg=cfg)
    with timed(timing, 'build_enhanced'):
        enhanced = base_v12.build_enhanced_original(cache, raw, refined, v12_params)
        out_work = np.clip(enhanced['enhanced'] * 255.0, 0, 255).astype(np.uint8)
    with timed(timing, 'resize_back'):
        out = _resize_back(out_work, original_hw)
    if return_debug or return_timing:
        info = {}
        if return_timing:
            info['timing'] = timing
        if return_debug:
            info.update({'raw': raw, 'refined': refined, 'enhanced': enhanced, 'fast_cfg': cfg})
        return (out, info)
    return out
