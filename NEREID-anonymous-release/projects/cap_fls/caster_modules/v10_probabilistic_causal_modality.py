import itertools
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from . import v9_causal_topology_modality as base_v9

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

def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))

def _suppress_confidence(prob: np.ndarray, tau: float=0.0, gamma: float=2.0, mask: Optional[np.ndarray]=None) -> np.ndarray:
    prob = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0)
    tau = float(np.clip(tau, 0.0, 0.95))
    gamma = float(max(0.5, gamma))
    if tau <= 1e-06:
        out = prob.copy()
    else:
        out = np.clip((prob - tau) / max(1e-06, 1.0 - tau), 0.0, 1.0)
    out = np.power(out, gamma).astype(np.float32)
    if mask is not None:
        out[~np.asarray(mask, dtype=bool)] = 0.0
    return out

def _to_u8(arr01: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(arr01, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)

def _quantize01(arr01: np.ndarray, bins: int) -> np.ndarray:
    arr = np.clip(np.asarray(arr01, dtype=np.float32), 0.0, 1.0)
    return np.clip(np.floor(arr * bins), 0, bins - 1).astype(np.int32)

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
                if p <= 0:
                    continue
                denom = float(p_yi[yy, ii] * p_mi[mm, ii])
                numer = float(p * p_i[ii])
                if denom > 0 and numer > 0:
                    out += p * np.log2(numer / denom)
    return float(out)

def _fisher_ratio(values: np.ndarray, label_binary: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    label_binary = np.asarray(label_binary, dtype=bool).ravel()
    pos = values[label_binary]
    neg = values[~label_binary]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    return float((pos.mean() - neg.mean()) ** 2 / (pos.var() + neg.var() + 1e-09))

def _make_disk(radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

def _binary_object_mask(gt_u8: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    return (np.asarray(gt_u8, dtype=np.uint8) > 0) & np.asarray(valid_mask, dtype=bool)

def _boundary_band(obj_mask: np.ndarray, radius: int) -> np.ndarray:
    obj = np.asarray(obj_mask, dtype=np.uint8)
    k = _make_disk(radius)
    dil = cv2.dilate(obj, k, iterations=1) > 0
    er = cv2.erode(obj, k, iterations=1) > 0
    return dil & ~er

def _structure_tensor_coherence(img01: np.ndarray, sigma_tensor: float=3.0) -> np.ndarray:
    img = np.asarray(img01, dtype=np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    j11 = cv2.GaussianBlur(gx * gx, (0, 0), sigma_tensor)
    j22 = cv2.GaussianBlur(gy * gy, (0, 0), sigma_tensor)
    j12 = cv2.GaussianBlur(gx * gy, (0, 0), sigma_tensor)
    tmp = np.sqrt(np.maximum((j11 - j22) ** 2 + 4.0 * j12 * j12, 0.0))
    l1 = 0.5 * (j11 + j22 + tmp)
    l2 = 0.5 * (j11 + j22 - tmp)
    coh = (l1 - l2) / (l1 + l2 + 1e-06)
    return np.clip(coh, 0.0, 1.0).astype(np.float32)

def _gradient_magnitude(img01: np.ndarray) -> np.ndarray:
    img = np.asarray(img01, dtype=np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return mag.astype(np.float32)

def _laplace_abs(img01: np.ndarray) -> np.ndarray:
    img = np.asarray(img01, dtype=np.float32)
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    return np.abs(lap).astype(np.float32)

@dataclass
class FeatureCache:
    image_id: str
    original01: np.ndarray
    valid_mask: np.ndarray
    gt_u8: Optional[np.ndarray]
    feature_maps: Dict[str, np.ndarray]

def extract_evidence_maps(img_u8: np.ndarray, nlm_h: int=20, n_thresh: int=24) -> Dict[str, np.ndarray]:
    gray_u8, rgb_u8, debug = base_v9.build_dense_causal_modality(img_u8=img_u8, nlm_h=nlm_h, n_thresh=n_thresh, save_debug=True)
    del gray_u8, rgb_u8
    valid = np.asarray(debug['mask'] > 0, dtype=bool)
    base01 = np.asarray(debug['base01'], dtype=np.float32)
    highlight = np.asarray(debug['po_obj'], dtype=np.float32)
    shadow = np.asarray(debug['shadow_deficit'], dtype=np.float32)
    flux_raw = np.asarray(debug['flux_raw'], dtype=np.float32)
    topo = np.asarray(debug['topology_weight'], dtype=np.float32)
    causal_flux = np.asarray(debug['causal_flux'], dtype=np.float32)
    coherence = _normalize01(_structure_tensor_coherence(base01), valid)
    grad_mag = _normalize01(_gradient_magnitude(base01), valid)
    lap_abs = _normalize01(_laplace_abs(base01), valid)
    shadow_ahead = _normalize01(debug['flux_raw'] * debug['po_obj'], valid)
    return {'base01': base01.astype(np.float32), 'highlight': _normalize01(highlight, valid), 'shadow': _normalize01(shadow, valid), 'flux_raw': _normalize01(flux_raw, valid), 'topology': _normalize01(topo, valid), 'causal_flux': _normalize01(causal_flux, valid), 'coherence': coherence.astype(np.float32), 'grad_mag': grad_mag.astype(np.float32), 'lap_abs': lap_abs.astype(np.float32), 'shadow_ahead': _normalize01(shadow_ahead, valid), 'valid': valid.astype(bool)}

def extract_evidence_maps_fast(img_u8: np.ndarray, nlm_h: int=20, n_thresh: int=24, fast_cfg: Optional[Dict]=None, geom=None) -> Dict[str, np.ndarray]:
    fast_cfg = {} if fast_cfg is None else dict(fast_cfg)
    evidence = base_v9.extract_dense_evidence_for_v10(img_u8=img_u8, nlm_h=nlm_h, n_thresh=int(fast_cfg.get('n_thresh', n_thresh)), meters_per_pixel=fast_cfg.get('meters_per_pixel', None), need_shadow_copula=bool(fast_cfg.get('need_shadow_copula', False)), need_preview=False, cache=geom, topo_threshold=float(fast_cfg.get('topo_threshold', 0.65)), denoise_mode=str(fast_cfg.get('denoise_mode', 'nlm')), tau_estimator=str(fast_cfg.get('tau_estimator', 'kendall')), max_fit_points=int(fast_cfg.get('max_fit_points', 512)))
    valid = np.asarray(evidence['valid'], dtype=bool)
    base01 = np.asarray(evidence['base01'], dtype=np.float32)
    highlight = np.asarray(evidence['highlight'], dtype=np.float32)
    shadow = np.asarray(evidence['shadow'], dtype=np.float32)
    flux_raw = np.asarray(evidence['flux_raw'], dtype=np.float32)
    topo = np.asarray(evidence['topology'], dtype=np.float32)
    causal_flux = np.asarray(evidence['causal_flux'], dtype=np.float32)
    coherence = _normalize01(_structure_tensor_coherence(base01), valid)
    grad_mag = _normalize01(_gradient_magnitude(base01), valid)
    lap_abs = _normalize01(_laplace_abs(base01), valid)
    shadow_ahead = _normalize01(flux_raw * highlight, valid)
    return {'base01': base01.astype(np.float32), 'highlight': _normalize01(highlight, valid), 'shadow': _normalize01(shadow, valid), 'flux_raw': _normalize01(flux_raw, valid), 'topology': _normalize01(topo, valid), 'causal_flux': _normalize01(causal_flux, valid), 'coherence': coherence.astype(np.float32), 'grad_mag': grad_mag.astype(np.float32), 'lap_abs': lap_abs.astype(np.float32), 'shadow_ahead': shadow_ahead.astype(np.float32), 'valid': valid.astype(bool)}

def transform_feature_maps(feature_maps: Dict[str, np.ndarray], params: Dict[str, float]) -> Dict[str, np.ndarray]:
    valid = np.asarray(feature_maps['valid'], dtype=bool)
    anchor_gamma = float(params.get('anchor_gamma', 1.0))
    flux_gamma = float(params.get('flux_gamma', 1.0))
    shadow_gamma = float(params.get('shadow_gamma', 1.0))
    highlight = np.power(np.clip(feature_maps['highlight'], 0.0, 1.0), anchor_gamma).astype(np.float32)
    flux = np.power(np.clip(feature_maps['causal_flux'], 0.0, 1.0), flux_gamma).astype(np.float32)
    shadow = np.power(np.clip(feature_maps['shadow'], 0.0, 1.0), shadow_gamma).astype(np.float32)
    topo = np.clip(feature_maps['topology'], 0.0, 1.0).astype(np.float32)
    coherence = np.clip(feature_maps['coherence'], 0.0, 1.0).astype(np.float32)
    grad = np.clip(feature_maps['grad_mag'], 0.0, 1.0).astype(np.float32)
    lap = np.clip(feature_maps['lap_abs'], 0.0, 1.0).astype(np.float32)
    flux_raw = np.clip(feature_maps['flux_raw'], 0.0, 1.0).astype(np.float32)
    shadow_ahead = np.clip(feature_maps['shadow_ahead'], 0.0, 1.0).astype(np.float32)
    out = {'highlight': highlight, 'flux': flux, 'shadow': shadow, 'topology': topo, 'coherence': coherence, 'grad': grad, 'lap': lap, 'flux_raw': flux_raw, 'shadow_ahead': shadow_ahead, 'pair_hf': np.sqrt(np.clip(highlight * flux, 0.0, 1.0)).astype(np.float32), 'pair_hs': np.sqrt(np.clip(highlight * shadow, 0.0, 1.0)).astype(np.float32), 'pair_fc': np.sqrt(np.clip(flux * coherence, 0.0, 1.0)).astype(np.float32), 'pair_ht': np.sqrt(np.clip(highlight * topo, 0.0, 1.0)).astype(np.float32), 'valid': valid}
    return out

def make_core_feature_stack(transformed: Dict[str, np.ndarray]) -> np.ndarray:
    feats = [transformed['highlight'], transformed['flux'], transformed['shadow'], transformed['topology'], transformed['coherence'], transformed['grad'], transformed['pair_hf'], transformed['pair_hs'], transformed['pair_fc'], transformed['pair_ht']]
    return np.stack(feats, axis=-1).astype(np.float32)

def make_boundary_feature_stack(transformed: Dict[str, np.ndarray]) -> np.ndarray:
    feats = [transformed['grad'], transformed['lap'], transformed['highlight'], transformed['flux'], transformed['coherence'], transformed['topology'], transformed['pair_hf'], transformed['pair_fc']]
    return np.stack(feats, axis=-1).astype(np.float32)

def build_feature_cache(image_id: str, img_u8: np.ndarray, gt_u8: Optional[np.ndarray], nlm_h: int=20, n_thresh: int=24) -> FeatureCache:
    fmap = extract_evidence_maps(img_u8, nlm_h=nlm_h, n_thresh=n_thresh)
    return FeatureCache(image_id=image_id, original01=np.asarray(img_u8, dtype=np.float32) / 255.0, valid_mask=np.asarray(fmap['valid'], dtype=bool), gt_u8=None if gt_u8 is None else np.asarray(gt_u8, dtype=np.uint8), feature_maps=fmap)

def build_feature_cache_fast(image_id: str, img_u8: np.ndarray, gt_u8: Optional[np.ndarray], nlm_h: int=20, n_thresh: int=24, fast_cfg: Optional[Dict]=None, geom=None) -> FeatureCache:
    fmap = extract_evidence_maps_fast(img_u8, nlm_h=nlm_h, n_thresh=n_thresh, fast_cfg=fast_cfg, geom=geom)
    return FeatureCache(image_id=image_id, original01=np.asarray(img_u8, dtype=np.float32) / 255.0, valid_mask=np.asarray(fmap['valid'], dtype=bool), gt_u8=None if gt_u8 is None else np.asarray(gt_u8, dtype=np.uint8), feature_maps=fmap)

def _sample_indices(mask: np.ndarray, max_count: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool).ravel())
    if idx.size <= max_count:
        return idx
    return rng.choice(idx, size=max_count, replace=False)

def _gather_rows(feature_stack: np.ndarray, flat_idx: np.ndarray) -> np.ndarray:
    h, w, c = feature_stack.shape
    return feature_stack.reshape(h * w, c)[flat_idx]

def _standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.maximum(std, 1e-06)
    return (mean.astype(np.float32), std.astype(np.float32))

def _standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean[None, :]) / std[None, :]).astype(np.float32)

def fit_weighted_logistic_regression(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, reg_lambda: float=0.001, lr: float=0.15, n_iter: int=350) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).ravel()
    sw = np.asarray(sample_weight, dtype=np.float32).ravel()
    sw = sw / np.maximum(np.sum(sw), 1e-06)
    Xb = np.concatenate([np.ones((X.shape[0], 1), dtype=np.float32), X], axis=1)
    w = np.zeros((Xb.shape[1],), dtype=np.float32)
    for _ in range(int(n_iter)):
        logits = Xb @ w
        probs = _sigmoid(logits)
        err = (probs - y) * sw
        grad = Xb.T @ err
        grad[1:] += float(reg_lambda) * w[1:]
        w -= float(lr) * grad
    return w.astype(np.float32)

def apply_calibrator(feature_stack: np.ndarray, mean: np.ndarray, std: np.ndarray, weights: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    h, w, c = feature_stack.shape
    X = feature_stack.reshape(h * w, c)
    Xs = _standardize_apply(X, mean, std)
    Xb = np.concatenate([np.ones((Xs.shape[0], 1), dtype=np.float32), Xs], axis=1)
    prob = _sigmoid(Xb @ weights).reshape(h, w).astype(np.float32)
    prob[~np.asarray(valid_mask, dtype=bool)] = 0.0
    return prob

def compute_binary_modality_metrics(modality01: np.ndarray, original01: np.ndarray, valid_mask: np.ndarray, gt_u8: np.ndarray, boundary_radius: int) -> Dict[str, float]:
    valid = np.asarray(valid_mask, dtype=bool)
    obj = _binary_object_mask(gt_u8, valid)
    band = _boundary_band(obj, boundary_radius) & valid
    dil = cv2.dilate(obj.astype(np.uint8), _make_disk(boundary_radius), iterations=1) > 0
    farbg = valid & ~dil
    mod = np.asarray(modality01, dtype=np.float32)
    ori = np.asarray(original01, dtype=np.float32)
    qm = _quantize01(mod[valid], 16)
    qi = _quantize01(ori[valid], 16)
    y = obj[valid].astype(np.uint8)
    mean_obj = float(mod[obj].mean()) if np.any(obj) else 0.0
    mean_far = float(mod[farbg].mean()) if np.any(farbg) else 0.0
    mean_band = float(mod[band].mean()) if np.any(band) else 0.0
    return {'mi_obj': _mutual_info_discrete(qm, y, 16, 2), 'cmi_obj_given_input': _conditional_mutual_info_discrete(y, qm, qi, 16, 16, 2), 'mi_redundancy_input': _mutual_info_discrete(qm, qi, 16, 16), 'fisher_obj_bg': _fisher_ratio(mod[valid], y), 'mean_obj': mean_obj, 'mean_band': mean_band, 'mean_farbg': mean_far, 'farbg_to_obj': float(mean_far / max(mean_obj, 1e-06)), 'boundary_focus': float(mean_band / max(mean_far, 1e-06)) if np.any(band) else 0.0}

def _compute_boundary_target_stats(boundary_prob: np.ndarray, gt_u8: np.ndarray, valid_mask: np.ndarray, boundary_radius: int) -> Dict[str, float]:
    valid = np.asarray(valid_mask, dtype=bool)
    obj = _binary_object_mask(gt_u8, valid)
    band = _boundary_band(obj, boundary_radius) & valid
    dil = cv2.dilate(obj.astype(np.uint8), _make_disk(boundary_radius), iterations=1) > 0
    farbg = valid & ~dil
    bp = np.asarray(boundary_prob, dtype=np.float32)
    mean_band = float(bp[band].mean()) if np.any(band) else 0.0
    mean_far = float(bp[farbg].mean()) if np.any(farbg) else 0.0
    return {'boundary_focus': float(mean_band / max(mean_far, 1e-06)) if np.any(band) else 0.0, 'boundary_mean_band': mean_band, 'boundary_mean_farbg': mean_far}

def _candidate_score(metrics_rows: List[Dict]) -> float:
    if not metrics_rows:
        return -1000000000.0
    cmi = float(np.mean([r['cmi_obj_given_input'] for r in metrics_rows]))
    fisher = float(np.mean([r['fisher_obj_bg'] for r in metrics_rows]))
    clutter = float(np.mean([r['farbg_to_obj'] for r in metrics_rows]))
    bfocus = float(np.mean([r['boundary_focus'] for r in metrics_rows]))
    return cmi + 0.08 * fisher + 0.1 * np.log1p(bfocus) - 0.08 * clutter

def build_stratified_subset(split_ids: Sequence[str], gt_dir: str, total_count: int, seed: int=0, area_bins: int=4) -> List[str]:
    rng = np.random.default_rng(seed)
    rows = []
    for image_id in split_ids:
        gt = cv2.imread(os.path.join(gt_dir, image_id + '.png'), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        rows.append((image_id, int(np.count_nonzero(gt > 0))))
    if not rows:
        return []
    rows.sort(key=lambda z: z[1])
    chunks = np.array_split(np.array(rows, dtype=object), int(max(1, area_bins)))
    out: List[str] = []
    per_bin = max(1, int(math.ceil(float(total_count) / max(1, len(chunks)))))
    for chunk in chunks:
        ids = [str(z[0]) for z in chunk.tolist()]
        if not ids:
            continue
        if len(ids) <= per_bin:
            out.extend(ids)
        else:
            chosen = rng.choice(np.array(ids, dtype=object), size=per_bin, replace=False).tolist()
            out.extend([str(x) for x in chosen])
    rng.shuffle(out)
    return out[:total_count]

def prepare_feature_caches(image_dir: str, gt_dir: str, image_ids: Sequence[str], nlm_h: int=20, n_thresh: int=24) -> List[FeatureCache]:
    caches: List[FeatureCache] = []
    for image_id in image_ids:
        img = cv2.imread(os.path.join(image_dir, image_id + '.jpg'), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(os.path.join(gt_dir, image_id + '.png'), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            continue
        caches.append(build_feature_cache(image_id, img, gt, nlm_h=nlm_h, n_thresh=n_thresh))
    return caches

def fit_models_on_caches(caches: Sequence[FeatureCache], candidate: Dict[str, float], seed: int=0, max_core_pos: int=2800, max_core_neg: int=2800, max_boundary_pos: int=2400, max_boundary_neg: int=2400) -> Dict:
    rng = np.random.default_rng(seed)
    core_rows = []
    core_y = []
    core_w = []
    bnd_rows = []
    bnd_y = []
    bnd_w = []
    boundary_radius = int(candidate['boundary_radius'])
    reg_lambda = float(candidate['reg_lambda'])
    for cache in caches:
        valid = cache.valid_mask
        gt = cache.gt_u8
        if gt is None:
            continue
        obj = _binary_object_mask(gt, valid)
        if not np.any(obj):
            continue
        band = _boundary_band(obj, boundary_radius) & valid
        dil = cv2.dilate(obj.astype(np.uint8), _make_disk(boundary_radius), iterations=1) > 0
        farbg = valid & ~dil
        interior = obj & ~band
        transformed = transform_feature_maps(cache.feature_maps, candidate)
        core_stack = make_core_feature_stack(transformed)
        bnd_stack = make_boundary_feature_stack(transformed)
        idx_obj = _sample_indices(obj, max_core_pos, rng)
        idx_far = _sample_indices(farbg, max_core_neg, rng)
        if idx_obj.size > 0:
            core_rows.append(_gather_rows(core_stack, idx_obj))
            core_y.append(np.ones((idx_obj.size,), dtype=np.float32))
            core_w.append(np.full((idx_obj.size,), 1.0, dtype=np.float32))
        if idx_far.size > 0:
            core_rows.append(_gather_rows(core_stack, idx_far))
            core_y.append(np.zeros((idx_far.size,), dtype=np.float32))
            core_w.append(np.full((idx_far.size,), 1.0, dtype=np.float32))
        idx_band = _sample_indices(band, max_boundary_pos, rng)
        neg_mix = farbg | interior
        idx_bneg = _sample_indices(neg_mix, max_boundary_neg, rng)
        if idx_band.size > 0:
            bnd_rows.append(_gather_rows(bnd_stack, idx_band))
            bnd_y.append(np.ones((idx_band.size,), dtype=np.float32))
            bnd_w.append(np.full((idx_band.size,), 1.0, dtype=np.float32))
        if idx_bneg.size > 0:
            bnd_rows.append(_gather_rows(bnd_stack, idx_bneg))
            bnd_y.append(np.zeros((idx_bneg.size,), dtype=np.float32))
            bnd_w.append(np.full((idx_bneg.size,), 1.0, dtype=np.float32))
    if not core_rows or not bnd_rows:
        raise RuntimeError('No valid training samples were collected for calibration.')
    Xc = np.concatenate(core_rows, axis=0)
    yc = np.concatenate(core_y, axis=0)
    wc = np.concatenate(core_w, axis=0)
    Xb = np.concatenate(bnd_rows, axis=0)
    yb = np.concatenate(bnd_y, axis=0)
    wb = np.concatenate(bnd_w, axis=0)
    c_mean, c_std = _standardize_fit(Xc)
    b_mean, b_std = _standardize_fit(Xb)
    Xc_s = _standardize_apply(Xc, c_mean, c_std)
    Xb_s = _standardize_apply(Xb, b_mean, b_std)
    core_wts = fit_weighted_logistic_regression(Xc_s, yc, wc, reg_lambda=reg_lambda)
    bnd_wts = fit_weighted_logistic_regression(Xb_s, yb, wb, reg_lambda=reg_lambda)
    return {'candidate': dict(candidate), 'core': {'mean': c_mean.tolist(), 'std': c_std.tolist(), 'weights': core_wts.tolist()}, 'boundary': {'mean': b_mean.tolist(), 'std': b_std.tolist(), 'weights': bnd_wts.tolist()}}

def apply_models_to_cache(cache: FeatureCache, model_bundle: Dict) -> Dict[str, np.ndarray]:
    candidate = dict(model_bundle['candidate'])
    transformed = transform_feature_maps(cache.feature_maps, candidate)
    core_stack = make_core_feature_stack(transformed)
    bnd_stack = make_boundary_feature_stack(transformed)
    core_prob = apply_calibrator(feature_stack=core_stack, mean=np.asarray(model_bundle['core']['mean'], dtype=np.float32), std=np.asarray(model_bundle['core']['std'], dtype=np.float32), weights=np.asarray(model_bundle['core']['weights'], dtype=np.float32), valid_mask=cache.valid_mask)
    boundary_prob = apply_calibrator(feature_stack=bnd_stack, mean=np.asarray(model_bundle['boundary']['mean'], dtype=np.float32), std=np.asarray(model_bundle['boundary']['std'], dtype=np.float32), weights=np.asarray(model_bundle['boundary']['weights'], dtype=np.float32), valid_mask=cache.valid_mask)
    tau_core = float(candidate.get('tau_core', 0.0))
    tau_boundary = float(candidate.get('tau_boundary', tau_core))
    out_gamma = float(candidate.get('out_gamma', 2.0))
    core_prob = _suppress_confidence(core_prob, tau=tau_core, gamma=out_gamma, mask=cache.valid_mask)
    boundary_prob = _suppress_confidence(boundary_prob, tau=tau_boundary, gamma=out_gamma, mask=cache.valid_mask)
    shadow_support = _normalize01(np.sqrt(np.clip(transformed['shadow'] * transformed['coherence'], 0.0, 1.0)), cache.valid_mask)
    rgb_tensor = np.dstack([core_prob, boundary_prob, shadow_support]).astype(np.float32)
    rgb_tensor[~cache.valid_mask] = 0.0
    return {'gray': core_prob.astype(np.float32), 'core': core_prob.astype(np.float32), 'boundary': boundary_prob.astype(np.float32), 'shadow': shadow_support.astype(np.float32), 'rgb': rgb_tensor.astype(np.float32), 'transformed': transformed}
_CORE_FEATURE_NAMES = ['highlight', 'flux', 'shadow', 'topology', 'coherence', 'grad', 'pair_hf', 'pair_hs', 'pair_fc', 'pair_ht']
_BOUNDARY_FEATURE_NAMES = ['grad', 'lap', 'highlight', 'flux', 'coherence', 'topology', 'pair_hf', 'pair_fc']

def _linear_prob_from_named_features(transformed: Dict[str, np.ndarray], names: Sequence[str], spec: Dict, valid_mask: np.ndarray) -> np.ndarray:
    valid = np.asarray(valid_mask, dtype=bool)
    weights = np.asarray(spec['weights'], dtype=np.float32)
    mean = np.asarray(spec['mean'], dtype=np.float32)
    std = np.maximum(np.asarray(spec['std'], dtype=np.float32), 1e-06)
    if len(weights) != len(names) + 1:
        raise ValueError('calibrator weight count does not match feature names')
    base_shape = valid.shape
    logit = np.full(base_shape, float(weights[0]), dtype=np.float32)
    for i, name in enumerate(names):
        feat = np.asarray(transformed[name], dtype=np.float32)
        z = (feat - float(mean[i])) / float(std[i])
        logit += float(weights[i + 1]) * z
    logit[~valid] = -40.0
    return _sigmoid(logit).astype(np.float32)

def apply_models_to_cache_minimal(cache: FeatureCache, model_bundle: Dict) -> Dict[str, np.ndarray]:
    candidate = dict(model_bundle['candidate'])
    transformed = transform_feature_maps(cache.feature_maps, candidate)
    core_prob = _linear_prob_from_named_features(transformed, _CORE_FEATURE_NAMES, model_bundle['core'], cache.valid_mask)
    boundary_prob = _linear_prob_from_named_features(transformed, _BOUNDARY_FEATURE_NAMES, model_bundle['boundary'], cache.valid_mask)
    tau_core = float(candidate.get('tau_core', 0.0))
    tau_boundary = float(candidate.get('tau_boundary', tau_core))
    out_gamma = float(candidate.get('out_gamma', 2.0))
    core_prob = _suppress_confidence(core_prob, tau=tau_core, gamma=out_gamma, mask=cache.valid_mask)
    boundary_prob = _suppress_confidence(boundary_prob, tau=tau_boundary, gamma=out_gamma, mask=cache.valid_mask)
    shadow_support = _normalize01(np.sqrt(np.clip(transformed['shadow'] * transformed['coherence'], 0.0, 1.0)), cache.valid_mask)
    return {'gray': core_prob.astype(np.float32), 'core': core_prob.astype(np.float32), 'boundary': boundary_prob.astype(np.float32), 'shadow': shadow_support.astype(np.float32), 'transformed': {'coherence': transformed['coherence'].astype(np.float32), 'grad': transformed['grad'].astype(np.float32), 'lap': transformed['lap'].astype(np.float32)}}

def evaluate_model_bundle(caches: Sequence[FeatureCache], model_bundle: Dict) -> List[Dict]:
    out_rows: List[Dict] = []
    boundary_radius = int(model_bundle['candidate']['boundary_radius'])
    for cache in caches:
        if cache.gt_u8 is None:
            continue
        pred = apply_models_to_cache(cache, model_bundle)
        core_metrics = compute_binary_modality_metrics(modality01=pred['gray'], original01=cache.original01, valid_mask=cache.valid_mask, gt_u8=cache.gt_u8, boundary_radius=boundary_radius)
        bnd_metrics = _compute_boundary_target_stats(boundary_prob=pred['boundary'], gt_u8=cache.gt_u8, valid_mask=cache.valid_mask, boundary_radius=boundary_radius)
        row = {'image_id': cache.image_id}
        row.update(core_metrics)
        row.update(bnd_metrics)
        out_rows.append(row)
    return out_rows

def tune_calibrator(image_dir: str, gt_dir: str, split_file: str, subset_train: int=24, subset_val: int=8, area_bins: int=4, nlm_h: int=20, n_thresh: int=24, max_candidates: int=18, seed: int=0) -> Dict:
    with open(split_file, 'r', encoding='utf-8') as f:
        all_ids = [line.strip() for line in f if line.strip()]
    total_needed = int(subset_train) + int(subset_val)
    subset_ids = build_stratified_subset(all_ids, gt_dir=gt_dir, total_count=total_needed, seed=seed, area_bins=area_bins)
    if len(subset_ids) < total_needed:
        raise RuntimeError('Not enough valid images were found for tuning.')
    train_ids = subset_ids[:int(subset_train)]
    val_ids = subset_ids[int(subset_train):int(subset_train) + int(subset_val)]
    print(f'[Tune] preparing {len(train_ids)} train + {len(val_ids)} val caches...')
    train_caches = prepare_feature_caches(image_dir, gt_dir, train_ids, nlm_h=nlm_h, n_thresh=n_thresh)
    val_caches = prepare_feature_caches(image_dir, gt_dir, val_ids, nlm_h=nlm_h, n_thresh=n_thresh)
    all_candidates = list(itertools.product([0.8, 1.0, 1.25], [0.8, 1.0, 1.25], [0.8, 1.0, 1.25], [3, 5, 7], [0.0001, 0.0005, 0.001]))
    rng = np.random.default_rng(seed)
    rng.shuffle(all_candidates)
    all_candidates = all_candidates[:int(max_candidates)]
    best_bundle = None
    best_rows = None
    best_score = -1000000000.0
    trials = []
    tau_grid = [0.2, 0.3, 0.4, 0.5, 0.6]
    gamma_grid = [1.5, 2.0]
    for idx, cand in enumerate(all_candidates, 1):
        base_candidate = {'anchor_gamma': float(cand[0]), 'flux_gamma': float(cand[1]), 'shadow_gamma': float(cand[2]), 'boundary_radius': int(cand[3]), 'reg_lambda': float(cand[4])}
        raw_bundle = fit_models_on_caches(train_caches, base_candidate, seed=seed + idx)
        local_best_score = -1000000000.0
        local_best_rows = None
        local_best_bundle = None
        local_best_candidate = None
        for tau_core in tau_grid:
            for tau_boundary in tau_grid:
                for out_gamma in gamma_grid:
                    candidate = dict(base_candidate)
                    candidate['tau_core'] = float(tau_core)
                    candidate['tau_boundary'] = float(tau_boundary)
                    candidate['out_gamma'] = float(out_gamma)
                    model_bundle = dict(raw_bundle)
                    model_bundle['candidate'] = candidate
                    rows = evaluate_model_bundle(val_caches, model_bundle)
                    score = _candidate_score(rows)
                    if score > local_best_score:
                        local_best_score = score
                        local_best_rows = rows
                        local_best_bundle = model_bundle
                        local_best_candidate = candidate
        assert local_best_bundle is not None
        rows = local_best_rows
        score = float(local_best_score)
        trial = {'candidate': local_best_candidate, 'score': float(score), 'mean_cmi': float(np.mean([r['cmi_obj_given_input'] for r in rows])) if rows else 0.0, 'mean_fisher': float(np.mean([r['fisher_obj_bg'] for r in rows])) if rows else 0.0, 'mean_farbg_to_obj': float(np.mean([r['farbg_to_obj'] for r in rows])) if rows else 0.0, 'mean_boundary_focus': float(np.mean([r['boundary_focus'] for r in rows])) if rows else 0.0}
        trials.append(trial)
        print(f'[Tune {idx:02d}/{len(all_candidates)}] score={trial['score']:.4f}, CMIG={trial['mean_cmi']:.4f}, farbg/obj={trial['mean_farbg_to_obj']:.4f}, bfocus={trial['mean_boundary_focus']:.4f}')
        if score > best_score:
            best_score = score
            best_bundle = local_best_bundle
            best_rows = rows
    assert best_bundle is not None
    return {'seed': int(seed), 'subset_train_ids': train_ids, 'subset_val_ids': val_ids, 'trials': trials, 'best_score': float(best_score), 'best_candidate_metrics': best_rows, 'best_model_bundle': best_bundle, 'extractor': {'nlm_h': int(nlm_h), 'n_thresh': int(n_thresh)}}

def save_generation_outputs(output_dir: str, image_id: str, original_u8: np.ndarray, pred: Dict[str, np.ndarray], cache: FeatureCache, gt_u8: Optional[np.ndarray]=None, metrics: Optional[Dict]=None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for sub in ['Stage1', 'Stage2', 'Stage3', 'Metrics']:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, f'{image_id}_GrayPairConfidence.png'), _to_u8(pred['gray']))
    cv2.imwrite(os.path.join(output_dir, f'{image_id}_CausalTensor.png'), _to_u8(pred['rgb'])[:, :, ::-1])
    cv2.imwrite(os.path.join(output_dir, 'Stage1', f'{image_id}_Original.png'), original_u8)
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_Highlight.png'), _to_u8(cache.feature_maps['highlight']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_ShadowDeficit.png'), _to_u8(cache.feature_maps['shadow']))
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{image_id}_FluxRaw.png'), _to_u8(cache.feature_maps['flux_raw']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_CoreProb.png'), _to_u8(pred['core']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_BoundaryProb.png'), _to_u8(pred['boundary']))
    cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{image_id}_ShadowSupport.png'), _to_u8(pred['shadow']))
    if gt_u8 is not None:
        gt_vis = np.zeros((gt_u8.shape[0], gt_u8.shape[1], 3), dtype=np.uint8)
        gt_vis[gt_u8 > 0] = (0, 0, 255)
        cv2.imwrite(os.path.join(output_dir, 'Stage1', f'{image_id}_GT.png'), gt_vis)
    if metrics is not None:
        with open(os.path.join(output_dir, 'Metrics', f'{image_id}_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

def generate_for_image(img_u8: np.ndarray, image_id: str, model_bundle: Dict, gt_u8: Optional[np.ndarray]=None) -> Tuple[Dict[str, np.ndarray], Dict, FeatureCache]:
    extractor = model_bundle.get('extractor', {})
    cache = build_feature_cache(image_id=image_id, img_u8=img_u8, gt_u8=gt_u8, nlm_h=int(extractor.get('nlm_h', 20)), n_thresh=int(extractor.get('n_thresh', 24)))
    pred = apply_models_to_cache(cache, model_bundle['best_model_bundle'] if 'best_model_bundle' in model_bundle else model_bundle)
    metrics = {}
    if gt_u8 is not None:
        boundary_radius = int((model_bundle['best_model_bundle'] if 'best_model_bundle' in model_bundle else model_bundle)['candidate']['boundary_radius'])
        core_metrics = compute_binary_modality_metrics(modality01=pred['gray'], original01=cache.original01, valid_mask=cache.valid_mask, gt_u8=gt_u8, boundary_radius=boundary_radius)
        bnd_metrics = _compute_boundary_target_stats(boundary_prob=pred['boundary'], gt_u8=gt_u8, valid_mask=cache.valid_mask, boundary_radius=boundary_radius)
        metrics.update(core_metrics)
        metrics.update(bnd_metrics)
    return (pred, metrics, cache)

def generate_for_image_fast(img_u8: np.ndarray, image_id: str, model_bundle: Dict, gt_u8: Optional[np.ndarray]=None, fast_cfg: Optional[Dict]=None, geom=None) -> Tuple[Dict[str, np.ndarray], Dict, FeatureCache]:
    fast_cfg = {} if fast_cfg is None else dict(fast_cfg)
    extractor = model_bundle.get('extractor', {})
    nlm_h = int(fast_cfg.get('nlm_h', extractor.get('nlm_h', 20)))
    n_thresh = int(fast_cfg.get('n_thresh', extractor.get('n_thresh', 24)))
    cache = build_feature_cache_fast(image_id=image_id, img_u8=img_u8, gt_u8=gt_u8, nlm_h=nlm_h, n_thresh=n_thresh, fast_cfg=fast_cfg, geom=geom)
    inner_bundle = model_bundle['best_model_bundle'] if 'best_model_bundle' in model_bundle else model_bundle
    if bool(fast_cfg.get('minimal_v10', True)):
        pred = apply_models_to_cache_minimal(cache, inner_bundle)
    else:
        pred = apply_models_to_cache(cache, inner_bundle)
    metrics = {}
    if gt_u8 is not None:
        boundary_radius = int(inner_bundle['candidate']['boundary_radius'])
        core_metrics = compute_binary_modality_metrics(modality01=pred['gray'], original01=cache.original01, valid_mask=cache.valid_mask, gt_u8=gt_u8, boundary_radius=boundary_radius)
        bnd_metrics = _compute_boundary_target_stats(boundary_prob=pred['boundary'], gt_u8=gt_u8, valid_mask=cache.valid_mask, boundary_radius=boundary_radius)
        metrics.update(core_metrics)
        metrics.update(bnd_metrics)
    return (pred, metrics, cache)
