import os
import glob
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.stats import kendalltau
from . import v5 as base_v5
from . import v7_persistent_saliency as topo_v7

def _safe_quantile(vals: np.ndarray, q: float, default: float=0.0) -> float:
    vals = np.asarray(vals)
    if vals.size == 0:
        return float(default)
    return float(np.quantile(vals, q))

def _clip01(x: np.ndarray, eps: float=1e-06) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=np.float32), eps, 1.0 - eps)

def _extract_prefixed_params(src: Dict, prefix: str) -> Dict:
    return {k[len(prefix):]: v for k, v in src.items() if k.startswith(prefix)}

def _make_odd(x: int) -> int:
    x = int(max(1, x))
    return x if x % 2 == 1 else x + 1

def _build_active_tail_mask(u: np.ndarray, v: np.ndarray, q_u: float=0.72, q_v: float=0.72, min_points: int=48) -> Tuple[np.ndarray, Dict[str, float]]:
    u = np.asarray(u, dtype=np.float32).ravel()
    v = np.asarray(v, dtype=np.float32).ravel()
    valid = np.isfinite(u) & np.isfinite(v)
    u = u[valid]
    v = v[valid]
    if u.size == 0:
        return (np.zeros((0,), dtype=bool), {'u_thr': 1.0, 'v_thr': 1.0, 'active_ratio': 0.0})
    uq = _safe_quantile(u, q_u, default=float(np.mean(u)))
    vq = _safe_quantile(v, q_v, default=float(np.mean(v)))
    active = (u >= uq) & (v >= vq)
    if int(active.sum()) < int(min_points):
        active = (u >= uq) | (v >= vq)
    if int(active.sum()) < int(min_points):
        score = u * v
        k = int(min(max(min_points, 16), score.size))
        idx = np.argpartition(score, -k)[-k:]
        active = np.zeros_like(score, dtype=bool)
        active[idx] = True
    return (active, {'u_thr': float(uq), 'v_thr': float(vq), 'active_ratio': float(active.mean()) if active.size > 0 else 0.0})

def _estimate_active_kendall_tau(u: np.ndarray, v: np.ndarray, active_mask: np.ndarray, max_points: int=512, rng: Optional[np.random.Generator]=None, tau_estimator: str='kendall') -> float:
    u = np.asarray(u, dtype=np.float32).ravel()
    v = np.asarray(v, dtype=np.float32).ravel()
    a = np.asarray(active_mask, dtype=bool).ravel()
    m = np.isfinite(u) & np.isfinite(v) & a
    u = u[m]
    v = v[m]
    if u.size < 24:
        return 0.0
    if max_points is not None and u.size > int(max_points):
        if rng is None:
            rng = np.random.default_rng(0)
        idx = rng.choice(u.size, size=int(max_points), replace=False)
        u = u[idx]
        v = v[idx]
    estimator = str(tau_estimator).lower()
    if estimator in ('spearman_fast', 'pearson_rank_fast'):
        ru = np.empty_like(u, dtype=np.float32)
        rv = np.empty_like(v, dtype=np.float32)
        ru[np.argsort(u, kind='mergesort')] = np.arange(u.size, dtype=np.float32)
        rv[np.argsort(v, kind='mergesort')] = np.arange(v.size, dtype=np.float32)
        ru = ru - float(ru.mean())
        rv = rv - float(rv.mean())
        den = float(np.sqrt(np.sum(ru * ru) * np.sum(rv * rv)))
        tau = 0.0 if den <= 1e-12 else float(np.sum(ru * rv) / den)
    else:
        tau = kendalltau(u, v, nan_policy='omit').correlation
    if tau is None or not np.isfinite(tau):
        return 0.0
    return float(np.clip(tau, -0.95, 0.95))

def _theta_from_tau_clayton(tau: float, active_ratio: float=0.0, theta_floor: float=0.18) -> float:
    tau = float(np.clip(tau, 0.0, 0.98))
    theta = 0.0 if tau <= 1e-06 else float(2.0 * tau / max(1e-06, 1.0 - tau))
    if active_ratio > 0.03:
        theta = max(theta, float(theta_floor) * float(np.clip(active_ratio / 0.15, 0.0, 1.0)))
    return float(np.clip(theta, 0.0, 60.0))

def _survival_clayton(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    u = _clip01(u)
    v = _clip01(v)
    theta = float(theta)
    if theta <= 1e-06:
        return np.clip(u * v, 0.0, 1.0).astype(np.float32)
    u0 = 1.0 - u
    v0 = 1.0 - v
    core = np.power(u0, -theta) + np.power(v0, -theta) - 1.0
    core = np.maximum(core, 1e-12)
    c_lower = np.power(core, -1.0 / theta)
    s = u + v - 1.0 + c_lower
    return np.clip(s, 0.0, 1.0).astype(np.float32)

def _weighted_noisy_or(acc_log: np.ndarray, s: np.ndarray, w: float) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=np.float32), 0.0, 1.0)
    w = float(max(0.0, w))
    if w <= 1e-12:
        return acc_log
    return acc_log + w * np.log(np.clip(1.0 - s, 1e-06, 1.0))

def copula_directional_field(img_f32: np.ndarray, mask: np.ndarray, cx: float, cy: float, fg_size: int=7, bg_size: int=51, n_thresh: int=12, angle_bins: int=8, look_inward: bool=False, bg_fixed_thresh: Optional[float]=None, t_min: Optional[float]=None, t_max: float=255.0, angle_width_deg: float=60.0, threshold_mode: str='quantile', threshold_q_low: float=0.55, threshold_q_high: float=0.995, active_q_u: float=0.72, active_q_v: float=0.72, min_active_points: int=48, max_fit_points: int=512, tau_estimator: str='kendall', cache=None, theta_floor: float=0.18, tau_power: float=1.0, save_debug: bool=False, vis_num_slices: int=5) -> Tuple[np.ndarray, List[np.ndarray], Dict]:
    img = np.clip(np.asarray(img_f32, dtype=np.float32), 0.0, 255.0)
    m = np.asarray(mask, dtype=bool)
    h, w = img.shape
    t_candidates = base_v5.build_threshold_candidates(img, m, n_thresh=n_thresh, t_min=t_min, t_max=t_max, mode=threshold_mode, q_low=threshold_q_low, q_high=threshold_q_high)
    if cache is not None and hasattr(cache, 'theta'):
        pixel_angles = np.asarray(cache.theta, dtype=np.float32).copy()
    else:
        Y, X = np.mgrid[:h, :w]
        pixel_angles = np.degrees(np.arctan2(Y - cy, X - cx))
    if look_inward:
        pixel_angles += 180.0
    pixel_angles = pixel_angles % 360.0
    bin_width = 360.0 / float(angle_bins)
    angle_idx_map = (np.round(pixel_angles / bin_width) % angle_bins).astype(np.int32)
    bg_kernels = []
    for k in range(angle_bins):
        angle_deg = k * bin_width
        bg_k = base_v5.make_sector_kernel(bg_size, angle_deg, angle_width_deg=angle_width_deg, inner_r=fg_size // 2 + 2)
        bg_kernels.append(bg_k)
    bg_areas = [float(k.sum()) + 1e-06 for k in bg_kernels]
    fg_k = np.ones((fg_size, fg_size), np.float32)
    fg_area = float(fg_k.sum()) + 1e-06
    acc_log = np.zeros_like(img, dtype=np.float32)
    fg_ratio = np.zeros_like(img, dtype=np.float32)
    bg_ratio_adaptive = np.zeros_like(img, dtype=np.float32)
    score_t = np.zeros_like(img, dtype=np.float32)
    saved_slices: List[np.ndarray] = []
    slice_indices_to_save = set()
    if save_debug:
        count = min(vis_num_slices, len(t_candidates))
        slice_indices_to_save = set(np.linspace(0, len(t_candidates) - 1, count).astype(int))
    rng = np.random.default_rng(0)
    thr_debug: List[Dict] = []
    weight_sum = 0.0
    for i, t in enumerate(t_candidates):
        fg_bin = ((img >= float(t)) & m).astype(np.float32)
        if bg_fixed_thresh is not None:
            bg_bin = ((img <= float(bg_fixed_thresh)) & m).astype(np.float32)
        else:
            bg_bin = ((img < float(t)) & m).astype(np.float32)
        fg_ratio[:] = cv2.filter2D(fg_bin, -1, fg_k, borderType=cv2.BORDER_CONSTANT) / fg_area
        bg_ratio_adaptive.fill(0.0)
        score_t.fill(0.0)
        tau_bins = np.zeros((angle_bins,), dtype=np.float32)
        active_bins = np.zeros((angle_bins,), dtype=np.float32)
        sector_mean_scores = np.zeros((angle_bins,), dtype=np.float32)
        for k in range(angle_bins):
            bg_cnt_k = cv2.filter2D(bg_bin, -1, bg_kernels[k], borderType=cv2.BORDER_CONSTANT)
            bg_ratio_k = bg_cnt_k / bg_areas[k]
            mask_k = (angle_idx_map == k) & m
            if not np.any(mask_k):
                continue
            bg_ratio_adaptive[mask_k] = bg_ratio_k[mask_k]
            u = fg_ratio[mask_k]
            v = bg_ratio_k[mask_k]
            active_mask, active_info = _build_active_tail_mask(u, v, q_u=active_q_u, q_v=active_q_v, min_points=min_active_points)
            tau_k = _estimate_active_kendall_tau(u, v, active_mask, max_points=max_fit_points, rng=rng, tau_estimator=tau_estimator)
            theta_k = _theta_from_tau_clayton(tau_k, active_ratio=float(active_info['active_ratio']), theta_floor=theta_floor)
            tau_bins[k] = max(0.0, tau_k)
            active_bins[k] = float(active_info['active_ratio'])
            uq = float(active_info['u_thr'])
            vq = float(active_info['v_thr'])
            act_u = np.clip((u - uq) / max(1e-06, 1.0 - uq), 0.0, 1.0)
            act_v = np.clip((v - vq) / max(1e-06, 1.0 - vq), 0.0, 1.0)
            active_strength = np.sqrt(np.clip(act_u * act_v, 0.0, 1.0))
            cop = _survival_clayton(u, v, theta_k)
            score_k = cop * (0.2 + 0.8 * active_strength)
            score_t[mask_k] = score_k
            sector_mean_scores[k] = float(np.mean(score_k[active_mask])) if np.any(active_mask) else float(np.mean(score_k))
        tau_mean = float(np.mean(tau_bins[tau_bins > 0])) if np.any(tau_bins > 0) else 0.0
        active_mean = float(np.mean(active_bins[active_bins > 0])) if np.any(active_bins > 0) else 0.0
        score_mean = float(np.mean(sector_mean_scores[sector_mean_scores > 0])) if np.any(sector_mean_scores > 0) else 0.0
        w_t = 0.45 * max(0.0, tau_mean) + 0.35 * active_mean + 0.2 * score_mean
        if w_t > 0.0:
            w_t = float(np.power(w_t, max(0.0, tau_power)))
        w_t = float(max(w_t, 0.02))
        acc_log = _weighted_noisy_or(acc_log, score_t, w_t)
        weight_sum += w_t
        if save_debug and i in slice_indices_to_save:
            saved_slices.append(score_t.copy())
        thr_debug.append({'threshold': float(t), 'tau_mean_active': float(tau_mean), 'active_mean': float(active_mean), 'score_mean': float(score_mean), 'weight': float(w_t)})
    out = np.zeros_like(img, dtype=np.float32) if weight_sum <= 1e-12 else 1.0 - np.exp(acc_log / weight_sum)
    out[~m] = 0.0
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    debug = {'thresholds': [float(t) for t in t_candidates], 'threshold_debug': thr_debug, 'weight_sum': float(weight_sum), 'mode': 'copula_directional_field_active', 'tau_estimator': str(tau_estimator)}
    return (out, saved_slices, debug)

def _region_graph(region: np.ndarray, score: Optional[np.ndarray]=None, connectivity: int=8, score_sigma: float=0.15):
    reg = np.asarray(region, dtype=bool)
    coords = np.column_stack(np.nonzero(reg)).astype(np.int32)
    area = int(coords.shape[0])
    if area == 0:
        return (coords, np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32))
    h, w = reg.shape
    index_map = -np.ones((h, w), dtype=np.int32)
    index_map[coords[:, 0], coords[:, 1]] = np.arange(area, dtype=np.int32)
    val = None if score is None else np.asarray(score, dtype=np.float32)
    shifts = [(1, 0), (0, 1)]
    if int(connectivity) >= 8:
        shifts.extend([(1, 1), (1, -1)])
    ii_list = []
    jj_list = []
    ww_list = []
    for dy, dx in shifts:
        if dx >= 0:
            a = reg[:h - dy, :w - dx]
            b = reg[dy:, dx:]
            shared = a & b
            if not np.any(shared):
                continue
            ys, xs = np.nonzero(shared)
            y2 = ys + dy
            x2 = xs + dx
        else:
            a = reg[:h - dy, -dx:]
            b = reg[dy:, :w + dx]
            shared = a & b
            if not np.any(shared):
                continue
            ys, xs = np.nonzero(shared)
            xs = xs - dx
            y2 = ys + dy
            x2 = xs + dx
        ii = index_map[ys, xs]
        jj = index_map[y2, x2]
        good = (ii >= 0) & (jj >= 0)
        ii = ii[good]
        jj = jj[good]
        if ii.size == 0:
            continue
        if val is None:
            ww = np.ones_like(ii, dtype=np.float32)
        else:
            diff = val[ys[good], xs[good]] - val[y2[good], x2[good]]
            ww = np.exp(-0.5 * (diff / max(1e-06, score_sigma)) ** 2).astype(np.float32)
        ii_list.append(ii)
        jj_list.append(jj)
        ww_list.append(ww)
    if not ii_list:
        return (coords, np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32))
    ii = np.concatenate(ii_list)
    jj = np.concatenate(jj_list)
    ww = np.concatenate(ww_list)
    return (coords, ii, jj, ww)

def compute_ptl_region_descriptor(region: np.ndarray, score: Optional[np.ndarray]=None, connectivity: int=8, score_sigma: float=0.15) -> Dict[str, float]:
    reg = np.asarray(region, dtype=bool)
    area = int(np.count_nonzero(reg))
    if area <= 0:
        return {'area': 0, 'rayleigh_min': 0.0, 'rayleigh_mean': 0.0, 'avg_degree': 0.0, 'ptl_score': 0.0}
    coords, ii, jj, ww = _region_graph(reg, score=score, connectivity=connectivity, score_sigma=score_sigma)
    if ii.size == 0:
        return {'area': area, 'rayleigh_min': 0.0, 'rayleigh_mean': 0.0, 'avg_degree': 0.0, 'ptl_score': 0.0}
    n = int(coords.shape[0])
    deg = np.zeros((n,), dtype=np.float32)
    np.add.at(deg, ii, ww)
    np.add.at(deg, jj, ww)
    deg = np.maximum(deg, 1e-06)
    yy = coords[:, 0].astype(np.float32)
    xx = coords[:, 1].astype(np.float32)
    x0 = xx - float(np.mean(xx))
    y0 = yy - float(np.mean(yy))
    cov = np.cov(np.stack([x0, y0], axis=0)) if n >= 3 else np.eye(2, dtype=np.float32)
    try:
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, np.argmax(evals)]
        minor = evecs[:, np.argmin(evals)]
    except Exception:
        major = np.array([1.0, 0.0], dtype=np.float32)
        minor = np.array([0.0, 1.0], dtype=np.float32)
    probes = [x0, y0, major[0] * x0 + major[1] * y0, minor[0] * x0 + minor[1] * y0, np.hypot(x0, y0) - np.mean(np.hypot(x0, y0))]
    rqs = []
    dsum = float(np.sum(deg)) + 1e-06
    for q in probes:
        q = q.astype(np.float32)
        q = q - float(np.sum(deg * q) / dsum)
        denom = float(np.sum(deg * q * q))
        if denom <= 1e-08:
            continue
        num = float(np.sum(ww * (q[ii] - q[jj]) ** 2))
        rqs.append(num / denom)
    if not rqs:
        rayleigh_min = 0.0
        rayleigh_mean = 0.0
    else:
        rayleigh_min = float(np.min(rqs))
        rayleigh_mean = float(np.mean(rqs))
    avg_degree = float(np.mean(deg)) / (8.0 + 1e-06)
    score_raw = (0.55 * rayleigh_min + 0.25 * rayleigh_mean + 0.2 * avg_degree) * np.log1p(area)
    ptl_score = float(np.clip(1.0 - np.exp(-max(0.0, score_raw)), 0.0, 1.0))
    return {'area': int(area), 'rayleigh_min': float(rayleigh_min), 'rayleigh_mean': float(rayleigh_mean), 'avg_degree': float(avg_degree), 'ptl_score': float(ptl_score)}

def build_persistent_ptl_saliency_map(prob_map: np.ndarray, mask: np.ndarray, cx: float, cy: float, min_birth: float=0.05, persistence_mode: str='mad', persistence_lam: float=1.0, keep_mass: float=0.9, min_persistence: float=0.02, topk_bars: int=64, keep_essential: bool=True, eta: float=0.2, connectivity: int=8, closing_ksize: int=3, min_area: int=8, max_area_frac: float=0.22, use_shape_gate: bool=False, max_theta_span_deg: float=50.0, min_compactness: float=0.005, max_anisotropy: float=120.0, require_euler_one: bool=False, essential_tau_ratio: float=0.55, blur_sigma: float=0.6, rescale_quantile: float=0.995, ptl_min_score: float=0.03, ptl_score_sigma: float=0.15, ptl_connectivity: int=8) -> Tuple[np.ndarray, List[Dict], Dict]:
    score = np.asarray(prob_map, dtype=np.float32)
    score = np.clip(score, 0.0, 1.0)
    m = np.asarray(mask, dtype=bool)
    h, w = score.shape
    if score.shape != m.shape:
        raise ValueError('prob_map and mask must have the same shape')
    polar_cache = topo_v7._prepare_polar_cache(m, cx=cx, cy=cy, angle_bins_inst=180)
    theta_map = polar_cache['theta']
    r_map = polar_cache['r']
    mask_area = int(np.count_nonzero(m))
    bars, _ = topo_v7.compute_h0_persistence_unionfind(score, m, connectivity=connectivity, essential_death=0.0, min_birth=min_birth, return_debug=False)
    selected_bars, thr_pers = topo_v7.select_signal_bars(bars, mode=persistence_mode, lam=persistence_lam, keep_mass=keep_mass, min_persistence=min_persistence, topk=topk_bars, keep_essential=keep_essential)
    if len(selected_bars) == 0 and len(bars) > 0:
        selected_bars = sorted(bars, key=lambda z: (z['persistence'], z['birth']), reverse=True)[:max(1, min(8, int(topk_bars)))]
        thr_pers = float(min_persistence)
    saliency = np.zeros((h, w), dtype=np.float32)
    label_map = np.zeros((h, w), dtype=np.uint16)
    meta: List[Dict] = []
    next_id = 0
    for bar in selected_bars:
        min_tau_local = float(min_birth)
        if bool(bar.get('essential', False)):
            min_tau_local = max(min_tau_local, float(essential_tau_ratio) * float(bar['birth']))
        region, tau = topo_v7.reconstruct_persistent_instance(score, creator_xy=bar['creator_xy'], death=bar['death'], birth=bar['birth'], mask=m, eta=eta, connectivity=connectivity, closing_ksize=closing_ksize, min_tau=min_tau_local, force_include_creator=True)
        area = int(np.count_nonzero(region))
        if area < int(min_area):
            continue
        if area > int(max(1, round(float(max_area_frac) * float(mask_area)))):
            continue
        if use_shape_gate:
            shape_ok, shape_stats = topo_v7.shape_stat_test(region, r_map, theta_map, min_area=min_area, max_theta_span_deg=max_theta_span_deg, min_compactness=min_compactness, max_anisotropy=max_anisotropy, require_euler_one=require_euler_one)
            if not shape_ok:
                continue
        else:
            shape_stats = topo_v7._region_shape_stats(region, r_map, theta_map)
        ptl_sig = compute_ptl_region_descriptor(region, score=score, connectivity=ptl_connectivity, score_sigma=ptl_score_sigma)
        if float(ptl_sig['ptl_score']) < float(ptl_min_score):
            continue
        denom = max(1e-06, float(bar['birth']) - float(tau))
        local = np.zeros((h, w), dtype=np.float32)
        local_vals = np.clip((score[region] - float(tau)) / denom, 0.0, 1.0)
        p = float(bar['persistence'])
        creator_y, creator_x = bar['creator_xy']
        creator_val = float(score[creator_y, creator_x])
        weight_pers = float(p / (p + max(1e-06, thr_pers)))
        weight_birth = float(np.clip(0.5 + 0.5 * creator_val, 0.0, 1.0))
        weight_ptl = float(np.clip(0.25 + 0.75 * ptl_sig['ptl_score'], 0.0, 1.0))
        weight = float(np.clip(weight_pers * weight_birth * weight_ptl, 0.0, 1.0))
        local[region] = weight * local_vals
        saliency = np.maximum(saliency, local)
        next_id += 1
        unlabeled = region & (label_map == 0)
        label_map[unlabeled] = np.uint16(next_id)
        meta.append({'id': int(next_id), 'creator_xy': tuple((int(v) for v in bar['creator_xy'])), 'birth': float(bar['birth']), 'death': float(bar['death']), 'persistence': float(bar['persistence']), 'tau': float(tau), 'area': int(area), 'weight': float(weight), 'essential': bool(bar.get('essential', False)), 'shape': shape_stats, 'ptl': ptl_sig})
    if blur_sigma > 0:
        saliency = cv2.GaussianBlur(saliency, (0, 0), float(blur_sigma))
    qv = _safe_quantile(saliency[m], float(rescale_quantile), default=1.0)
    if qv > 1e-06:
        saliency = np.clip(saliency / qv, 0.0, 1.0)
    saliency[~m] = 0.0
    debug = {'mode': 'persistent_ptl_object_screen', 'n_bars': int(len(bars)), 'n_used_bars': int(len(meta)), 'persistence_threshold': float(thr_pers), 'mask_area': int(mask_area)}
    return (saliency.astype(np.float32), meta, debug)

def _connected_components(mask_u8: np.ndarray):
    n, labels, stats, cent = cv2.connectedComponentsWithStats(mask_u8.astype(np.uint8), connectivity=8)
    return (n, labels, stats, cent)

def _integrated_shadow_deficit(region: np.ndarray, band_mask: np.ndarray, base01: np.ndarray, ref_quantile: float=0.8) -> float:
    reg = np.asarray(region, dtype=bool)
    band = np.asarray(band_mask, dtype=bool)
    if not np.any(reg):
        return 0.0
    ref = _safe_quantile(base01[band], ref_quantile, default=float(np.mean(base01[band])) if np.any(band) else 0.0)
    deficit = np.clip(ref - base01[reg], 0.0, 1.0)
    if deficit.size == 0:
        return 0.0
    return float(np.mean(deficit) * np.sqrt(float(deficit.size)))

def match_shadow_by_ray_deficit(obj_region: np.ndarray, obj_bar: Dict, obj_sig: Dict[str, float], shd_score: np.ndarray, base01: np.ndarray, mask: np.ndarray, polar_cache: Dict[str, np.ndarray], angle_pad_bins: int=1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, shadow_min_area: int=20, sigma_theta_deg: float=6.0, sigma_r: float=10.0, gamma_min: float=0.02, shadow_q: float=0.75, shadow_score_min: float=0.08, deficit_min: float=0.02, coverage_min: float=0.15, close_ksize: int=3) -> Tuple[np.ndarray, Dict]:
    band_mask, band_meta = topo_v7._build_shadow_band_from_region(obj_region, polar_cache, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, angle_pad_bins=angle_pad_bins)
    band_mask &= np.asarray(mask, dtype=bool)
    if band_mask.sum() == 0:
        return (np.zeros_like(obj_region, dtype=bool), {'accepted': False, 'reason': 'empty_shadow_band', 'shadow_support': 0.0, 'shadow_deficit': 0.0})
    vals = shd_score[band_mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (np.zeros_like(obj_region, dtype=bool), {'accepted': False, 'reason': 'empty_shadow_score', 'shadow_support': 0.0, 'shadow_deficit': 0.0})
    thr = max(float(shadow_score_min), _safe_quantile(vals, shadow_q, default=shadow_score_min))
    cand_mask = band_mask & (shd_score >= thr)
    if close_ksize > 1:
        ks = _make_odd(int(close_ksize))
        cand_mask = cv2.morphologyEx(cand_mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))).astype(bool)
        cand_mask &= band_mask
    if not np.any(cand_mask):
        fallback_support = _safe_quantile(vals, 0.95, default=0.0)
        fallback_deficit = _integrated_shadow_deficit(band_mask, band_mask, base01)
        return (band_mask.astype(bool), {'accepted': fallback_support > shadow_score_min and fallback_deficit > deficit_min, 'reason': 'shadow_fallback_band_support', 'shadow_support': float(fallback_support), 'shadow_deficit': float(fallback_deficit), 'band_meta': band_meta, 'gamma': float(fallback_support * fallback_deficit)})
    n, labels, stats, _ = _connected_components(cand_mask)
    obj_cy, obj_cx = obj_bar['creator_xy']
    theta_map = polar_cache['theta']
    theta_obj = float(theta_map[obj_cy, obj_cx])
    r_target = float(band_meta['r_band_mean'])
    obj_bins = np.unique(polar_cache['theta_bin'][obj_region]) if np.any(obj_region) else np.array([], dtype=np.int32)
    best = None
    for lab in range(1, n):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < int(shadow_min_area):
            continue
        region = labels == lab
        pix = np.flatnonzero(region.reshape(-1))
        bins_reg = np.unique(polar_cache['theta_bin_flat'][pix]) if pix.size > 0 else np.array([], dtype=np.int32)
        if obj_bins.size > 0:
            coverage = float(len(np.intersect1d(obj_bins, bins_reg))) / float(len(obj_bins))
        else:
            coverage = 0.0
        if coverage < float(coverage_min):
            continue
        ys, xs = np.nonzero(region)
        weights = shd_score[region] + 1e-06
        sy = float(np.sum(ys * weights) / np.sum(weights))
        sx = float(np.sum(xs * weights) / np.sum(weights))
        theta_s = float(np.degrees(np.arctan2(sy - obj_cy, sx - obj_cx)) % 360.0)
        r_s = float(np.hypot(sx - polar_cache['theta'].shape[1] / 2.0, sy - (polar_cache['theta'].shape[0] - 1)))
        dtheta = topo_v7._circ_diff_deg(theta_obj, theta_s)
        dr = abs(r_s - r_target)
        spatial = float(np.exp(-0.5 * (dtheta / max(1e-06, sigma_theta_deg)) ** 2 - 0.5 * (dr / max(1e-06, sigma_r)) ** 2))
        support = float(np.quantile(shd_score[region], 0.8)) if area > 0 else 0.0
        deficit = _integrated_shadow_deficit(region, band_mask, base01)
        if deficit < float(deficit_min):
            continue
        gamma = float(support * deficit * spatial * (0.35 + 0.65 * coverage) * (0.4 + 0.6 * obj_sig.get('ptl_score', 0.0)))
        cand = {'region': region, 'area': area, 'coverage': coverage, 'spatial': spatial, 'support': support, 'shadow_deficit': deficit, 'gamma': gamma, 'dtheta': float(dtheta), 'dr': float(dr), 'band_meta': band_meta}
        if best is None or cand['gamma'] > best['gamma']:
            best = cand
    if best is None or best['gamma'] < float(gamma_min):
        fallback_support = _safe_quantile(vals, 0.95, default=0.0)
        fallback_deficit = _integrated_shadow_deficit(band_mask, band_mask, base01)
        return (band_mask.astype(bool), {'accepted': fallback_support > shadow_score_min and fallback_deficit > deficit_min, 'reason': 'shadow_fallback_band_support', 'shadow_support': float(fallback_support), 'shadow_deficit': float(fallback_deficit), 'band_meta': band_meta, 'gamma': float(fallback_support * fallback_deficit)})
    info = {'accepted': True, 'reason': 'ray_deficit_shadow_matched', 'shadow_support': float(best['support']), 'shadow_deficit': float(best['shadow_deficit']), 'gamma': float(best['gamma']), 'shadow_area': int(best['area']), 'spatial': float(best['spatial']), 'coverage': float(best['coverage']), 'dtheta': float(best['dtheta']), 'dr': float(best['dr']), 'band_meta': best['band_meta']}
    return (best['region'].astype(bool), info)

def refine_by_persistent_ptl(dipole_obj_1: np.ndarray, dipole_shd_1: np.ndarray, mask: np.ndarray, cx: float, cy: float, base01: Optional[np.ndarray]=None, obj_min_birth: float=0.05, persistence_mode: str='mad', persistence_lam: float=1.0, persistence_keep_mass: float=0.9, obj_min_persistence: float=0.02, topk_bars: int=48, keep_essential: bool=True, eta_reconstruct_obj: float=0.2, closing_ksize_obj: int=3, connectivity: int=8, min_area: int=30, max_overlap_frac: float=0.6, use_shape_test: bool=True, max_theta_span_deg: float=35.0, min_compactness: float=0.015, max_anisotropy: float=50.0, require_euler_one: bool=True, obj_min_ptl_score: float=0.03, ptl_score_sigma: float=0.15, angle_bins_inst: int=180, angle_pad_bins: int=1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, shadow_min_area: int=20, shadow_support_min: float=0.05, shadow_score_min: float=0.08, shadow_q: float=0.75, deficit_min: float=0.02, coverage_min: float=0.15, sigma_theta_deg: float=6.0, sigma_r: float=10.0, gamma_min: float=0.02, fallback_to_v5: bool=True):
    obj_score = np.asarray(dipole_obj_1, dtype=np.float32)
    shd_score = np.asarray(dipole_shd_1, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    h, w = obj_score.shape
    if base01 is None:
        base01 = 1.0 - np.clip(shd_score, 0.0, 1.0)
    else:
        base01 = np.clip(np.asarray(base01, dtype=np.float32), 0.0, 1.0)
    polar_cache = topo_v7._prepare_polar_cache(m, cx=cx, cy=cy, angle_bins_inst=angle_bins_inst)
    bars, _ = topo_v7.compute_h0_persistence_unionfind(obj_score, m, connectivity=connectivity, essential_death=0.0, min_birth=obj_min_birth, return_debug=False)
    selected_bars, thr_pers = topo_v7.select_signal_bars(bars, mode=persistence_mode, lam=persistence_lam, keep_mass=persistence_keep_mass, min_persistence=obj_min_persistence, topk=topk_bars, keep_essential=keep_essential)
    if len(selected_bars) == 0 and len(bars) > 0:
        selected_bars = sorted(bars, key=lambda z: (z['persistence'], z['birth']), reverse=True)[:max(1, min(8, int(topk_bars)))]
        thr_pers = float(obj_min_persistence)
    obj_inst = np.zeros((h, w), dtype=np.float32)
    shd_inst = np.zeros((h, w), dtype=np.float32)
    labels = np.zeros((h, w), dtype=np.uint16)
    meta: List[Dict] = []
    next_id = 0
    theta_map = polar_cache['theta']
    r_map = polar_cache['r']
    used_mask = np.zeros((h, w), dtype=bool)
    for bar in selected_bars:
        region_obj, tau_obj = topo_v7.reconstruct_persistent_instance(obj_score, creator_xy=bar['creator_xy'], death=bar['death'], birth=bar['birth'], mask=m, eta=eta_reconstruct_obj, connectivity=connectivity, closing_ksize=closing_ksize_obj, min_tau=obj_min_birth, force_include_creator=True)
        area_obj = int(region_obj.sum())
        if area_obj < int(min_area):
            continue
        if use_shape_test:
            ok, shape_stats = topo_v7.shape_stat_test(region_obj, r_map, theta_map, min_area=min_area, max_theta_span_deg=max_theta_span_deg, min_compactness=min_compactness, max_anisotropy=max_anisotropy, require_euler_one=require_euler_one)
            if not ok:
                continue
        else:
            shape_stats = topo_v7._region_shape_stats(region_obj, r_map, theta_map)
        obj_sig = compute_ptl_region_descriptor(region_obj, score=obj_score, connectivity=connectivity, score_sigma=ptl_score_sigma)
        if float(obj_sig['ptl_score']) < float(obj_min_ptl_score):
            continue
        overlap_frac = float(np.count_nonzero(region_obj & used_mask)) / max(1.0, float(area_obj))
        if overlap_frac > float(max_overlap_frac):
            continue
        region_shd, shd_info = match_shadow_by_ray_deficit(obj_region=region_obj, obj_bar=bar, obj_sig=obj_sig, shd_score=shd_score, base01=base01, mask=m, polar_cache=polar_cache, angle_pad_bins=angle_pad_bins, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, shadow_min_area=shadow_min_area, sigma_theta_deg=sigma_theta_deg, sigma_r=sigma_r, gamma_min=gamma_min, shadow_q=shadow_q, shadow_score_min=shadow_score_min, deficit_min=deficit_min, coverage_min=coverage_min, close_ksize=closing_ksize_obj)
        if not bool(shd_info.get('accepted', False)):
            continue
        shadow_support = float(shd_info.get('shadow_support', 0.0))
        if shadow_support < float(shadow_support_min):
            continue
        next_id += 1
        obj_inst[region_obj] = np.maximum(obj_inst[region_obj], obj_score[region_obj])
        shd_inst[region_shd] = np.maximum(shd_inst[region_shd], shd_score[region_shd])
        labels[region_obj] = np.uint16(next_id)
        used_mask |= region_obj
        meta.append({'id': int(next_id), 'obj_creator_xy': tuple((int(v) for v in bar['creator_xy'])), 'obj_birth': float(bar['birth']), 'obj_death': float(bar['death']), 'obj_persistence': float(bar['persistence']), 'obj_tau': float(tau_obj), 'obj_area': int(area_obj), 'obj_shape': shape_stats, 'obj_ptl': obj_sig, 'shadow': shd_info, 'overlap_frac': float(overlap_frac)})
    if len(meta) == 0 and fallback_to_v5:
        obj_f, shd_f, lbl_f, meta_f, thr_f = base_v5.refine_by_instances_from_dipole(dipole_obj_1=dipole_obj_1, dipole_shd_1=dipole_shd_1, mask=mask, cx=cx, cy=cy, seed_quantile=0.85, seed_clip=(0.12, 0.6), closing_ksize=5, min_area=min_area, angle_bins_inst=angle_bins_inst, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, per_bin_q=0.95, support_min=shadow_support_min)
        debug = {'mode': 'fallback_v5', 'persistence_threshold': float(thr_pers), 'n_obj_bars': int(len(bars)), 'n_selected_bars': int(len(selected_bars)), 'fallback_seed_thr': float(thr_f)}
        return (obj_f, shd_f, lbl_f, meta_f, debug)
    debug = {'mode': 'persistent_ptl_physical_shadow', 'persistence_threshold': float(thr_pers), 'n_obj_bars': int(len(bars)), 'n_selected_bars': int(len(selected_bars))}
    return (obj_inst, shd_inst, labels, meta, debug)

def enhance_fls_fan_copula_ptl(img_u8: np.ndarray, nlm_h: int=16, n_thresh: int=12, keep_quantile: float=0.97, save_debug: bool=False, vis_num_slices: int=5, meters_per_pixel: float=None, topo_params: Optional[Dict]=None):
    topo_params = {} if topo_params is None else dict(topo_params)
    h, w = img_u8.shape
    sonar_origin_cx = w / 2.0
    sonar_origin_cy = float(h - 1)
    mask = base_v5.make_fan_mask(img_u8, thr=1)
    eq = base_v5.range_equalize_radial(img_u8, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, smooth_ksize=41)
    den = cv2.fastNlMeansDenoising(np.clip(eq, 0, 255).astype(np.uint8), None, h=nlm_h, templateWindowSize=7, searchWindowSize=21).astype(np.float32)
    base = base_v5.clahe_masked(den, mask, clipLimit=2.0, tileGridSize=(8, 8))
    grad_outward = base_v5.compute_directional_gradients(base, cx=sonar_origin_cx, cy=sonar_origin_cy)
    grad_pos = np.clip(grad_outward, 0, None)
    grad_neg = np.clip(-grad_outward, 0, None)
    grad_pos = grad_pos / (np.max(grad_pos) + 1e-06)
    grad_neg = grad_neg / (np.max(grad_neg) + 1e-06)
    base01 = np.clip(base / 255.0, 0.0, 1.0)
    obj_scale = base_v5.build_scale_aware_params(meters_per_pixel=meters_per_pixel, fg_size_px=7, bg_size_px=51, lateral_radius_px=3, min_dist_px=3.0, max_dist_px=15.0, fg_size_m=0.2 if meters_per_pixel else None, bg_size_m=1.5 if meters_per_pixel else None, lateral_radius_m=0.08 if meters_per_pixel else None, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.6 if meters_per_pixel else None)
    shd_scale = base_v5.build_scale_aware_params(meters_per_pixel=meters_per_pixel, fg_size_px=9, bg_size_px=obj_scale['bg_size'], lateral_radius_px=obj_scale['lateral_radius'], min_dist_px=obj_scale['min_dist_base'], max_dist_px=obj_scale['max_dist_base'], fg_size_m=0.24 if meters_per_pixel else None, bg_size_m=1.5 if meters_per_pixel else None, lateral_radius_m=0.08 if meters_per_pixel else None, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.6 if meters_per_pixel else None)
    shared_copula_cfg = {'fg_size': obj_scale['fg_size'], 'bg_size': obj_scale['bg_size'], 'n_thresh': int(n_thresh), 'angle_bins': 8, 'angle_width_deg': 60.0, 'threshold_mode': 'quantile', 'threshold_q_low': 0.55, 'threshold_q_high': 0.995, 'active_q_u': 0.72, 'active_q_v': 0.72, 'min_active_points': 48, 'max_fit_points': 512, 'theta_floor': 0.18, 'tau_power': 1.0}
    shared_copula_cfg.update(_extract_prefixed_params(topo_params, 'copula_'))
    obj_copula_cfg = dict(shared_copula_cfg)
    obj_copula_cfg.update(_extract_prefixed_params(topo_params, 'obj_copula_'))
    shd_copula_cfg = dict(shared_copula_cfg)
    shd_copula_cfg['fg_size'] = shd_scale['fg_size']
    shd_copula_cfg['bg_size'] = shd_scale['bg_size']
    shd_copula_cfg.update(_extract_prefixed_params(topo_params, 'shd_copula_'))
    po_obj, slices_obj, obj_copula_debug = copula_directional_field(base, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, look_inward=False, save_debug=save_debug, vis_num_slices=vis_num_slices, **obj_copula_cfg)
    inverted_base = 255.0 - base
    po_shd, slices_shd, shd_copula_debug = copula_directional_field(inverted_base, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, look_inward=True, save_debug=save_debug, vis_num_slices=vis_num_slices, **shd_copula_cfg)
    shared_saliency_cfg = {'persistence_mode': 'mad', 'persistence_lam': 1.0, 'keep_mass': 0.9, 'topk_bars': 64, 'connectivity': 8, 'closing_ksize': 3, 'use_shape_gate': False, 'blur_sigma': 0.6, 'rescale_quantile': 0.995, 'ptl_min_score': 0.03, 'ptl_score_sigma': 0.15, 'ptl_connectivity': 8}
    shared_saliency_cfg.update(_extract_prefixed_params(topo_params, 'saliency_'))
    obj_saliency_cfg = dict(shared_saliency_cfg)
    obj_saliency_cfg.setdefault('min_birth', 0.06)
    obj_saliency_cfg.setdefault('min_persistence', 0.025)
    obj_saliency_cfg.setdefault('min_area', max(10, int(round((0.03 / meters_per_pixel) ** 2))) if meters_per_pixel else 10)
    obj_saliency_cfg.setdefault('max_area_frac', 0.2)
    obj_saliency_cfg.setdefault('essential_tau_ratio', 0.58)
    obj_saliency_cfg.update(_extract_prefixed_params(topo_params, 'obj_saliency_'))
    shd_saliency_cfg = dict(shared_saliency_cfg)
    shd_saliency_cfg.setdefault('min_birth', 0.05)
    shd_saliency_cfg.setdefault('min_persistence', 0.02)
    shd_saliency_cfg.setdefault('min_area', max(8, int(round((0.025 / meters_per_pixel) ** 2))) if meters_per_pixel else 8)
    shd_saliency_cfg.setdefault('max_area_frac', 0.22)
    shd_saliency_cfg.setdefault('essential_tau_ratio', 0.55)
    shd_saliency_cfg.update(_extract_prefixed_params(topo_params, 'shd_saliency_'))
    obj_score_raw, obj_saliency_meta, obj_saliency_debug = build_persistent_ptl_saliency_map(po_obj, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, **obj_saliency_cfg)
    shd_score_raw, shd_saliency_meta, shd_saliency_debug = build_persistent_ptl_saliency_map(po_shd, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, **shd_saliency_cfg)
    obj_soft = base_v5._soft_grad_modulation(obj_score_raw, grad_pos, alpha=0.3)
    shd_soft = base_v5._soft_grad_modulation(shd_score_raw, grad_neg, alpha=0.3)
    metric_ray_kwargs = {'meters_per_pixel': meters_per_pixel, 'min_dist_m': 0.12 if meters_per_pixel else None, 'max_dist_m': 0.6 if meters_per_pixel else None, 'lateral_radius_m': 0.08 if meters_per_pixel else None}
    coupled_shd_0 = base_v5.search_map_along_ray(shd_soft, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=+1, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=obj_scale['lateral_radius'], weighted=True, **metric_ray_kwargs)
    dipole_obj_0 = np.sqrt(np.clip(obj_soft * coupled_shd_0, 0, 1))
    coupled_obj_ahead = base_v5.search_map_along_ray(dipole_obj_0, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=-1, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=obj_scale['lateral_radius'], weighted=True, **metric_ray_kwargs)
    dipole_shd_1 = np.clip(shd_soft * coupled_obj_ahead, 0, 1)
    coupled_shd_1 = base_v5.search_map_along_ray(dipole_shd_1, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=+1, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=obj_scale['lateral_radius'], weighted=True, **metric_ray_kwargs)
    dipole_obj_1 = np.sqrt(np.clip(obj_soft * coupled_shd_1, 0, 1))
    stage35_params = {k: v for k, v in topo_params.items() if not (k.startswith('copula_') or k.startswith('obj_copula_') or k.startswith('shd_copula_') or k.startswith('saliency_') or k.startswith('obj_saliency_') or k.startswith('shd_saliency_'))}
    stage35_params.setdefault('base01', base01)
    stage35_params.setdefault('min_area', max(12, int(round((0.03 / meters_per_pixel) ** 2))) if meters_per_pixel else 30)
    stage35_params.setdefault('shadow_min_area', max(10, int(round((0.025 / meters_per_pixel) ** 2))) if meters_per_pixel else 20)
    stage35_params.setdefault('min_dist_base', obj_scale['min_dist_base'])
    stage35_params.setdefault('max_dist_base', obj_scale['max_dist_base'])
    obj_inst, shd_inst, inst_labels, inst_meta, inst_debug = refine_by_persistent_ptl(dipole_obj_1=dipole_obj_1, dipole_shd_1=dipole_shd_1, mask=mask, cx=sonar_origin_cx, cy=sonar_origin_cy, **stage35_params)
    final_obj_score, _ = base_v5.suppress_scores(obj_inst if obj_inst.max() > 0 else dipole_obj_1, mask, sigma=2.0, quantile=keep_quantile)
    final_shd_score, _ = base_v5.suppress_scores(shd_inst if shd_inst.max() > 0 else dipole_shd_1, mask, sigma=2.0, quantile=keep_quantile)
    enh = base01 + 0.6 * final_obj_score * (1.0 - base01) - 0.4 * final_shd_score * base01
    enh = np.clip(enh, 0, 1)
    blur = cv2.GaussianBlur((enh * 255).astype(np.uint8), (0, 0), 1.0).astype(np.float32) / 255.0
    sharp = np.clip(enh + 0.4 * (enh - blur), 0, 1)
    out = (sharp * 255).astype(np.uint8)
    out[~mask] = 0
    debug = {}
    if save_debug:
        to_u8 = lambda x: np.clip(x, 0, 255).astype(np.uint8)
        to_u8_sc = lambda x: np.clip(x * 255, 0, 255).astype(np.uint8)
        lab = inst_labels.astype(np.float32)
        lab_vis = (lab / lab.max() * 255.0).astype(np.uint8) if lab.max() > 0 else lab.astype(np.uint8)
        debug = {'S1_Base': to_u8(base), 'S1_Inverted': to_u8(inverted_base), 'S2_Slices_Highlight': [to_u8_sc(s) for s in slices_obj], 'S2_Slices_Shadow': [to_u8_sc(s) for s in slices_shd], 'S2_Prob_Obj_Raw': po_obj, 'S2_Prob_Shd_Raw': po_shd, 'S2_Obj_Copula_Debug': obj_copula_debug, 'S2_Shd_Copula_Debug': shd_copula_debug, 'S3_Obj_Raw': obj_score_raw, 'S3_Shd_Raw': shd_score_raw, 'S3_Obj_Soft': obj_soft, 'S3_Shd_Soft': shd_soft, 'S3_Coupled_Shd_0': coupled_shd_0, 'S3_Dipole_Obj_0': dipole_obj_0, 'S3_Coupled_Obj_Ahead': coupled_obj_ahead, 'S3_Dipole_Shd_1': dipole_shd_1, 'S3_Coupled_Shd_1': coupled_shd_1, 'S3_Dipole_Obj_1': dipole_obj_1, 'S3_Obj_Topo_Meta': obj_saliency_meta, 'S3_Shd_Topo_Meta': shd_saliency_meta, 'S3_Obj_Topo_Debug': obj_saliency_debug, 'S3_Shd_Topo_Debug': shd_saliency_debug, 'S35_Instance_SeedThr': float(inst_debug.get('persistence_threshold', 0.0)), 'S35_Instance_Labels': lab_vis, 'S35_Obj_Inst': obj_inst, 'S35_Shd_Inst': shd_inst, 'S35_Instance_Meta': inst_meta, 'S35_Debug': inst_debug, 'S3_Score_Obj': final_obj_score, 'S3_Score_Shd': final_shd_score, 'Final': out}
    return (out, debug)
enhance_fls_fan_persistent = enhance_fls_fan_copula_ptl
save_visuals = base_v5.save_visuals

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
