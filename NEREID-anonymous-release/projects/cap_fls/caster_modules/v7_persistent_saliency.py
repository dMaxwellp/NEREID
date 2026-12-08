import os
import glob
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import scipy.ndimage as ndi
from . import v5 as base_v5

def _make_odd(x: int) -> int:
    x = int(max(1, x))
    return x if x % 2 == 1 else x + 1

def _circ_diff_deg(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 360.0
    return min(d, 360.0 - d)

def _safe_quantile(vals: np.ndarray, q: float, default: float=0.0) -> float:
    vals = np.asarray(vals)
    if vals.size == 0:
        return float(default)
    return float(np.quantile(vals, q))

def _connected_component_from_seed(binary: np.ndarray, seed_xy: Tuple[int, int], connectivity: int=8) -> np.ndarray:
    h, w = binary.shape
    y, x = (int(seed_xy[0]), int(seed_xy[1]))
    if y < 0 or y >= h or x < 0 or (x >= w):
        return np.zeros_like(binary, dtype=bool)
    if not binary[y, x]:
        return np.zeros_like(binary, dtype=bool)
    if connectivity == 8:
        n, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    else:
        structure = ndi.generate_binary_structure(2, 1)
        labels, n = ndi.label(binary.astype(bool), structure=structure)
        n += 1
    if n <= 1:
        return np.zeros_like(binary, dtype=bool)
    lid = int(labels[y, x])
    if lid <= 0:
        return np.zeros_like(binary, dtype=bool)
    return labels == lid

class _UFH0:

    def __init__(self, n: int):
        self.parent = np.full((n,), -1, dtype=np.int32)
        self.size = np.zeros((n,), dtype=np.int32)
        self.birth = np.zeros((n,), dtype=np.float32)
        self.creator = np.full((n,), -1, dtype=np.int32)
        self.birth_rank = np.full((n,), np.iinfo(np.int32).max, dtype=np.int32)

    def make_set(self, x: int, birth: float, creator: int, birth_rank: int):
        self.parent[x] = x
        self.size[x] = 1
        self.birth[x] = float(birth)
        self.creator[x] = int(creator)
        self.birth_rank[x] = int(birth_rank)

    def is_active(self, x: int) -> bool:
        return self.parent[x] >= 0

    def find(self, x: int) -> int:
        p = x
        while self.parent[p] != p:
            p = self.parent[p]
        while self.parent[x] != x:
            nxt = self.parent[x]
            self.parent[x] = p
            x = nxt
        return p

    def _older(self, a: int, b: int) -> int:
        ba, bb = (float(self.birth[a]), float(self.birth[b]))
        if ba > bb:
            return a
        if bb > ba:
            return b
        ra, rb = (int(self.birth_rank[a]), int(self.birth_rank[b]))
        if ra < rb:
            return a
        if rb < ra:
            return b
        ca, cb = (int(self.creator[a]), int(self.creator[b]))
        return a if ca <= cb else b

    def union_keep_root(self, root_keep: int, root_merge: int):
        root_keep = self.find(root_keep)
        root_merge = self.find(root_merge)
        if root_keep == root_merge:
            return root_keep
        self.parent[root_merge] = root_keep
        self.size[root_keep] += self.size[root_merge]
        return root_keep

def compute_h0_persistence_unionfind(score: np.ndarray, mask: np.ndarray, connectivity: int=8, essential_death: float=0.0, min_birth: float=0.0, process_floor: Optional[float]=None, return_debug: bool=False) -> Tuple[List[Dict], Optional[Dict]]:
    score = np.asarray(score, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    assert score.ndim == 2 and mask.ndim == 2 and (score.shape == mask.shape)
    h, w = score.shape
    n = h * w
    flat_score = score.reshape(-1)
    flat_mask = mask.reshape(-1)
    if process_floor is None:
        valid_idx = np.flatnonzero(flat_mask)
    else:
        floor = float(process_floor)
        valid_idx = np.flatnonzero(flat_mask & (flat_score >= floor))
        essential_death = max(float(essential_death), floor)
    if valid_idx.size == 0:
        return ([], {'h': h, 'w': w, 'n_valid': 0} if return_debug else None)
    order = valid_idx[np.lexsort((valid_idx, -flat_score[valid_idx]))]
    uf = _UFH0(n)
    active = np.zeros((n,), dtype=bool)
    if connectivity == 8:
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    elif connectivity == 4:
        offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    else:
        raise ValueError('connectivity must be 4 or 8')
    bars: List[Dict] = []
    for birth_rank, p in enumerate(order):
        y = p // w
        x = p % w
        val = float(flat_score[p])
        uf.make_set(int(p), birth=val, creator=int(p), birth_rank=birth_rank)
        active[p] = True
        neighbor_roots = []
        for dy, dx in offsets:
            yy = y + dy
            xx = x + dx
            if yy < 0 or yy >= h or xx < 0 or (xx >= w):
                continue
            q = yy * w + xx
            if not flat_mask[q] or not active[q]:
                continue
            rq = uf.find(int(q))
            neighbor_roots.append(rq)
        if not neighbor_roots:
            continue
        roots = [uf.find(int(p))] + list(dict.fromkeys(neighbor_roots))
        survivor = roots[0]
        for r in roots[1:]:
            survivor = uf._older(survivor, r)
        merge_set = []
        seen = set()
        for r in roots:
            rr = uf.find(r)
            if rr == survivor or rr in seen:
                continue
            seen.add(rr)
            merge_set.append(rr)
        for young in merge_set:
            b = float(uf.birth[young])
            d = float(val)
            if b >= float(min_birth):
                bars.append({'birth': b, 'death': d, 'persistence': float(max(0.0, b - d)), 'creator_flat': int(uf.creator[young]), 'creator_xy': (int(uf.creator[young] // w), int(uf.creator[young] % w)), 'size_at_death': int(uf.size[young]), 'essential': False})
            uf.union_keep_root(survivor, young)
    seen_roots = set()
    for p in order:
        r = uf.find(int(p))
        if r in seen_roots:
            continue
        seen_roots.add(r)
        b = float(uf.birth[r])
        d = float(essential_death)
        if b >= float(min_birth):
            bars.append({'birth': b, 'death': d, 'persistence': float(max(0.0, b - d)), 'creator_flat': int(uf.creator[r]), 'creator_xy': (int(uf.creator[r] // w), int(uf.creator[r] % w)), 'size_at_death': int(uf.size[r]), 'essential': True})
    bars.sort(key=lambda z: (z['persistence'], z['birth']), reverse=True)
    debug = None
    if return_debug:
        debug = {'h': h, 'w': w, 'n_valid': int(valid_idx.size), 'n_bars': int(len(bars)), 'process_floor': None if process_floor is None else float(process_floor)}
    return (bars, debug)

def reconstruct_persistent_instance(score: np.ndarray, creator_xy: Tuple[int, int], death: float, birth: float, mask: Optional[np.ndarray]=None, eta: float=0.2, connectivity: int=8, closing_ksize: int=0, min_tau: Optional[float]=None, max_tau: Optional[float]=None, force_include_creator: bool=True) -> Tuple[np.ndarray, float]:
    score = np.asarray(score, dtype=np.float32)
    h, w = score.shape
    y, x = (int(creator_xy[0]), int(creator_xy[1]))
    if y < 0 or y >= h or x < 0 or (x >= w):
        return (np.zeros_like(score, dtype=bool), float(death))
    if mask is None:
        m = np.ones_like(score, dtype=bool)
    else:
        m = np.asarray(mask, dtype=bool)
        if m.shape != score.shape:
            raise ValueError('mask shape must equal score shape')
    if not m[y, x]:
        return (np.zeros_like(score, dtype=bool), float(death))
    b = float(birth)
    d = float(death)
    tau = d + float(eta) * max(0.0, b - d)
    if min_tau is not None:
        tau = max(float(min_tau), tau)
    if max_tau is not None:
        tau = min(float(max_tau), tau)
    tau = min(tau, float(score[y, x]))
    binary = (score >= tau) & m
    if force_include_creator:
        binary[y, x] = True
    if closing_ksize and int(closing_ksize) > 1:
        ksz = _make_odd(closing_ksize)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        binary &= m
        if force_include_creator:
            binary[y, x] = True
    region = _connected_component_from_seed(binary, (y, x), connectivity=connectivity)
    region &= m
    return (region.astype(bool), float(tau))

def select_signal_bars(bars: List[Dict], mode: str='mad', lam: float=1.0, keep_mass: float=0.9, min_persistence: float=0.02, topk: int=64, keep_essential: bool=True) -> Tuple[List[Dict], float]:
    if len(bars) == 0:
        return ([], float(min_persistence))
    work = [b for b in bars if keep_essential or not b.get('essential', False)]
    if len(work) == 0:
        return ([], float(min_persistence))
    pers = np.array([float(b['persistence']) for b in work], dtype=np.float32)
    if mode == 'mass':
        idx = np.argsort(-pers)
        p2 = pers[idx] ** 2
        csum = np.cumsum(p2)
        total = float(csum[-1]) + 1e-12
        keep_n = int(np.searchsorted(csum, keep_mass * total) + 1)
        keep_n = max(1, min(keep_n, len(work), int(topk)))
        chosen = [work[i] for i in idx[:keep_n] if work[i]['persistence'] >= min_persistence]
        thr = float(work[idx[min(keep_n - 1, len(work) - 1)]]['persistence']) if keep_n > 0 else float(min_persistence)
        return (chosen, thr)
    med = float(np.median(pers))
    mad = float(np.median(np.abs(pers - med))) + 1e-06
    thr = max(float(min_persistence), med + float(lam) * mad)
    chosen = [b for b in work if float(b['persistence']) >= thr]
    if len(chosen) == 0:
        chosen = sorted(work, key=lambda z: z['persistence'], reverse=True)[:min(int(topk), len(work))]
        chosen = [b for b in chosen if float(b['persistence']) >= float(min_persistence)]
    chosen = sorted(chosen, key=lambda z: (z['persistence'], z['birth']), reverse=True)[:int(topk)]
    return (chosen, float(thr))

def _region_shape_stats(region: np.ndarray, r_map: np.ndarray, theta_map: np.ndarray) -> Dict[str, float]:
    ys, xs = np.nonzero(region)
    if ys.size == 0:
        return {'area': 0.0, 'compactness': 0.0, 'anisotropy': np.inf, 'theta_span_deg': 360.0, 'euler': 0.0}
    area = float(ys.size)
    reg_u8 = region.astype(np.uint8)
    contours, _ = cv2.findContours(reg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = 0.0
    for c in contours:
        perimeter += float(cv2.arcLength(c, True))
    compactness = float(4.0 * np.pi * area / (perimeter * perimeter + 1e-06))
    coords = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    if coords.shape[0] >= 3:
        cov = np.cov(coords.T)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.sort(np.maximum(eigvals, 1e-08))[::-1]
        anisotropy = float(eigvals[0] / eigvals[1])
    else:
        anisotropy = np.inf
    th = theta_map[region]
    if th.size <= 1:
        theta_span = 0.0
    else:
        th = np.sort(th)
        diffs = np.diff(np.concatenate([th, th[:1] + 360.0]))
        largest_gap = float(np.max(diffs))
        theta_span = float(max(0.0, 360.0 - largest_gap))
    filled = ndi.binary_fill_holes(region)
    holes = filled & ~region
    n_holes, hole_labels = cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)
    holes_count = max(0, int(n_holes - 1))
    euler = float(1 - holes_count)
    return {'area': area, 'compactness': compactness, 'anisotropy': anisotropy, 'theta_span_deg': theta_span, 'euler': euler}

def shape_stat_test(region: np.ndarray, r_map: np.ndarray, theta_map: np.ndarray, min_area: int=30, max_theta_span_deg: float=35.0, min_compactness: float=0.015, max_anisotropy: float=50.0, require_euler_one: bool=True) -> Tuple[bool, Dict[str, float]]:
    stats = _region_shape_stats(region, r_map, theta_map)
    passed = True
    if stats['area'] < float(min_area):
        passed = False
    if stats['theta_span_deg'] > float(max_theta_span_deg):
        passed = False
    if stats['compactness'] < float(min_compactness):
        passed = False
    if np.isfinite(stats['anisotropy']) and stats['anisotropy'] > float(max_anisotropy):
        passed = False
    if require_euler_one and abs(stats['euler'] - 1.0) > 1e-06:
        passed = False
    return (bool(passed), stats)

def _prepare_polar_cache(mask: np.ndarray, cx: float, cy: float, angle_bins_inst: int=180) -> Dict[str, np.ndarray]:
    h, w = mask.shape
    Y, X = np.mgrid[:h, :w]
    dx = X - cx
    dy = Y - cy
    r = np.hypot(dx, dy).astype(np.float32)
    theta = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    bin_w = 360.0 / float(angle_bins_inst)
    theta_bin = np.floor(theta / bin_w).astype(np.int32)
    theta_bin = np.clip(theta_bin, 0, angle_bins_inst - 1)
    flat_mask = mask.reshape(-1).astype(bool)
    theta_bin_flat = theta_bin.reshape(-1)
    bin_to_idx = []
    for b in range(angle_bins_inst):
        idx = np.flatnonzero((theta_bin_flat == b) & flat_mask)
        bin_to_idx.append(idx)
    return {'r': r, 'theta': theta, 'theta_bin': theta_bin, 'r_flat': r.reshape(-1), 'theta_flat': theta.reshape(-1), 'theta_bin_flat': theta_bin_flat, 'mask_flat': flat_mask, 'bin_to_idx': bin_to_idx, 'angle_bins_inst': int(angle_bins_inst), 'bin_w': float(bin_w)}

def _build_shadow_band_from_region(region: np.ndarray, polar_cache: Dict[str, np.ndarray], min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, angle_pad_bins: int=1) -> Tuple[np.ndarray, Dict]:
    h, w = region.shape
    pix = np.flatnonzero(region.reshape(-1))
    if pix.size == 0:
        return (np.zeros((h, w), dtype=bool), {'bins': [], 'r_far_global': 0.0, 'd_mean': 0.0, 'r_band_mean': 0.0})
    r_flat = polar_cache['r_flat']
    thb_flat = polar_cache['theta_bin_flat']
    bins = np.unique(thb_flat[pix])
    angle_bins_inst = int(polar_cache['angle_bins_inst'])
    band_flat = np.zeros((h * w,), dtype=bool)
    d_means = []
    r_far_vals = []
    bins_used = []
    for b in bins:
        b0 = int(max(0, int(b) - int(angle_pad_bins)))
        b1 = int(min(angle_bins_inst - 1, int(b) + int(angle_pad_bins)))
        pix_b = pix[thb_flat[pix] == b]
        if pix_b.size == 0:
            continue
        r_far = float(np.max(r_flat[pix_b]))
        d_min = float(min_dist_base + dist_slope_min * r_far)
        d_max = float(max_dist_base + dist_slope_max * r_far)
        if d_max <= d_min:
            continue
        for bb in range(b0, b1 + 1):
            idx_all = polar_cache['bin_to_idx'][bb]
            if idx_all.size == 0:
                continue
            rb = r_flat[idx_all]
            sel = (rb >= r_far + d_min) & (rb <= r_far + d_max)
            cand = idx_all[sel]
            if cand.size > 0:
                band_flat[cand] = True
        bins_used.append(int(b))
        r_far_vals.append(r_far)
        d_means.append(0.5 * (d_min + d_max))
    band = band_flat.reshape(h, w)
    meta = {'bins': bins_used, 'r_far_global': float(max(r_far_vals) if len(r_far_vals) > 0 else 0.0), 'd_mean': float(np.mean(d_means) if len(d_means) > 0 else 0.0), 'r_band_mean': float((max(r_far_vals) if len(r_far_vals) > 0 else 0.0) + (np.mean(d_means) if len(d_means) > 0 else 0.0))}
    return (band, meta)

def match_shadow_by_persistence(obj_region: np.ndarray, obj_bar: Dict, shd_score: np.ndarray, mask: np.ndarray, polar_cache: Dict[str, np.ndarray], eta: float=0.25, angle_pad_bins: int=1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, shadow_min_birth: float=0.03, shadow_min_persistence: float=0.015, shadow_min_area: int=20, sigma_theta_deg: float=6.0, sigma_r: float=10.0, gamma_min: float=0.005, process_floor: Optional[float]=None) -> Tuple[np.ndarray, Dict]:
    band_mask, band_meta = _build_shadow_band_from_region(obj_region, polar_cache, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, angle_pad_bins=angle_pad_bins)
    band_mask &= np.asarray(mask, dtype=bool)
    if band_mask.sum() == 0:
        return (np.zeros_like(obj_region, dtype=bool), {'accepted': False, 'reason': 'empty_shadow_band', 'shadow_support': 0.0})
    shd_bars, _ = compute_h0_persistence_unionfind(shd_score, band_mask, connectivity=8, essential_death=0.0, min_birth=shadow_min_birth, process_floor=process_floor, return_debug=False)
    if len(shd_bars) == 0:
        return (np.zeros_like(obj_region, dtype=bool), {'accepted': False, 'reason': 'no_shadow_bars', 'shadow_support': 0.0})
    obj_cy, obj_cx = obj_bar['creator_xy']
    theta_map = polar_cache['theta']
    r_map = polar_cache['r']
    theta_obj = float(theta_map[obj_cy, obj_cx])
    r_target = float(band_meta['r_band_mean'])
    best = None
    for sbar in shd_bars:
        if float(sbar['persistence']) < float(shadow_min_persistence):
            continue
        region_s, tau_s = reconstruct_persistent_instance(shd_score, sbar['creator_xy'], sbar['death'], sbar['birth'], mask=band_mask, eta=eta, connectivity=8, closing_ksize=3, min_tau=shadow_min_birth)
        area_s = int(region_s.sum())
        if area_s < int(shadow_min_area):
            continue
        sy, sx = sbar['creator_xy']
        theta_s = float(theta_map[sy, sx])
        r_s = float(r_map[sy, sx])
        dtheta = _circ_diff_deg(theta_obj, theta_s)
        dr = abs(r_s - r_target)
        spatial = float(np.exp(-0.5 * (dtheta / max(1e-06, sigma_theta_deg)) ** 2 - 0.5 * (dr / max(1e-06, sigma_r)) ** 2))
        support = float(np.median(shd_score[region_s])) if area_s > 0 else 0.0
        gamma = float(sbar['persistence'] * support * spatial)
        cand = {'region': region_s, 'tau': float(tau_s), 'shadow_bar': sbar, 'area': area_s, 'spatial': spatial, 'support': support, 'gamma': gamma, 'dtheta': float(dtheta), 'dr': float(dr), 'band_meta': band_meta}
        if best is None or cand['gamma'] > best['gamma']:
            best = cand
    if best is None or best['gamma'] < float(gamma_min):
        vals = shd_score[band_mask]
        vals = vals[vals > 1e-06]
        fallback_support = _safe_quantile(vals, 0.95, default=0.0)
        return (band_mask.astype(bool), {'accepted': fallback_support > 0.05, 'reason': 'shadow_fallback_band_support', 'shadow_support': float(fallback_support), 'gamma': float(fallback_support), 'band_meta': band_meta})
    info = {'accepted': True, 'reason': 'persistent_shadow_matched', 'shadow_support': float(best['support']), 'gamma': float(best['gamma']), 'tau': float(best['tau']), 'shadow_persistence': float(best['shadow_bar']['persistence']), 'shadow_birth': float(best['shadow_bar']['birth']), 'shadow_death': float(best['shadow_bar']['death']), 'shadow_area': int(best['area']), 'spatial': float(best['spatial']), 'dtheta': float(best['dtheta']), 'dr': float(best['dr']), 'band_meta': best['band_meta']}
    return (best['region'].astype(bool), info)

def match_shadow_by_band_quantile(obj_region: np.ndarray, obj_bar: Dict, shd_score: np.ndarray, mask: np.ndarray, polar_cache: Dict[str, np.ndarray], angle_pad_bins: int=1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, shadow_min_area: int=20, shadow_support_min: float=0.05, shadow_q: float=0.8, closing_ksize: int=3) -> Tuple[np.ndarray, Dict]:
    del obj_bar
    band_mask, band_meta = _build_shadow_band_from_region(obj_region, polar_cache, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, angle_pad_bins=angle_pad_bins)
    band_mask &= np.asarray(mask, dtype=bool)
    if not np.any(band_mask):
        return (np.zeros_like(obj_region, dtype=bool), {'accepted': False, 'reason': 'empty_shadow_band', 'shadow_support': 0.0, 'band_meta': band_meta})
    vals = np.asarray(shd_score, dtype=np.float32)[band_mask]
    vals = vals[np.isfinite(vals) & (vals > 1e-06)]
    if vals.size == 0:
        return (np.zeros_like(obj_region, dtype=bool), {'accepted': False, 'reason': 'empty_shadow_values', 'shadow_support': 0.0, 'band_meta': band_meta})
    thr = max(float(shadow_support_min), float(np.quantile(vals, float(shadow_q))))
    cand = band_mask & (np.asarray(shd_score, dtype=np.float32) >= thr)
    if closing_ksize and int(closing_ksize) > 1:
        ksz = _make_odd(closing_ksize)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, ker).astype(bool) & band_mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    best = None
    for lab in range(1, int(n)):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < int(shadow_min_area):
            continue
        region = labels == lab
        support = float(np.quantile(np.asarray(shd_score, dtype=np.float32)[region], 0.8))
        score = support * float(np.sqrt(max(1, area)))
        if best is None or score > best[0]:
            best = (score, region, support, area)
    if best is None:
        fallback_support = _safe_quantile(vals, 0.95, default=0.0)
        return (band_mask.astype(bool), {'accepted': fallback_support >= float(shadow_support_min), 'reason': 'band_support_no_component', 'shadow_support': float(fallback_support), 'gamma': float(fallback_support), 'threshold': float(thr), 'band_meta': band_meta})
    _, region, support, area = best
    return (region.astype(bool), {'accepted': support >= float(shadow_support_min), 'reason': 'band_quantile_shadow_matched', 'shadow_support': float(support), 'gamma': float(support), 'threshold': float(thr), 'shadow_area': int(area), 'band_meta': band_meta})

def build_persistent_saliency_map(prob_map: np.ndarray, mask: np.ndarray, cx: float, cy: float, min_birth: float=0.05, persistence_mode: str='mad', persistence_lam: float=1.0, keep_mass: float=0.9, min_persistence: float=0.02, topk_bars: int=64, keep_essential: bool=True, eta: float=0.2, connectivity: int=8, closing_ksize: int=3, min_area: int=8, max_area_frac: float=0.22, use_shape_gate: bool=False, max_theta_span_deg: float=50.0, min_compactness: float=0.005, max_anisotropy: float=120.0, require_euler_one: bool=False, essential_tau_ratio: float=0.55, blur_sigma: float=0.6, rescale_quantile: float=0.995) -> Tuple[np.ndarray, List[Dict], Dict]:
    score = np.asarray(prob_map, dtype=np.float32)
    score = np.clip(score, 0.0, 1.0)
    m = np.asarray(mask, dtype=bool)
    h, w = score.shape
    if score.shape != m.shape:
        raise ValueError('prob_map and mask must have the same shape')
    polar_cache = _prepare_polar_cache(m, cx=cx, cy=cy, angle_bins_inst=180)
    theta_map = polar_cache['theta']
    r_map = polar_cache['r']
    mask_area = int(np.count_nonzero(m))
    bars, _ = compute_h0_persistence_unionfind(score, m, connectivity=connectivity, essential_death=0.0, min_birth=min_birth, return_debug=False)
    selected_bars, thr_pers = select_signal_bars(bars, mode=persistence_mode, lam=persistence_lam, keep_mass=keep_mass, min_persistence=min_persistence, topk=topk_bars, keep_essential=keep_essential)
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
        region, tau = reconstruct_persistent_instance(score, creator_xy=bar['creator_xy'], death=bar['death'], birth=bar['birth'], mask=m, eta=eta, connectivity=connectivity, closing_ksize=closing_ksize, min_tau=min_tau_local, force_include_creator=True)
        area = int(np.count_nonzero(region))
        if area < int(min_area):
            continue
        if area > int(max(1, round(float(max_area_frac) * float(mask_area)))):
            continue
        if use_shape_gate:
            shape_ok, shape_stats = shape_stat_test(region, r_map, theta_map, min_area=min_area, max_theta_span_deg=max_theta_span_deg, min_compactness=min_compactness, max_anisotropy=max_anisotropy, require_euler_one=require_euler_one)
            if not shape_ok:
                continue
        else:
            shape_stats = _region_shape_stats(region, r_map, theta_map)
        denom = max(1e-06, float(bar['birth']) - float(tau))
        local = np.zeros((h, w), dtype=np.float32)
        local_vals = np.clip((score[region] - float(tau)) / denom, 0.0, 1.0)
        p = float(bar['persistence'])
        creator_y, creator_x = bar['creator_xy']
        creator_val = float(score[creator_y, creator_x])
        weight_pers = float(p / (p + max(1e-06, thr_pers)))
        weight_birth = float(np.clip(0.5 + 0.5 * creator_val, 0.0, 1.0))
        weight = float(np.clip(weight_pers * weight_birth, 0.0, 1.0))
        local[region] = weight * local_vals
        saliency = np.maximum(saliency, local)
        next_id += 1
        unlabeled = region & (label_map == 0)
        label_map[unlabeled] = np.uint16(next_id)
        meta.append({'id': int(next_id), 'creator_xy': tuple((int(v) for v in bar['creator_xy'])), 'birth': float(bar['birth']), 'death': float(bar['death']), 'persistence': float(bar['persistence']), 'tau': float(tau), 'area': int(area), 'weight': float(weight), 'essential': bool(bar.get('essential', False)), 'shape': shape_stats})
    saliency[~m] = 0.0
    if blur_sigma and float(blur_sigma) > 0:
        saliency = cv2.GaussianBlur(saliency, (0, 0), float(blur_sigma)).astype(np.float32)
        saliency[~m] = 0.0
    vals = saliency[m]
    if vals.size > 0:
        peak = _safe_quantile(vals, float(rescale_quantile), default=float(vals.max()))
        if peak > 1e-06:
            saliency = np.clip(saliency / float(peak), 0.0, 1.0)
    saliency[~m] = 0.0
    debug = {'persistence_threshold': float(thr_pers), 'n_bars': int(len(bars)), 'n_selected_bars': int(len(selected_bars)), 'n_used_bars': int(len(meta)), 'label_map': label_map, 'meta': meta}
    return (saliency.astype(np.float32), meta, debug)

def refine_by_persistent_topology(dipole_obj_1: np.ndarray, dipole_shd_1: np.ndarray, mask: np.ndarray, cx: float, cy: float, obj_min_birth: float=0.05, persistence_mode: str='mad', persistence_lam: float=1.0, persistence_keep_mass: float=0.9, obj_min_persistence: float=0.02, topk_bars: int=48, keep_essential: bool=True, eta_reconstruct_obj: float=0.2, eta_reconstruct_shd: float=0.25, closing_ksize_obj: int=3, connectivity: int=8, min_area: int=30, max_overlap_frac: float=0.6, use_shape_test: bool=True, max_theta_span_deg: float=35.0, min_compactness: float=0.015, max_anisotropy: float=50.0, require_euler_one: bool=True, use_shadow_persistence: bool=True, angle_bins_inst: int=180, angle_pad_bins: int=1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, shadow_min_birth: float=0.03, shadow_min_persistence: float=0.015, shadow_min_area: int=20, shadow_support_min: float=0.05, sigma_theta_deg: float=6.0, sigma_r: float=10.0, gamma_min: float=0.005, h0_process_floor_obj: Optional[float]=None, h0_process_floor_shd: Optional[float]=None, shadow_match_mode: str='persistence', fallback_mode: str='v5', fallback_to_v5: bool=True):
    obj_score = np.asarray(dipole_obj_1, dtype=np.float32)
    shd_score = np.asarray(dipole_shd_1, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    h, w = obj_score.shape
    polar_cache = _prepare_polar_cache(m, cx=cx, cy=cy, angle_bins_inst=angle_bins_inst)
    bars, _ = compute_h0_persistence_unionfind(obj_score, m, connectivity=connectivity, essential_death=0.0, min_birth=obj_min_birth, process_floor=h0_process_floor_obj, return_debug=False)
    selected_bars, thr_pers = select_signal_bars(bars, mode=persistence_mode, lam=persistence_lam, keep_mass=persistence_keep_mass, min_persistence=obj_min_persistence, topk=topk_bars, keep_essential=keep_essential)
    labels = np.zeros((h, w), dtype=np.uint16)
    obj_inst = np.zeros((h, w), dtype=np.float32)
    shd_inst = np.zeros((h, w), dtype=np.float32)
    meta: List[Dict] = []
    next_id = 0
    theta_map = polar_cache['theta']
    r_map = polar_cache['r']
    for bar in selected_bars:
        region, tau_obj = reconstruct_persistent_instance(obj_score, creator_xy=bar['creator_xy'], death=bar['death'], birth=bar['birth'], mask=m, eta=eta_reconstruct_obj, connectivity=connectivity, closing_ksize=closing_ksize_obj, min_tau=obj_min_birth)
        area = int(region.sum())
        if area < int(min_area):
            continue
        overlap_frac = float((labels[region] > 0).sum()) / float(max(1, area))
        if overlap_frac > float(max_overlap_frac):
            continue
        if use_shape_test:
            shape_ok, shape_stats = shape_stat_test(region, r_map, theta_map, min_area=min_area, max_theta_span_deg=max_theta_span_deg, min_compactness=min_compactness, max_anisotropy=max_anisotropy, require_euler_one=require_euler_one)
            if not shape_ok:
                continue
        else:
            shape_stats = _region_shape_stats(region, r_map, theta_map)
        mode = str(shadow_match_mode).lower()
        if not use_shadow_persistence:
            mode = 'none'
        if mode == 'persistence':
            shadow_region, shadow_info = match_shadow_by_persistence(region, bar, shd_score, m, polar_cache, eta=eta_reconstruct_shd, angle_pad_bins=angle_pad_bins, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, shadow_min_birth=shadow_min_birth, shadow_min_persistence=shadow_min_persistence, shadow_min_area=shadow_min_area, sigma_theta_deg=sigma_theta_deg, sigma_r=sigma_r, gamma_min=gamma_min, process_floor=h0_process_floor_shd)
            shd_support = float(shadow_info.get('shadow_support', 0.0))
            accepted_shadow = bool(shadow_info.get('accepted', False)) and shd_support >= float(shadow_support_min)
        elif mode == 'band_quantile':
            shadow_region, shadow_info = match_shadow_by_band_quantile(region, bar, shd_score, m, polar_cache, angle_pad_bins=angle_pad_bins, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, shadow_min_area=shadow_min_area, shadow_support_min=shadow_support_min)
            shd_support = float(shadow_info.get('shadow_support', 0.0))
            accepted_shadow = bool(shadow_info.get('accepted', False)) and shd_support >= float(shadow_support_min)
        elif mode == 'hybrid':
            shadow_region, shadow_info = match_shadow_by_band_quantile(region, bar, shd_score, m, polar_cache, angle_pad_bins=angle_pad_bins, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, shadow_min_area=shadow_min_area, shadow_support_min=shadow_support_min)
            shd_support = float(shadow_info.get('shadow_support', 0.0))
            accepted_shadow = bool(shadow_info.get('accepted', False)) and shd_support >= float(shadow_support_min)
            if not accepted_shadow:
                shadow_region, shadow_info = match_shadow_by_persistence(region, bar, shd_score, m, polar_cache, eta=eta_reconstruct_shd, angle_pad_bins=angle_pad_bins, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, shadow_min_birth=shadow_min_birth, shadow_min_persistence=shadow_min_persistence, shadow_min_area=shadow_min_area, sigma_theta_deg=sigma_theta_deg, sigma_r=sigma_r, gamma_min=gamma_min, process_floor=h0_process_floor_shd)
                shd_support = float(shadow_info.get('shadow_support', 0.0))
                accepted_shadow = bool(shadow_info.get('accepted', False)) and shd_support >= float(shadow_support_min)
        else:
            shadow_region = np.zeros_like(region, dtype=bool)
            shadow_info = {'accepted': False, 'reason': 'shadow_matching_disabled', 'shadow_support': 0.0}
            shd_support = 0.0
            accepted_shadow = False
        if not accepted_shadow:
            continue
        next_id += 1
        labels[region] = np.uint16(next_id)
        obj_strength = float(np.median(obj_score[region])) if area > 0 else 0.0
        scale = float(np.sqrt(np.clip(shd_support, 0.0, 1.0)))
        obj_inst[region] = np.maximum(obj_inst[region], obj_score[region] * scale)
        if shadow_region.any():
            shd_inst[shadow_region] = np.maximum(shd_inst[shadow_region], shd_score[shadow_region] * float(np.clip(obj_strength, 0.0, 1.0)))
        meta.append({'id': int(next_id), 'creator_xy': tuple((int(v) for v in bar['creator_xy'])), 'birth': float(bar['birth']), 'death': float(bar['death']), 'persistence': float(bar['persistence']), 'tau_obj': float(tau_obj), 'essential': bool(bar.get('essential', False)), 'area': int(area), 'obj_strength': float(obj_strength), 'shape': shape_stats, 'shadow': shadow_info})
    obj_inst[~m] = 0
    shd_inst[~m] = 0
    labels[~m] = 0
    if len(meta) == 0 and fallback_to_v5 and (str(fallback_mode).lower() in ('v5', 'v5_fast')):
        obj_f, shd_f, lbl_f, meta_f, thr_f = base_v5.refine_by_instances_from_dipole(dipole_obj_1=dipole_obj_1, dipole_shd_1=dipole_shd_1, mask=mask, cx=cx, cy=cy, seed_quantile=0.85, seed_clip=(0.12, 0.6), closing_ksize=5, min_area=min_area, angle_bins_inst=angle_bins_inst, min_dist_base=min_dist_base, max_dist_base=max_dist_base, dist_slope_min=dist_slope_min, dist_slope_max=dist_slope_max, per_bin_q=0.95, support_min=shadow_support_min)
        debug = {'mode': 'fallback_v5', 'persistence_threshold': float(thr_pers), 'n_obj_bars': int(len(bars)), 'n_selected_bars': int(len(selected_bars)), 'fallback_seed_thr': float(thr_f)}
        return (obj_f, shd_f, lbl_f, meta_f, debug)
    if len(meta) == 0 and fallback_to_v5 and (str(fallback_mode).lower() == 'raw_dipole'):
        debug = {'mode': 'fallback_raw_dipole', 'persistence_threshold': float(thr_pers), 'n_obj_bars': int(len(bars)), 'n_selected_bars': int(len(selected_bars))}
        return (np.clip(obj_score, 0.0, 1.0).astype(np.float32), np.clip(shd_score, 0.0, 1.0).astype(np.float32), labels, [{'id': 0, 'source': 'raw_dipole_fallback'}], debug)
    debug = {'mode': 'persistent_topology', 'persistence_threshold': float(thr_pers), 'n_obj_bars': int(len(bars)), 'n_selected_bars': int(len(selected_bars)), 'h0_process_floor_obj': None if h0_process_floor_obj is None else float(h0_process_floor_obj), 'shadow_match_mode': str(shadow_match_mode)}
    return (obj_inst, shd_inst, labels, meta, debug)

def _extract_prefixed_params(src: Dict, prefix: str) -> Dict:
    return {k[len(prefix):]: v for k, v in src.items() if k.startswith(prefix)}

def enhance_fls_fan_persistent(img_u8: np.ndarray, nlm_h: int=16, n_thresh: int=12, tsallis_q: Optional[float]=None, keep_quantile: float=0.97, save_debug: bool=False, vis_num_slices: int=5, topo_params: Optional[Dict]=None):
    del tsallis_q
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
    po_obj, slices_obj = base_v5.pohmt_directional(base, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, fg_size=7, bg_size=51, n_thresh=n_thresh, angle_bins=8, look_inward=False, bg_fixed_thresh=None, save_debug=save_debug, vis_num_slices=vis_num_slices)
    inverted_base = 255.0 - base
    po_shd, slices_shd = base_v5.pohmt_directional(inverted_base, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, fg_size=9, bg_size=51, n_thresh=n_thresh, angle_bins=8, look_inward=True, bg_fixed_thresh=None, save_debug=save_debug, vis_num_slices=vis_num_slices)
    shared_saliency_defaults = {'min_birth': 0.05, 'persistence_mode': 'mad', 'persistence_lam': 1.0, 'keep_mass': 0.9, 'min_persistence': 0.02, 'topk_bars': 64, 'keep_essential': True, 'eta': 0.2, 'connectivity': 8, 'closing_ksize': 3, 'min_area': 8, 'max_area_frac': 0.22, 'use_shape_gate': False, 'max_theta_span_deg': 50.0, 'min_compactness': 0.005, 'max_anisotropy': 120.0, 'require_euler_one': False, 'essential_tau_ratio': 0.55, 'blur_sigma': 0.6, 'rescale_quantile': 0.995}
    shared_saliency_cfg = _extract_prefixed_params(topo_params, 'saliency_')
    obj_saliency_cfg = dict(shared_saliency_defaults)
    obj_saliency_cfg.update(shared_saliency_cfg)
    obj_saliency_cfg.update(_extract_prefixed_params(topo_params, 'obj_saliency_'))
    shd_saliency_cfg = dict(shared_saliency_defaults)
    shd_saliency_cfg.update(shared_saliency_cfg)
    shd_saliency_cfg.update(_extract_prefixed_params(topo_params, 'shd_saliency_'))
    obj_score_raw, obj_saliency_meta, obj_saliency_debug = build_persistent_saliency_map(po_obj, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, **obj_saliency_cfg)
    shd_score_raw, shd_saliency_meta, shd_saliency_debug = build_persistent_saliency_map(po_shd, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, **shd_saliency_cfg)
    obj_soft = base_v5._soft_grad_modulation(obj_score_raw, grad_pos, alpha=0.3)
    shd_soft = base_v5._soft_grad_modulation(shd_score_raw, grad_neg, alpha=0.3)
    coupled_shd_0 = base_v5.search_map_along_ray(shd_soft, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=+1, min_dist_base=3.0, max_dist_base=15.0, dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=3, weighted=True)
    dipole_obj_0 = np.sqrt(np.clip(obj_soft * coupled_shd_0, 0, 1))
    coupled_obj_ahead = base_v5.search_map_along_ray(dipole_obj_0, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=-1, min_dist_base=3.0, max_dist_base=15.0, dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=3, weighted=True)
    dipole_shd_1 = np.clip(shd_soft * coupled_obj_ahead, 0, 1)
    coupled_shd_1 = base_v5.search_map_along_ray(dipole_shd_1, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=+1, min_dist_base=3.0, max_dist_base=15.0, dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=3, weighted=True)
    dipole_obj_1 = np.sqrt(np.clip(obj_soft * coupled_shd_1, 0, 1))
    stage35_params = {k: v for k, v in topo_params.items() if not (k.startswith('saliency_') or k.startswith('obj_saliency_') or k.startswith('shd_saliency_'))}
    obj_inst, shd_inst, inst_labels, inst_meta, inst_debug = refine_by_persistent_topology(dipole_obj_1=dipole_obj_1, dipole_shd_1=dipole_shd_1, mask=mask, cx=sonar_origin_cx, cy=sonar_origin_cy, **stage35_params)
    final_obj_score, _ = base_v5.suppress_scores(obj_inst, mask, sigma=2.0, quantile=keep_quantile)
    final_shd_score, _ = base_v5.suppress_scores(shd_inst, mask, sigma=2.0, quantile=keep_quantile)
    base01 = base / 255.0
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
        if lab.max() > 0:
            lab_vis = (lab / lab.max() * 255.0).astype(np.uint8)
        else:
            lab_vis = lab.astype(np.uint8)
        debug = {'S1_Base': to_u8(base), 'S1_Inverted': to_u8(inverted_base), 'S2_Slices_Highlight': [to_u8_sc(s) for s in slices_obj], 'S2_Slices_Shadow': [to_u8_sc(s) for s in slices_shd], 'S2_Prob_Obj_Raw': po_obj, 'S2_Prob_Shd_Raw': po_shd, 'S3_Obj_Raw': obj_score_raw, 'S3_Shd_Raw': shd_score_raw, 'S3_Obj_Soft': obj_soft, 'S3_Shd_Soft': shd_soft, 'S3_Coupled_Shd_0': coupled_shd_0, 'S3_Dipole_Obj_0': dipole_obj_0, 'S3_Coupled_Obj_Ahead': coupled_obj_ahead, 'S3_Dipole_Shd_1': dipole_shd_1, 'S3_Coupled_Shd_1': coupled_shd_1, 'S3_Dipole_Obj_1': dipole_obj_1, 'S3_Obj_Topo_Meta': obj_saliency_meta, 'S3_Shd_Topo_Meta': shd_saliency_meta, 'S3_Obj_Topo_Debug': obj_saliency_debug, 'S3_Shd_Topo_Debug': shd_saliency_debug, 'S35_Instance_SeedThr': float(inst_debug.get('persistence_threshold', 0.0)), 'S35_Instance_Labels': lab_vis, 'S35_Obj_Inst': obj_inst, 'S35_Shd_Inst': shd_inst, 'S35_Instance_Meta': inst_meta, 'S35_Debug': inst_debug, 'S3_Score_Obj': final_obj_score, 'S3_Score_Shd': final_shd_score, 'Final': out}
    return (out, debug)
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
