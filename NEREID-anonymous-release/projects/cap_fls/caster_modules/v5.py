import os
import numpy as np
import cv2
import scipy.ndimage as ndi

def _largest_connected_component(mask_u8: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n <= 1:
        return mask_u8.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    return labels == idx

def make_fan_mask(img_u8: np.ndarray, thr: int=1) -> np.ndarray:
    m = img_u8 >= thr
    m = ndi.binary_closing(m, structure=np.ones((5, 5))).astype(np.uint8)
    m = _largest_connected_component(m)
    m = ndi.binary_fill_holes(m).astype(bool)
    return m

def range_equalize_radial(img_u8: np.ndarray, mask: np.ndarray, cx: float, cy: float, smooth_ksize: int=41, gain_clip=(0.5, 2.0)) -> np.ndarray:
    img = img_u8.astype(np.float32)
    h, w = img.shape
    Y, X = np.mgrid[:h, :w]
    R = np.hypot(X - cx, Y - cy)
    R_bins = np.round(R).astype(np.int32)
    max_bin = int(R_bins.max()) if R_bins.size > 0 else 0
    valid_mask = mask.astype(bool)
    R_valid = R_bins[valid_mask]
    img_valid = img[valid_mask]
    unique_bins = np.unique(R_valid)
    med = np.full((max_bin + 1,), np.nan, dtype=np.float32)
    for b in unique_bins:
        vals = img_valid[R_valid == b]
        if vals.size > 20:
            med[b] = np.median(vals)
    valid_flags = np.isfinite(med)
    if valid_flags.sum() < 5:
        out = img.copy()
        out[~mask] = 0
        return out
    valid_idx = np.flatnonzero(valid_flags)
    med_interp = np.interp(np.arange(max_bin + 1), valid_idx, med[valid_idx]).astype(np.float32)
    k = smooth_ksize if smooth_ksize % 2 == 1 else smooth_ksize + 1
    med_smooth = cv2.GaussianBlur(med_interp.reshape(-1, 1), (1, k), 0).reshape(-1)
    target = float(np.median(med_smooth))
    gain_curve = target / (med_smooth + 1e-06)
    gain_curve = np.clip(gain_curve, gain_clip[0], gain_clip[1]).astype(np.float32)
    gain_map = gain_curve[R_bins]
    out = img * gain_map
    out[~mask] = 0
    return out

def clahe_masked(img_f32: np.ndarray, mask: np.ndarray, clipLimit=2.0, tileGridSize=(8, 8)) -> np.ndarray:
    img_u8 = np.clip(img_f32, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    out = img_u8.copy()
    out[mask] = clahe.apply(img_u8)[mask]
    return out.astype(np.float32)

def compute_directional_gradients(img_f32: np.ndarray, cx: float, cy: float) -> np.ndarray:
    gx = cv2.Sobel(img_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f32, cv2.CV_32F, 0, 1, ksize=3)
    h, w = img_f32.shape
    Y, X = np.mgrid[:h, :w]
    dx = X - cx
    dy = Y - cy
    norm = np.hypot(dx, dy) + 1e-06
    ux = dx / norm
    uy = dy / norm
    grad_outward = gx * ux + gy * uy
    return grad_outward

def _make_odd(x: int) -> int:
    x = int(max(1, x))
    return x if x % 2 == 1 else x + 1

def metric_to_pixel_size(size_m: float, meters_per_pixel: float, *, min_px: int=1, odd: bool=True) -> int:
    if meters_per_pixel is None or meters_per_pixel <= 0:
        raise ValueError('meters_per_pixel must be positive when metric_to_pixel_size is used.')
    px = int(np.round(float(size_m) / float(meters_per_pixel)))
    px = max(int(min_px), px)
    return _make_odd(px) if odd else px

def build_scale_aware_params(meters_per_pixel: float=None, fg_size_px: int=7, bg_size_px: int=51, lateral_radius_px: int=3, min_dist_px: float=3.0, max_dist_px: float=15.0, fg_size_m: float=None, bg_size_m: float=None, lateral_radius_m: float=None, min_dist_m: float=None, max_dist_m: float=None) -> dict:
    cfg = {'fg_size': int(fg_size_px), 'bg_size': int(bg_size_px), 'lateral_radius': int(lateral_radius_px), 'min_dist_base': float(min_dist_px), 'max_dist_base': float(max_dist_px)}
    if meters_per_pixel is None or meters_per_pixel <= 0:
        return cfg
    if fg_size_m is not None:
        cfg['fg_size'] = metric_to_pixel_size(fg_size_m, meters_per_pixel, min_px=3, odd=True)
    if bg_size_m is not None:
        cfg['bg_size'] = metric_to_pixel_size(bg_size_m, meters_per_pixel, min_px=max(7, cfg['fg_size'] + 4), odd=True)
    cfg['bg_size'] = max(cfg['bg_size'], _make_odd(cfg['fg_size'] + 4))
    if lateral_radius_m is not None:
        cfg['lateral_radius'] = int(max(1, np.round(float(lateral_radius_m) / float(meters_per_pixel))))
    if min_dist_m is not None:
        cfg['min_dist_base'] = float(min_dist_m) / float(meters_per_pixel)
    if max_dist_m is not None:
        cfg['max_dist_base'] = float(max_dist_m) / float(meters_per_pixel)
    return cfg

def build_threshold_candidates(img_f32: np.ndarray, mask: np.ndarray, n_thresh: int, t_min=None, t_max: float=255.0, mode: str='quantile', q_low: float=0.55, q_high: float=0.995) -> np.ndarray:
    vals = np.asarray(img_f32, dtype=np.float32)[np.asarray(mask, dtype=bool)]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.array([0], dtype=np.uint8)
    if t_min is None:
        t_min_f = float(np.mean(vals))
    else:
        t_min_f = float(t_min)
    t_max_f = float(np.clip(t_max, 0.0, 255.0))
    if str(mode).lower() == 'linear':
        t = np.linspace(t_min_f, t_max_f, int(max(1, n_thresh)), dtype=np.float32)
    else:
        q_grid = np.linspace(float(q_low), float(q_high), int(max(1, n_thresh)), dtype=np.float32)
        q_grid = np.clip(q_grid, 0.0, 1.0)
        t = np.quantile(vals, q_grid).astype(np.float32)
        t[0] = max(t[0], t_min_f)
        t[-1] = min(max(t[-1], t_min_f), t_max_f)
        t = np.clip(t, t_min_f, t_max_f)
    return np.unique(np.clip(np.round(t), 0, 255).astype(np.uint8))

def search_map_along_ray(src_map: np.ndarray, cx: float, cy: float, direction: int=+1, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, steps: int=7, lateral_radius: int=3, weighted: bool=True, meters_per_pixel: float=None, min_dist_m: float=None, max_dist_m: float=None, lateral_radius_m: float=None) -> np.ndarray:
    if direction not in (+1, -1):
        raise ValueError('direction must be +1 (outward) or -1 (inward).')
    h, w = src_map.shape
    lat_px = int(lateral_radius)
    if meters_per_pixel is not None and meters_per_pixel > 0 and (lateral_radius_m is not None):
        lat_px = int(max(1, np.round(float(lateral_radius_m) / float(meters_per_pixel))))
    if lat_px > 0:
        ksz = _make_odd(2 * int(lat_px) + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        src = cv2.dilate(src_map.astype(np.float32), kernel)
    else:
        src = src_map.astype(np.float32)
    Y, X = np.mgrid[:h, :w]
    dx = X - cx
    dy = Y - cy
    r_px = np.hypot(dx, dy)
    r_px = np.maximum(r_px, 1e-06)
    ux = dx / r_px
    uy = dy / r_px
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
    resp = np.zeros((h, w), dtype=np.float32)
    if weighted and steps >= 2:
        t_grid = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        mu = 0.5
        sigma = 0.28
        w_step = np.exp(-0.5 * ((t_grid - mu) / sigma) ** 2).astype(np.float32)
        w_step = w_step / (w_step.max() + 1e-06)
    else:
        w_step = np.ones((steps,), dtype=np.float32)
    for i in range(steps):
        t = 0.0 if steps == 1 else i / (steps - 1)
        d_cur = d_min + t * (d_max - d_min)
        Xs = X + direction * d_cur * ux
        Ys = Y + direction * d_cur * uy
        sampled = cv2.remap(src, Xs.astype(np.float32), Ys.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        sampled = sampled * w_step[i]
        resp = np.maximum(resp, sampled)
    return resp

def make_sector_kernel(size: int, angle_deg: float, angle_width_deg: float=60.0, inner_r: int=5) -> np.ndarray:
    assert size % 2 == 1 and size >= 3
    cy, cx = (size // 2, size // 2)
    Y, X = np.ogrid[:size, :size]
    r = np.hypot(X - cx, Y - cy)
    theta = np.arctan2(Y - cy, X - cx) * 180.0 / np.pi
    diff = (theta - angle_deg + 180) % 360 - 180
    mask = (r >= inner_r) & (r <= size // 2) & (np.abs(diff) <= angle_width_deg / 2)
    return mask.astype(np.float32)

def pohmt_directional(img_f32: np.ndarray, mask: np.ndarray, cx: float, cy: float, fg_size=7, bg_size=51, n_thresh=12, angle_bins=8, look_inward=False, bg_fixed_thresh=None, t_min=None, t_max=255, save_debug=False, vis_num_slices=5, threshold_mode: str='quantile', threshold_q_low: float=0.55, threshold_q_high: float=0.995, meters_per_pixel: float=None, fg_size_m: float=None, bg_size_m: float=None, angle_width_deg: float=60.0) -> tuple:
    h, w = img_f32.shape
    img = np.clip(img_f32, 0, 255).astype(np.float32)
    if meters_per_pixel is not None and meters_per_pixel > 0:
        if fg_size_m is not None:
            fg_size = metric_to_pixel_size(fg_size_m, meters_per_pixel, min_px=3, odd=True)
        if bg_size_m is not None:
            bg_size = metric_to_pixel_size(bg_size_m, meters_per_pixel, min_px=max(7, int(fg_size) + 4), odd=True)
    fg_size = _make_odd(int(fg_size))
    bg_size = max(_make_odd(int(bg_size)), _make_odd(int(fg_size) + 4))
    t_candidates = build_threshold_candidates(img, mask, n_thresh=n_thresh, t_min=t_min, t_max=t_max, mode=threshold_mode, q_low=threshold_q_low, q_high=threshold_q_high)
    saved_slices = []
    slice_indices_to_save = set()
    if save_debug:
        count = min(vis_num_slices, len(t_candidates))
        slice_indices_to_save = set(np.linspace(0, len(t_candidates) - 1, count).astype(int))
    Y, X = np.mgrid[:h, :w]
    pixel_angles = np.arctan2(Y - cy, X - cx) * 180.0 / np.pi
    if look_inward:
        pixel_angles += 180.0
    bin_width = 360.0 / angle_bins
    angle_idx_map = (np.round(pixel_angles % 360 / bin_width) % angle_bins).astype(np.int32)
    bg_kernels = []
    for k in range(angle_bins):
        angle_deg = k * bin_width
        bg_k = make_sector_kernel(bg_size, angle_deg, angle_width_deg=float(angle_width_deg), inner_r=fg_size // 2 + 2)
        bg_kernels.append(bg_k)
    bg_areas = [float(k.sum()) + 1e-06 for k in bg_kernels]
    fg_k = np.ones((fg_size, fg_size), np.float32)
    fg_area = float(fg_k.sum()) + 1e-06
    po = np.zeros_like(img, np.float32)
    for i, t in enumerate(t_candidates):
        fg_bin = ((img >= t) & mask).astype(np.float32)
        if bg_fixed_thresh is not None:
            bg_bin = ((img <= bg_fixed_thresh) & mask).astype(np.float32)
        else:
            bg_bin = ((img < t) & mask).astype(np.float32)
        if save_debug and i in slice_indices_to_save:
            saved_slices.append(fg_bin.copy())
        fg_cnt = cv2.filter2D(fg_bin, -1, fg_k, borderType=cv2.BORDER_CONSTANT)
        fg_ratio = fg_cnt / fg_area
        bg_ratio_adaptive = np.zeros_like(img, np.float32)
        for k in range(angle_bins):
            bg_cnt_k = cv2.filter2D(bg_bin, -1, bg_kernels[k], borderType=cv2.BORDER_CONSTANT)
            bg_ratio_k = bg_cnt_k / bg_areas[k]
            mask_k = angle_idx_map == k
            bg_ratio_adaptive[mask_k] = bg_ratio_k[mask_k]
        temp = np.minimum(fg_ratio, bg_ratio_adaptive)
        po = np.maximum(po, temp)
    po[~mask] = 0
    return (np.clip(po, 0, 1), saved_slices)

def tsallis_threshold(po: np.ndarray, mask: np.ndarray, q: float=0.5, t_grid=np.arange(0.7, 0.991, 0.01)) -> float:
    vals = po[mask].astype(np.float32)
    if vals.size < 50:
        return 0.8
    hist, _ = np.histogram(vals, bins=256, range=(0, 1), density=False)
    p = hist.astype(np.float64)
    p = p / (p.sum() + 1e-12)
    best_t, best_S = (0.8, -1e+18)
    for t in t_grid:
        idx = int(round(t * 255))
        pA = p[:idx + 1]
        pB = p[idx + 1:]
        PA, PB = (pA.sum(), pB.sum())
        if PA <= 1e-12 or PB <= 1e-12:
            continue
        SA = (1.0 - np.sum((pA / PA) ** q)) / (q - 1.0)
        SB = (1.0 - np.sum((pB / PB) ** q)) / (q - 1.0)
        SAB = SA + SB + (1.0 - q) * SA * SB
        if SAB > best_S:
            best_S, best_t = (SAB, float(t))
    return best_t

def suppress_scores(score: np.ndarray, mask: np.ndarray, sigma: float=2.0, quantile: float=0.97):
    s = cv2.GaussianBlur(score.astype(np.float32), (0, 0), sigma)
    vals = s[mask]
    thr = float(np.quantile(vals, quantile)) if vals.size > 50 else 0.5
    s = np.clip((s - thr) / (1.0 - thr + 1e-06), 0, 1)
    s[~mask] = 0
    return (s, thr)

def _soft_grad_modulation(raw: np.ndarray, grad_norm01: np.ndarray, alpha: float=0.3) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return raw * (alpha + (1.0 - alpha) * grad_norm01)

def refine_by_instances_from_dipole(dipole_obj_1: np.ndarray, dipole_shd_1: np.ndarray, mask: np.ndarray, cx: float, cy: float, seed_quantile: float=0.85, seed_clip=(0.12, 0.6), closing_ksize: int=5, min_area: int=30, angle_bins_inst: int=180, min_dist_base: float=3.0, max_dist_base: float=15.0, dist_slope_min: float=0.02, dist_slope_max: float=0.1, per_bin_q: float=0.95, support_min: float=0.05):
    h, w = dipole_obj_1.shape
    m = mask.astype(bool)
    vals = dipole_obj_1[m]
    pos = vals[vals > 0.0001]
    if pos.size < 50:
        thr = seed_clip[0]
    else:
        thr = float(np.quantile(pos, seed_quantile))
        thr = float(np.clip(thr, seed_clip[0], seed_clip[1]))
    seed = (dipole_obj_1 >= thr) & m
    seed_u8 = seed.astype(np.uint8)
    if closing_ksize > 1:
        ksz = _make_odd(closing_ksize)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        seed_u8 = cv2.morphologyEx(seed_u8, cv2.MORPH_CLOSE, ker, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed_u8, connectivity=8)
    keep = np.zeros((n,), dtype=bool)
    keep[0] = False
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= int(min_area):
            keep[i] = True
    labels_kept = np.zeros_like(labels, dtype=np.uint16)
    new_id = 0
    meta = []
    Y, X = np.mgrid[:h, :w]
    dx = X - cx
    dy = Y - cy
    r = np.hypot(dx, dy).astype(np.float32)
    theta = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    bin_w = 360.0 / float(angle_bins_inst)
    theta_bin = np.floor(theta / bin_w).astype(np.int32)
    theta_bin = np.clip(theta_bin, 0, angle_bins_inst - 1)
    r_flat = r.reshape(-1)
    thb_flat = theta_bin.reshape(-1)
    m_flat = m.reshape(-1)
    shd_flat = dipole_shd_1.reshape(-1)
    obj_flat = dipole_obj_1.reshape(-1)
    bin_to_idx = []
    for b in range(angle_bins_inst):
        idx_b = np.flatnonzero((thb_flat == b) & m_flat)
        bin_to_idx.append(idx_b)
    obj_inst = np.zeros((h * w,), dtype=np.float32)
    shd_inst = np.zeros((h * w,), dtype=np.float32)
    for i in range(1, n):
        if not keep[i]:
            continue
        new_id += 1
        pix = np.flatnonzero(labels.reshape(-1) == i)
        pix = pix[m_flat[pix]]
        if pix.size < min_area:
            continue
        labels_kept.reshape(-1)[pix] = np.uint16(new_id)
        obj_strength = float(np.median(obj_flat[pix])) if pix.size > 0 else 0.0
        bins = np.unique(thb_flat[pix])
        per_bin_support = []
        shadow_union_idx = []
        for b in bins:
            pix_b = pix[thb_flat[pix] == b]
            if pix_b.size == 0:
                continue
            r_far = float(np.max(r_flat[pix_b]))
            d_min = min_dist_base + dist_slope_min * r_far
            d_max = max_dist_base + dist_slope_max * r_far
            r_start = r_far + d_min
            r_end = r_far + d_max
            if r_end <= r_start:
                continue
            idx_b_all = bin_to_idx[int(b)]
            if idx_b_all.size == 0:
                continue
            r_b_all = r_flat[idx_b_all]
            sel = (r_b_all >= r_start) & (r_b_all <= r_end)
            cand = idx_b_all[sel]
            if cand.size == 0:
                continue
            svals = shd_flat[cand]
            svals = svals[svals > 1e-06]
            if svals.size == 0:
                continue
            s_bin = float(np.quantile(svals, per_bin_q))
            per_bin_support.append(s_bin)
            shadow_union_idx.append(cand)
        if len(per_bin_support) == 0:
            continue
        shd_support = float(np.median(np.array(per_bin_support, dtype=np.float32)))
        if shd_support < support_min:
            continue
        scale = float(np.sqrt(np.clip(shd_support, 0.0, 1.0)))
        obj_inst[pix] = np.maximum(obj_inst[pix], obj_flat[pix] * scale)
        if len(shadow_union_idx) > 0:
            cand_all = np.unique(np.concatenate(shadow_union_idx))
            shd_inst[cand_all] = np.maximum(shd_inst[cand_all], shd_flat[cand_all] * float(np.clip(obj_strength, 0.0, 1.0)))
        meta.append((int(new_id), int(pix.size), obj_strength, shd_support, thr))
    obj_inst = obj_inst.reshape(h, w)
    shd_inst = shd_inst.reshape(h, w)
    obj_inst[~m] = 0
    shd_inst[~m] = 0
    labels_kept[~m] = 0
    return (obj_inst, shd_inst, labels_kept, meta, thr)

def enhance_fls_fan(img_u8: np.ndarray, nlm_h: int=16, n_thresh: int=12, tsallis_q: float=0.5, keep_quantile: float=0.97, save_debug: bool=False, vis_num_slices: int=5, meters_per_pixel: float=None):
    h, w = img_u8.shape
    sonar_origin_cx = w / 2.0
    sonar_origin_cy = float(h - 1)
    mask = make_fan_mask(img_u8, thr=1)
    eq = range_equalize_radial(img_u8, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, smooth_ksize=41)
    den = cv2.fastNlMeansDenoising(np.clip(eq, 0, 255).astype(np.uint8), None, h=nlm_h, templateWindowSize=7, searchWindowSize=21).astype(np.float32)
    base = clahe_masked(den, mask, clipLimit=2.0, tileGridSize=(8, 8))
    grad_outward = compute_directional_gradients(base, cx=sonar_origin_cx, cy=sonar_origin_cy)
    grad_pos = np.clip(grad_outward, 0, None)
    grad_neg = np.clip(-grad_outward, 0, None)
    grad_pos = grad_pos / (np.max(grad_pos) + 1e-06)
    grad_neg = grad_neg / (np.max(grad_neg) + 1e-06)
    obj_scale = build_scale_aware_params(meters_per_pixel=meters_per_pixel, fg_size_px=7, bg_size_px=51, lateral_radius_px=3, min_dist_px=3.0, max_dist_px=15.0, fg_size_m=0.2 if meters_per_pixel else None, bg_size_m=1.5 if meters_per_pixel else None, lateral_radius_m=0.08 if meters_per_pixel else None, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.6 if meters_per_pixel else None)
    shd_scale = build_scale_aware_params(meters_per_pixel=meters_per_pixel, fg_size_px=9, bg_size_px=obj_scale['bg_size'], lateral_radius_px=obj_scale['lateral_radius'], min_dist_px=obj_scale['min_dist_base'], max_dist_px=obj_scale['max_dist_base'], fg_size_m=0.24 if meters_per_pixel else None, bg_size_m=1.5 if meters_per_pixel else None, lateral_radius_m=0.08 if meters_per_pixel else None, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.6 if meters_per_pixel else None)
    po_obj, slices_obj = pohmt_directional(base, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, fg_size=obj_scale['fg_size'], bg_size=obj_scale['bg_size'], n_thresh=n_thresh, angle_bins=8, look_inward=False, bg_fixed_thresh=None, save_debug=save_debug, vis_num_slices=vis_num_slices, threshold_mode='quantile', meters_per_pixel=meters_per_pixel)
    inverted_base = 255.0 - base
    po_shd, slices_shd = pohmt_directional(inverted_base, mask, cx=sonar_origin_cx, cy=sonar_origin_cy, fg_size=shd_scale['fg_size'], bg_size=shd_scale['bg_size'], n_thresh=n_thresh, angle_bins=8, look_inward=True, bg_fixed_thresh=None, save_debug=save_debug, vis_num_slices=vis_num_slices, threshold_mode='quantile', meters_per_pixel=meters_per_pixel)
    T_obj = tsallis_threshold(po_obj, mask, q=tsallis_q)
    T_shd = tsallis_threshold(po_shd, mask, q=tsallis_q)
    obj_score_raw = np.clip((po_obj - T_obj) / (1.0 - T_obj + 1e-06), 0, 1).astype(np.float32)
    shd_score_raw = np.clip((po_shd - T_shd) / (1.0 - T_shd + 1e-06), 0, 1).astype(np.float32)
    obj_soft = _soft_grad_modulation(obj_score_raw, grad_pos, alpha=0.3)
    shd_soft = _soft_grad_modulation(shd_score_raw, grad_neg, alpha=0.3)
    coupled_shd_0 = search_map_along_ray(shd_soft, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=+1, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=obj_scale['lateral_radius'], weighted=True, meters_per_pixel=meters_per_pixel, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.6 if meters_per_pixel else None, lateral_radius_m=0.08 if meters_per_pixel else None)
    dipole_obj_0 = np.sqrt(np.clip(obj_soft * coupled_shd_0, 0, 1))
    coupled_obj_ahead = search_map_along_ray(dipole_obj_0, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=-1, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=obj_scale['lateral_radius'], weighted=True, meters_per_pixel=meters_per_pixel, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.6 if meters_per_pixel else None, lateral_radius_m=0.08 if meters_per_pixel else None)
    dipole_shd_1 = np.clip(shd_soft * coupled_obj_ahead, 0, 1)
    coupled_shd_1 = search_map_along_ray(dipole_shd_1, cx=sonar_origin_cx, cy=sonar_origin_cy, direction=+1, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.1, steps=7, lateral_radius=obj_scale['lateral_radius'], weighted=True, meters_per_pixel=meters_per_pixel, min_dist_m=0.12 if meters_per_pixel else None, max_dist_m=0.6 if meters_per_pixel else None, lateral_radius_m=0.08 if meters_per_pixel else None)
    dipole_obj_1 = np.sqrt(np.clip(obj_soft * coupled_shd_1, 0, 1))
    obj_inst, shd_inst, inst_labels, inst_meta, inst_seed_thr = refine_by_instances_from_dipole(dipole_obj_1=dipole_obj_1, dipole_shd_1=dipole_shd_1, mask=mask, cx=sonar_origin_cx, cy=sonar_origin_cy, seed_quantile=0.85, seed_clip=(0.12, 0.6), closing_ksize=5, min_area=30 if meters_per_pixel is None else int(max(12, np.round((0.03 / max(meters_per_pixel, 1e-06)) ** 2))), angle_bins_inst=180, min_dist_base=obj_scale['min_dist_base'], max_dist_base=obj_scale['max_dist_base'], dist_slope_min=0.02, dist_slope_max=0.1, per_bin_q=0.95, support_min=0.05)
    final_obj_score, _ = suppress_scores(obj_inst, mask, sigma=2.0, quantile=keep_quantile)
    final_shd_score, _ = suppress_scores(shd_inst, mask, sigma=2.0, quantile=keep_quantile)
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
        lab_vis = (lab / lab.max() * 255.0).astype(np.uint8) if lab.max() > 0 else lab.astype(np.uint8)
        debug = {'S1_Base': to_u8(base), 'S1_Inverted': to_u8(inverted_base), 'S2_Slices_Highlight': [to_u8_sc(s) for s in slices_obj], 'S2_Slices_Shadow': [to_u8_sc(s) for s in slices_shd], 'S2_Prob_Obj_Raw': po_obj, 'S2_Prob_Shd_Raw': po_shd, 'S3_Obj_Raw': obj_score_raw, 'S3_Shd_Raw': shd_score_raw, 'S3_Obj_Soft': obj_soft, 'S3_Shd_Soft': shd_soft, 'S3_Coupled_Shd_0': coupled_shd_0, 'S3_Dipole_Obj_0': dipole_obj_0, 'S3_Coupled_Obj_Ahead': coupled_obj_ahead, 'S3_Dipole_Shd_1': dipole_shd_1, 'S3_Coupled_Shd_1': coupled_shd_1, 'S3_Dipole_Obj_1': dipole_obj_1, 'S35_Instance_SeedThr': float(inst_seed_thr), 'S35_Instance_Labels': lab_vis, 'S35_Obj_Inst': obj_inst, 'S35_Shd_Inst': shd_inst, 'S35_Instance_Meta': inst_meta, 'S3_Score_Obj': final_obj_score, 'S3_Score_Shd': final_shd_score, 'Final': out}
    return (out, debug)

def save_visuals(output_dir, name, debug_dict, vis_params):
    cv2.imwrite(os.path.join(output_dir, 'Stage1', f'{name}_Base.png'), debug_dict['S1_Base'])
    cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{name}_Input_Invert.png'), debug_dict['S1_Inverted'])
    for i, sl in enumerate(debug_dict['S2_Slices_Highlight']):
        cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{name}_Slice_High_{i:02d}.png'), sl)
    for i, sl in enumerate(debug_dict['S2_Slices_Shadow']):
        cv2.imwrite(os.path.join(output_dir, 'Stage2', f'{name}_Slice_Shadow_{i:02d}.png'), sl)
    prob_thresh = vis_params['prob_thresh']
    prob_gamma = vis_params['prob_gamma']
    prob_blur = vis_params['prob_blur']

    def save_clean_heatmap(raw_map, path, cmap):
        proc = cv2.GaussianBlur(raw_map, (0, 0), prob_blur) if prob_blur > 0 else raw_map.copy()
        proc[proc < prob_thresh] = 0
        proc = np.power(proc, prob_gamma)
        if proc.max() > 0:
            proc = proc / proc.max()
        vis_u8 = np.clip(proc * 255, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(vis_u8, cmap)
        colored[vis_u8 < 1] = 0
        cv2.imwrite(path, colored)
    save_clean_heatmap(debug_dict['S2_Prob_Obj_Raw'], os.path.join(output_dir, 'Stage2', f'{name}_Prob_Highlight_HOT.png'), cv2.COLORMAP_HOT)
    save_clean_heatmap(debug_dict['S2_Prob_Shd_Raw'], os.path.join(output_dir, 'Stage2', f'{name}_Prob_Shadow_COOL.png'), cv2.COLORMAP_WINTER)

    def save_fancy_score(raw_score, path, cmap):
        if raw_score.max() > 1e-05:
            vis_u8 = cv2.normalize(raw_score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            vis_u8 = (raw_score * 255).astype(np.uint8)
        colored = cv2.applyColorMap(vis_u8, cmap)
        colored[vis_u8 < 10] = 0
        cv2.imwrite(path, colored)
    save_fancy_score(debug_dict['S3_Score_Obj'], os.path.join(output_dir, 'Stage3', f'{name}_Score_Obj_Dipole_Norm.png'), cv2.COLORMAP_HOT)
    save_fancy_score(debug_dict['S3_Score_Shd'], os.path.join(output_dir, 'Stage3', f'{name}_Score_Shd_Norm.png'), cv2.COLORMAP_WINTER)
    if 'S35_Instance_Labels' in debug_dict:
        cv2.imwrite(os.path.join(output_dir, 'Stage3', f'{name}_Instance_Labels.png'), debug_dict['S35_Instance_Labels'])
    if 'S35_Obj_Inst' in debug_dict:
        save_fancy_score(debug_dict['S35_Obj_Inst'], os.path.join(output_dir, 'Stage3', f'{name}_Obj_InstanceRefined.png'), cv2.COLORMAP_HOT)
    if 'S35_Shd_Inst' in debug_dict:
        save_fancy_score(debug_dict['S35_Shd_Inst'], os.path.join(output_dir, 'Stage3', f'{name}_Shd_InstanceBand.png'), cv2.COLORMAP_WINTER)
    cv2.imwrite(os.path.join(output_dir, f'{name}_Final.png'), debug_dict['Final'])
