"""Paired, no-ground-truth edge diagnostics for one event-image frame.

Candidate ridges are selected only from the raw image and reused for the
weighted image. These are diagnostic proxies, not a ground-truth edge score.
"""

import cv2
import numpy as np
from scipy.ndimage import map_coordinates


EDGE_PARAMS = {
    "gaussian_sigma_px": 0.8,
    "candidate_positive_quantile": 0.85,
    "minimum_component_area_px": 8,
    "minimum_orientation_coherence": 0.3,
    "maximum_sampled_candidates": 1024,
    "profile_radius_px": 6.0,
    "profile_step_px": 0.5,
    "minimum_profile_prominence": 0.05,
    "retention_relative_threshold": 0.5,
    "edge_band_radius_px": 2,
}


def _empty_result():
    return {
        "edge_candidates": 0,
        "paired_width_samples": 0,
        "raw_edge_width_px": None,
        "weighted_edge_width_px": None,
        "edge_width_change_px": None,
        "edge_retention_rate": None,
        "raw_offedge_energy_fraction": None,
        "weighted_offedge_energy_fraction": None,
        "offedge_energy_change": None,
        "edge_band_fraction": None,
    }


def _normalized_image(image):
    positive = image[image > 0]
    if not positive.size:
        return np.zeros(image.shape, dtype=np.float32)
    scale = max(float(np.quantile(positive, 0.99)), 1e-12)
    return np.asarray(image / scale, dtype=np.float32)


def _profile_widths(profiles, offsets, minimum_prominence):
    """Subpixel half-maximum crossing around each central ridge peak."""
    count, length = profiles.shape
    center = length // 2
    search = max(1, round(2.0 / (offsets[1] - offsets[0])))
    start = max(0, center - search)
    end = min(length, center + search + 1)
    peak_indices = start + np.argmax(profiles[:, start:end], axis=1)
    rows = np.arange(count)
    peak = profiles[rows, peak_indices]
    baseline = np.minimum(profiles[:, :2].mean(axis=1), profiles[:, -2:].mean(axis=1))
    half_height = baseline + 0.5 * (peak - baseline)
    above = profiles >= half_height[:, None]
    positions = np.arange(length)[None, :]
    left = np.where((positions < peak_indices[:, None]) & ~above, positions, -1).max(axis=1)
    right = np.where((positions > peak_indices[:, None]) & ~above, positions, length).min(axis=1)
    valid = ((peak - baseline >= minimum_prominence) & (left >= 0) & (right < length))

    left_safe = np.clip(left, 0, length - 2)
    right_safe = np.clip(right, 1, length - 1)
    left_low = profiles[rows, left_safe]
    left_high = profiles[rows, left_safe + 1]
    right_high = profiles[rows, right_safe - 1]
    right_low = profiles[rows, right_safe]
    left_fraction = np.divide(half_height - left_low, left_high - left_low,
                              out=np.zeros(count), where=(left_high != left_low))
    right_fraction = np.divide(right_high - half_height, right_high - right_low,
                               out=np.zeros(count), where=(right_high != right_low))
    step = offsets[1] - offsets[0]
    left_crossing = offsets[left_safe] + np.clip(left_fraction, 0, 1) * step
    right_crossing = offsets[right_safe - 1] + np.clip(right_fraction, 0, 1) * step
    widths = right_crossing - left_crossing
    valid &= np.isfinite(widths) & (widths > 0)
    return widths, valid


def analyze_edge_pair(raw_image, weighted_image):
    """Compare edge width, retention, and off-band energy on matched pixels.

    Width is a profile FWHM (pixels), so lower means thinner on retained
    ridges. Retention and off-band energy prevent interpreting a blank or
    heavily suppressed weighted image as an edge improvement.
    """
    raw = np.asarray(raw_image, dtype=np.float64)
    weighted = np.asarray(weighted_image, dtype=np.float64)
    if (raw.ndim != 2 or raw.shape != weighted.shape or
            not np.isfinite(raw).all() or not np.isfinite(weighted).all() or
            np.any(raw < 0) or np.any(weighted < 0)):
        raise ValueError("Expected matched finite nonnegative event images [H,W]")
    radius = EDGE_PARAMS["profile_radius_px"]
    if min(raw.shape) < 2 * radius + 3 or raw.sum() <= 0:
        return _empty_result()

    raw_norm = _normalized_image(raw)
    weighted_norm = _normalized_image(weighted)
    sigma = EDGE_PARAMS["gaussian_sigma_px"]
    raw_smooth = cv2.GaussianBlur(raw_norm, (0, 0), sigma)
    weighted_smooth = cv2.GaussianBlur(weighted_norm, (0, 0), sigma)
    positive = raw_smooth[raw_smooth > 0]
    if not positive.size:
        return _empty_result()
    threshold = np.quantile(positive, EDGE_PARAMS["candidate_positive_quantile"])
    mask = (raw_smooth >= threshold) & (raw_smooth > 0)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(component_count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= EDGE_PARAMS["minimum_component_area_px"]
    mask = keep[labels]
    if not np.any(mask):
        return _empty_result()

    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    ridge = mask & (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 1e-5)
    gx = cv2.Sobel(raw_smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(raw_smooth, cv2.CV_64F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.0)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.0)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.0)
    orientation_strength = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2)
    coherence = orientation_strength / (jxx + jyy + 1e-12)
    ridge &= coherence >= EDGE_PARAMS["minimum_orientation_coherence"]
    margin = int(np.ceil(radius)) + 1
    ridge[:margin] = False
    ridge[-margin:] = False
    ridge[:, :margin] = False
    ridge[:, -margin:] = False
    positions = np.argwhere(ridge)
    if not len(positions):
        return _empty_result()
    maximum = EDGE_PARAMS["maximum_sampled_candidates"]
    if len(positions) > maximum:
        positions = positions[np.random.default_rng(0).choice(len(positions), maximum, replace=False)]
    y, x = positions[:, 0], positions[:, 1]
    angle = 0.5 * np.arctan2(2.0 * jxy[y, x], jxx[y, x] - jyy[y, x])
    normal_x, normal_y = np.cos(angle), np.sin(angle)

    offsets = np.arange(-radius, radius + 0.25, EDGE_PARAMS["profile_step_px"])
    sampling_y = y[:, None] + normal_y[:, None] * offsets[None, :]
    sampling_x = x[:, None] + normal_x[:, None] * offsets[None, :]
    raw_profiles = map_coordinates(raw_smooth, (sampling_y, sampling_x), order=1, mode="nearest")
    weighted_profiles = map_coordinates(weighted_smooth, (sampling_y, sampling_x), order=1, mode="nearest")
    prominence = EDGE_PARAMS["minimum_profile_prominence"]
    raw_widths, raw_valid = _profile_widths(raw_profiles, offsets, prominence)
    weighted_widths, weighted_valid = _profile_widths(weighted_profiles, offsets, prominence)

    nearby_weighted = cv2.dilate(weighted_smooth, np.ones((3, 3), np.uint8))[y, x]
    retained = ((nearby_weighted > 0) &
                (nearby_weighted >= EDGE_PARAMS["retention_relative_threshold"] * raw_smooth[y, x]))
    paired = raw_valid & weighted_valid & retained
    raw_width = float(raw_widths[paired].mean()) if np.any(paired) else None
    weighted_width = float(weighted_widths[paired].mean()) if np.any(paired) else None

    band_radius = EDGE_PARAMS["edge_band_radius_px"]
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                             (2 * band_radius + 1, 2 * band_radius + 1))
    edge_band = cv2.dilate(mask.astype(np.uint8), band_kernel) > 0
    raw_off = float(raw[~edge_band].sum() / raw.sum())
    weighted_total = weighted.sum()
    weighted_off = (float(weighted[~edge_band].sum() / weighted_total)
                    if weighted_total > 0 else None)
    return {
        "edge_candidates": int(len(positions)),
        "paired_width_samples": int(paired.sum()),
        "raw_edge_width_px": raw_width,
        "weighted_edge_width_px": weighted_width,
        "edge_width_change_px": (weighted_width - raw_width if raw_width is not None else None),
        "edge_retention_rate": float(retained.mean()),
        "raw_offedge_energy_fraction": raw_off,
        "weighted_offedge_energy_fraction": weighted_off,
        "offedge_energy_change": (weighted_off - raw_off if weighted_off is not None else None),
        "edge_band_fraction": float(edge_band.mean()),
    }
