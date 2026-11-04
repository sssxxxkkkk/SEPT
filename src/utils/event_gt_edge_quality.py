"""Measure event-response widths at RGB-visible EventKubric GT boundaries.

Segmentation supplies object boundaries; aligned RGB supplies boundary
orientation and filters weakly visible boundaries. Both event images are
sampled at the same GT pixels. Matched widths alone must be read alongside
the GT-boundary hit rates to avoid rewarding deleted edges.
"""

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .event_edge_quality import _profile_widths


GT_EDGE_PARAMS = {
    "rgb_gaussian_sigma_px": 1.0,
    "minimum_rgb_gradient": 0.005,
    "rgb_boundary_gradient_quantile": 0.25,
    "event_gaussian_sigma_px": 0.8,
    "event_positive_scale_quantile": 0.99,
    "minimum_event_profile_prominence": 0.05,
    "profile_radius_px": 6.0,
    "profile_step_px": 0.5,
    "peak_search_radius_px": 2.0,
    "maximum_gt_samples": 2048,
    "inner_gt_band_radius_px": 2,
    "outer_gt_band_radius_px": 6,
}


def segmentation_boundary(segmentation):
    """Find both sides of every change in the RGB-coded object label."""
    seg = np.asarray(segmentation)
    if seg.ndim != 3 or seg.shape[-1] != 3:
        raise ValueError("Expected RGB-coded segmentation [H,W,3]")
    boundary = np.zeros(seg.shape[:2], dtype=bool)
    horizontal = np.any(seg[:, 1:] != seg[:, :-1], axis=-1)
    vertical = np.any(seg[1:] != seg[:-1], axis=-1)
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    boundary[1:] |= vertical
    boundary[:-1] |= vertical
    return boundary


def _normalize_event_image(image):
    positive = image[image > 0]
    if not positive.size:
        return np.zeros(image.shape, dtype=np.float32)
    scale = max(float(np.quantile(positive, GT_EDGE_PARAMS["event_positive_scale_quantile"])), 1e-12)
    return np.asarray(image / scale, dtype=np.float32)


def _dilate(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def evaluate_gt_edge_frame(raw_image, weighted_image, rgb, segmentation):
    """Return paired FWHM, hits and localization at visible GT boundaries."""
    raw = np.asarray(raw_image, dtype=np.float64)
    weighted = np.asarray(weighted_image, dtype=np.float64)
    rgb = np.asarray(rgb)
    if (raw.ndim != 2 or raw.shape != weighted.shape or
            rgb.shape != (*raw.shape, 3) or np.asarray(segmentation).shape != rgb.shape or
            not np.isfinite(raw).all() or not np.isfinite(weighted).all() or
            np.any(raw < 0) or np.any(weighted < 0)):
        raise ValueError("Expected matched finite nonnegative event images and RGB/segmentation")
    gt_boundary = segmentation_boundary(segmentation)
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (0, 0), GT_EDGE_PARAMS["rgb_gaussian_sigma_px"])
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    rgb_gradient = cv2.magnitude(gx, gy)
    boundary_gradients = rgb_gradient[gt_boundary & (rgb_gradient > 0)]
    if not boundary_gradients.size:
        return _empty_metrics(int(gt_boundary.sum()))
    threshold = max(GT_EDGE_PARAMS["minimum_rgb_gradient"],
                    float(np.quantile(boundary_gradients,
                                      GT_EDGE_PARAMS["rgb_boundary_gradient_quantile"])))
    visible_boundary = gt_boundary & (rgb_gradient >= threshold)
    radius = GT_EDGE_PARAMS["profile_radius_px"]
    margin = int(np.ceil(radius)) + 1
    visible_boundary[:margin] = False
    visible_boundary[-margin:] = False
    visible_boundary[:, :margin] = False
    visible_boundary[:, -margin:] = False
    positions = np.argwhere(visible_boundary)
    if not len(positions):
        return _empty_metrics(int(gt_boundary.sum()))
    if len(positions) > GT_EDGE_PARAMS["maximum_gt_samples"]:
        selected = np.random.default_rng(0).choice(
            len(positions), GT_EDGE_PARAMS["maximum_gt_samples"], replace=False)
        positions = positions[selected]
    y, x = positions[:, 0], positions[:, 1]
    gradient_norm = np.maximum(np.hypot(gx[y, x], gy[y, x]), 1e-12)
    normal_x, normal_y = gx[y, x] / gradient_norm, gy[y, x] / gradient_norm

    raw_scaled = cv2.GaussianBlur(_normalize_event_image(raw), (0, 0),
                                  GT_EDGE_PARAMS["event_gaussian_sigma_px"])
    weighted_scaled = cv2.GaussianBlur(_normalize_event_image(weighted), (0, 0),
                                       GT_EDGE_PARAMS["event_gaussian_sigma_px"])
    offsets = np.arange(-radius, radius + 0.25, GT_EDGE_PARAMS["profile_step_px"])
    sample_y = y[:, None] + normal_y[:, None] * offsets[None, :]
    sample_x = x[:, None] + normal_x[:, None] * offsets[None, :]
    raw_profiles = map_coordinates(raw_scaled, (sample_y, sample_x), order=1, mode="nearest")
    weighted_profiles = map_coordinates(weighted_scaled, (sample_y, sample_x), order=1, mode="nearest")
    prominence = GT_EDGE_PARAMS["minimum_event_profile_prominence"]
    raw_width, raw_hit = _profile_widths(raw_profiles, offsets, prominence)
    weighted_width, weighted_hit = _profile_widths(weighted_profiles, offsets, prominence)
    paired = raw_hit & weighted_hit

    center = len(offsets) // 2
    search = int(GT_EDGE_PARAMS["peak_search_radius_px"] / GT_EDGE_PARAMS["profile_step_px"])
    raw_peak = np.argmax(raw_profiles[:, center - search:center + search + 1], axis=1)
    weighted_peak = np.argmax(weighted_profiles[:, center - search:center + search + 1], axis=1)
    raw_offset = np.abs(offsets[center - search + raw_peak])
    weighted_offset = np.abs(offsets[center - search + weighted_peak])

    inner = _dilate(gt_boundary, GT_EDGE_PARAMS["inner_gt_band_radius_px"])
    outer = _dilate(gt_boundary, GT_EDGE_PARAMS["outer_gt_band_radius_px"])
    raw_outer = raw[outer].sum()
    weighted_outer = weighted[outer].sum()
    return {
        "segmentation_boundary_pixels": int(gt_boundary.sum()),
        "visible_gt_candidates": int(len(positions)),
        "raw_gt_hit_rate": float(raw_hit.mean()),
        "weighted_gt_hit_rate": float(weighted_hit.mean()),
        "paired_gt_width_samples": int(paired.sum()),
        "raw_gt_edge_width_px": float(raw_width[paired].mean()) if np.any(paired) else None,
        "weighted_gt_edge_width_px": float(weighted_width[paired].mean()) if np.any(paired) else None,
        "raw_gt_localization_px": float(raw_offset[paired].mean()) if np.any(paired) else None,
        "weighted_gt_localization_px": float(weighted_offset[paired].mean()) if np.any(paired) else None,
        "raw_gt_band_concentration": float(raw[inner].sum() / raw_outer) if raw_outer > 0 else None,
        "weighted_gt_band_concentration": (float(weighted[inner].sum() / weighted_outer)
                                           if weighted_outer > 0 else None),
    }


def _empty_metrics(boundary_pixels):
    return {
        "segmentation_boundary_pixels": boundary_pixels,
        "visible_gt_candidates": 0,
        "raw_gt_hit_rate": None,
        "weighted_gt_hit_rate": None,
        "paired_gt_width_samples": 0,
        "raw_gt_edge_width_px": None,
        "weighted_gt_edge_width_px": None,
        "raw_gt_localization_px": None,
        "weighted_gt_localization_px": None,
        "raw_gt_band_concentration": None,
        "weighted_gt_band_concentration": None,
    }
