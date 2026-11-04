"""Median-denoised Sobel gradient diagnostics for paired event images.

Both images get the same 3x3 median filter. Each filtered image is divided
by its own positive 99th-percentile value so a uniform gain does not count
as an edge improvement. The edge region is chosen only from the raw image.
"""

import cv2
import numpy as np


GRADIENT_PARAMS = {
    "median_kernel": 3,
    "positive_scale_quantile": 0.99,
    "raw_edge_gradient_quantile": 0.90,
    "sobel_kernel": 3,
    "sobel_scale": 0.125,
}


def _filtered_gradient(image):
    image = np.asarray(image, dtype=np.float32)
    filtered = cv2.medianBlur(image, GRADIENT_PARAMS["median_kernel"])
    active_mask = filtered > 0
    active_fraction = float(np.mean(active_mask))
    positive = filtered[filtered > 0]
    if not positive.size:
        return np.zeros_like(filtered), active_fraction, active_mask
    scale = max(float(np.quantile(positive, GRADIENT_PARAMS["positive_scale_quantile"])),
                1e-12)
    normalized = filtered / scale
    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0,
                   ksize=GRADIENT_PARAMS["sobel_kernel"],
                   scale=GRADIENT_PARAMS["sobel_scale"])
    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1,
                   ksize=GRADIENT_PARAMS["sobel_kernel"],
                   scale=GRADIENT_PARAMS["sobel_scale"])
    return cv2.magnitude(gx, gy), active_fraction, active_mask


def analyze_gradient_pair(raw_image, weighted_image):
    """Return global and fixed-raw-edge mean Sobel magnitudes/energies."""
    raw = np.asarray(raw_image)
    weighted = np.asarray(weighted_image)
    if (raw.ndim != 2 or raw.shape != weighted.shape or
            not np.isfinite(raw).all() or not np.isfinite(weighted).all() or
            np.any(raw < 0) or np.any(weighted < 0)):
        raise ValueError("Expected matched finite nonnegative event images [H,W]")
    raw_gradient, raw_active, raw_filtered_mask = _filtered_gradient(raw)
    weighted_gradient, weighted_active, weighted_filtered_mask = _filtered_gradient(weighted)
    raw_original_mask = raw > 0
    weighted_original_mask = weighted > 0
    raw_original_count = int(np.count_nonzero(raw_original_mask))
    weighted_original_count = int(np.count_nonzero(weighted_original_mask))
    raw_global = float(raw_gradient.mean())
    weighted_global = float(weighted_gradient.mean())
    positive_gradients = raw_gradient[raw_gradient > 0]
    if positive_gradients.size:
        threshold = np.quantile(positive_gradients,
                                GRADIENT_PARAMS["raw_edge_gradient_quantile"])
        edge_mask = raw_gradient >= threshold
        raw_edge = float(raw_gradient[edge_mask].mean())
        weighted_edge = float(weighted_gradient[edge_mask].mean())
        raw_edge_energy = float(np.mean(raw_gradient[edge_mask] ** 2))
        weighted_edge_energy = float(np.mean(weighted_gradient[edge_mask] ** 2))
        edge_fraction = float(edge_mask.mean())
    else:
        raw_edge = weighted_edge = None
        raw_edge_energy = weighted_edge_energy = None
        edge_fraction = None
    return {
        "raw_gradient_mean": raw_global,
        "weighted_gradient_mean": weighted_global,
        "global_gradient_ratio": weighted_global / raw_global if raw_global > 0 else None,
        "raw_edge_gradient_mean": raw_edge,
        "weighted_edge_gradient_mean": weighted_edge,
        "edge_gradient_ratio": weighted_edge / raw_edge if raw_edge else None,
        "raw_edge_gradient_energy": raw_edge_energy,
        "weighted_edge_gradient_energy": weighted_edge_energy,
        "raw_median_active_fraction": raw_active,
        "weighted_median_active_fraction": weighted_active,
        "raw_original_active_fraction": float(np.mean(raw_original_mask)),
        "weighted_original_active_fraction": float(np.mean(weighted_original_mask)),
        "raw_active_retention_after_median": (float(np.count_nonzero(raw_original_mask & raw_filtered_mask))
                                              / raw_original_count if raw_original_count else None),
        "weighted_active_retention_after_median": (float(np.count_nonzero(weighted_original_mask & weighted_filtered_mask))
                                                   / weighted_original_count if weighted_original_count else None),
        "raw_edge_mask_fraction": edge_fraction,
    }
