"""RFWL-inspired contrast comparison for raw and weighted event tensors.

The paper's RFWL evaluates an image of events warped by optical flow. Here
there is no motion compensation: the ratio compares two images made from the
same event tensor before/after learned weighting. It measures spatial
contrast, not optical-flow accuracy or perceptual image quality.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .event_edge_quality import EDGE_PARAMS, analyze_edge_pair
from .event_gradient_quality import GRADIENT_PARAMS, analyze_gradient_pair


PAPER_URL = "https://doi.org/10.3390/s25103158"


def _event_image(frame):
    """Match the visualization: sum absolute event values over channels."""
    if isinstance(frame, torch.Tensor):
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.ndim != 3 or not np.isfinite(frame).all():
        raise ValueError("Expected a finite event tensor [C,H,W]")
    return np.abs(frame.astype(np.float64, copy=False)).sum(axis=0)


def normalized_variance_contrast(event_image):
    """Return Var(I / mean(I)); null for an empty image.

    This equals num_pixels**2 * Var(I / sum(I)). The common scale cancels
    from the before/after ratio used in the paper's RFWL formulation.
    """
    image = np.asarray(event_image, dtype=np.float64)
    if image.ndim != 2 or not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError("Expected a finite nonnegative image [H,W]")
    mean = float(image.mean())
    if mean <= 0:
        return None
    return float(np.mean((image / mean - 1.0) ** 2))


def event_weight_quality_row(raw_frame, weighted_frame, sequence, frame_index,
                             timestamp, timestamp_unit):
    """Score one matched pair of unmodified model-input event frames."""
    raw = _event_image(raw_frame)
    weighted = _event_image(weighted_frame)
    if raw.shape != weighted.shape:
        raise ValueError("Raw and weighted event images must have the same shape")
    raw_contrast = normalized_variance_contrast(raw)
    weighted_contrast = normalized_variance_contrast(weighted)
    if isinstance(timestamp, torch.Tensor):
        timestamp = timestamp.detach().cpu().item()
    elif isinstance(timestamp, np.generic):
        timestamp = timestamp.item()
    ratio = (weighted_contrast / raw_contrast
             if raw_contrast is not None and raw_contrast > 0
             and weighted_contrast is not None else None)
    edge_metrics = analyze_edge_pair(raw, weighted)
    gradient_metrics = analyze_gradient_pair(raw, weighted)
    return {
        "sequence": str(sequence),
        "frame_index": int(frame_index),
        "timestamp": timestamp,
        "timestamp_unit": timestamp_unit,
        "raw_contrast": raw_contrast,
        "weighted_contrast": weighted_contrast,
        "contrast_ratio": ratio,
        "contrast_change_percent": (ratio - 1.0) * 100.0 if ratio is not None else None,
        **edge_metrics,
        **gradient_metrics,
    }


def summarize_quality(rows):
    """Compute paired, frame-weighted means; invalid pairs stay in the CSV."""
    def mean_of(key, selected):
        values = [row[key] for row in selected if row[key] is not None]
        return float(np.mean(values)) if values else None

    valid = [row for row in rows if row["contrast_ratio"] is not None]
    raw_mean = float(np.mean([row["raw_contrast"] for row in valid])) if valid else None
    weighted_mean = float(np.mean([row["weighted_contrast"] for row in valid])) if valid else None
    widths = [row for row in rows if row["edge_width_change_px"] is not None]
    offedge = [row for row in rows if row["offedge_energy_change"] is not None]
    global_gradients = [row for row in rows if row["global_gradient_ratio"] is not None]
    edge_gradients = [row for row in rows if row["edge_gradient_ratio"] is not None]
    return {
        "frames": len(rows),
        "valid_frames": len(valid),
        "raw_contrast_mean": raw_mean,
        "weighted_contrast_mean": weighted_mean,
        "contrast_ratio_mean": (float(np.mean([row["contrast_ratio"] for row in valid]))
                                if valid else None),
        "ratio_of_mean_contrasts": (weighted_mean / raw_mean if raw_mean else None),
        "fraction_frames_higher_contrast": (sum(row["contrast_ratio"] > 1.0 for row in valid)
                                            / len(valid) if valid else None),
        "edge_frames": sum(row["edge_candidates"] > 0 for row in rows),
        "paired_width_frames": len(widths),
        "paired_width_samples": sum(row["paired_width_samples"] for row in rows),
        "raw_edge_width_mean_px": mean_of("raw_edge_width_px", widths),
        "weighted_edge_width_mean_px": mean_of("weighted_edge_width_px", widths),
        "edge_width_change_mean_px": mean_of("edge_width_change_px", widths),
        "edge_retention_mean": mean_of("edge_retention_rate", rows),
        "raw_offedge_energy_mean": mean_of("raw_offedge_energy_fraction", offedge),
        "weighted_offedge_energy_mean": mean_of("weighted_offedge_energy_fraction", offedge),
        "offedge_energy_change_mean": mean_of("offedge_energy_change", offedge),
        "edge_band_fraction_mean": mean_of("edge_band_fraction", rows),
        "gradient_valid_frames": len(global_gradients),
        "edge_gradient_valid_frames": len(edge_gradients),
        "raw_gradient_mean": mean_of("raw_gradient_mean", global_gradients),
        "weighted_gradient_mean": mean_of("weighted_gradient_mean", global_gradients),
        "global_gradient_ratio_mean": mean_of("global_gradient_ratio", global_gradients),
        "raw_edge_gradient_mean": mean_of("raw_edge_gradient_mean", edge_gradients),
        "weighted_edge_gradient_mean": mean_of("weighted_edge_gradient_mean", edge_gradients),
        "edge_gradient_ratio_mean": mean_of("edge_gradient_ratio", edge_gradients),
        "raw_edge_gradient_energy_mean": mean_of("raw_edge_gradient_energy", edge_gradients),
        "weighted_edge_gradient_energy_mean": mean_of("weighted_edge_gradient_energy", edge_gradients),
        "raw_median_active_fraction_mean": mean_of("raw_median_active_fraction", rows),
        "weighted_median_active_fraction_mean": mean_of("weighted_median_active_fraction", rows),
        "raw_active_retention_after_median_mean": mean_of("raw_active_retention_after_median", rows),
        "weighted_active_retention_after_median_mean": mean_of("weighted_active_retention_after_median", rows),
    }


def write_event_weight_quality_report(rows, output_dir):
    """Save all frame scores plus per-sequence and overall means."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_path = output_dir / "quality_frames.csv"
    columns = tuple(rows[0]) if rows else (
        "sequence", "frame_index", "timestamp", "timestamp_unit",
        "raw_contrast", "weighted_contrast", "contrast_ratio", "contrast_change_percent",
    )
    with frames_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    sequences = sorted({row["sequence"] for row in rows})
    by_sequence = [
        {"sequence": name, **summarize_quality([row for row in rows if row["sequence"] == name])}
        for name in sequences
    ]
    with (output_dir / "quality_by_sequence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sequence", *summarize_quality(rows)))
        writer.writeheader()
        writer.writerows(by_sequence)

    report = {
        "metric": "RFWL-inspired contrast ratio plus no-reference paired edge diagnostics",
        "event_image": "sum_c(abs(event_tensor[c,y,x])); computed before PNG clipping or colormaps",
        "contrast_formula": "Var(I / mean(I)) = pixels^2 * Var(I / sum(I))",
        "ratio_formula": "weighted_contrast / raw_contrast; raw baseline = 1",
        "interpretation": "Higher contrast ratio is higher spatial contrast; lower matched edge width, higher retention, and lower off-band energy support edge refinement but do not prove ground-truth quality",
        "edge_measurement": "Candidate ridges come only from the raw image; widths are paired half-maximum line-profile widths in model-input pixels; off-band energy uses the fixed raw-image candidate band",
        "edge_parameters": EDGE_PARAMS,
        "gradient_measurement": "Apply a 3x3 median filter to each numerical event image, normalize each by its own positive 99th percentile, then compute Sobel gradient magnitude; fixed-edge means use the top 10% of positive raw gradient pixels",
        "gradient_parameters": GRADIENT_PARAMS,
        "paper": PAPER_URL,
        "overall": summarize_quality(rows),
        "by_sequence": by_sequence,
    }
    (output_dir / "quality_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
