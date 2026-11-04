import numpy as np

from src.utils.event_gt_edge_quality import evaluate_gt_edge_frame, segmentation_boundary


def synthetic_gt_edge():
    height = width = 64
    segmentation = np.zeros((height, width, 3), dtype=np.uint8)
    segmentation[:, 32:] = (40, 120, 200)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, 32:] = 200
    x = np.arange(width, dtype=np.float32)
    broad = np.exp(-0.5 * ((x - 31.5) / 2.0) ** 2)
    narrow = np.exp(-0.5 * ((x - 31.5) / 1.0) ** 2)
    return (np.tile(broad, (height, 1)), np.tile(narrow, (height, 1)),
            rgb, segmentation)


def test_segmentation_is_a_fixed_rgb_coded_boundary():
    raw, weighted, rgb, segmentation = synthetic_gt_edge()
    boundary = segmentation_boundary(segmentation)
    assert boundary.sum() == 128
    assert boundary[:, 31:33].all()


def test_gt_aligned_thinner_event_ridge_has_smaller_width():
    raw, weighted, rgb, segmentation = synthetic_gt_edge()
    result = evaluate_gt_edge_frame(raw, weighted, rgb, segmentation)
    assert result["visible_gt_candidates"] > 50
    assert result["paired_gt_width_samples"] > 50
    assert result["weighted_gt_edge_width_px"] < result["raw_gt_edge_width_px"]
    assert result["weighted_gt_band_concentration"] > result["raw_gt_band_concentration"]


def test_erased_events_reduce_gt_hit_rate_without_fake_width_gain():
    raw, _, rgb, segmentation = synthetic_gt_edge()
    result = evaluate_gt_edge_frame(raw, np.zeros_like(raw), rgb, segmentation)
    assert result["raw_gt_hit_rate"] > 0
    assert result["weighted_gt_hit_rate"] == 0
    assert result["paired_gt_width_samples"] == 0
    assert result["weighted_gt_edge_width_px"] is None
