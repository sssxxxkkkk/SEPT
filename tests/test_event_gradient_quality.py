import math

import numpy as np

from src.utils.event_gradient_quality import analyze_gradient_pair


def test_single_salt_impulse_is_removed_before_gradient():
    image = np.zeros((32, 32), dtype=np.float32)
    image[16, 16] = 100.0
    result = analyze_gradient_pair(image, image)
    assert result["raw_gradient_mean"] == 0.0
    assert result["weighted_gradient_mean"] == 0.0
    assert result["raw_median_active_fraction"] == 0.0
    assert result["raw_active_retention_after_median"] == 0.0


def test_uniform_gain_does_not_increase_normalized_gradient():
    image = np.zeros((32, 32), dtype=np.float32)
    image[:, 16:] = 1.0
    result = analyze_gradient_pair(image, image * 3.0)
    assert math.isclose(result["global_gradient_ratio"], 1.0, rel_tol=1e-6)
    assert math.isclose(result["edge_gradient_ratio"], 1.0, rel_tol=1e-6)
    assert math.isclose(result["raw_active_retention_after_median"], 1.0, rel_tol=1e-6)


def test_sharper_step_increases_fixed_edge_gradient_energy():
    x = np.arange(64, dtype=np.float32)
    broad = 0.5 * (1 + np.tanh((x - 32) / 3.0))
    sharp = 0.5 * (1 + np.tanh((x - 32) / 1.0))
    raw = np.tile(broad, (64, 1))
    weighted = np.tile(sharp, (64, 1))
    result = analyze_gradient_pair(raw, weighted)
    assert result["weighted_edge_gradient_energy"] > result["raw_edge_gradient_energy"]


def test_filling_hole_does_not_make_retention_exceed_one():
    image = np.ones((9, 9), dtype=np.float32)
    image[4, 4] = 0.0
    result = analyze_gradient_pair(image, image)
    assert result["raw_median_active_fraction"] > result["raw_original_active_fraction"]
    assert 0.0 <= result["raw_active_retention_after_median"] <= 1.0
