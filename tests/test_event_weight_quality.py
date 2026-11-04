import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from src.utils.event_weight_quality import (
    event_weight_quality_row,
    normalized_variance_contrast,
    write_event_weight_quality_report,
)


def test_uniform_rescaling_does_not_change_contrast():
    raw = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    row = event_weight_quality_row(raw, raw * 3.0, "sequence", 0, 0.1, "s")
    assert math.isclose(row["contrast_ratio"], 1.0)
    assert math.isclose(row["contrast_change_percent"], 0.0)


def test_concentrating_activity_increases_normalized_variance():
    raw = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    weighted = torch.tensor([[[2.0, 1.0], [0.0, 0.0]]])
    row = event_weight_quality_row(raw, weighted, "sequence", 0, 0.1, "s")
    assert row["weighted_contrast"] > row["raw_contrast"]
    assert row["contrast_ratio"] > 1.0


def test_empty_image_is_excluded_from_paired_means(tmp_path):
    empty = torch.zeros(1, 2, 2)
    active = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    rows = [
        event_weight_quality_row(empty, empty, "sequence", 0, 0.0, "s"),
        event_weight_quality_row(active, active * 2, "sequence", 1, 0.1, "s"),
    ]
    report = write_event_weight_quality_report(rows, tmp_path)
    assert report["overall"]["frames"] == 2
    assert report["overall"]["valid_frames"] == 1
    assert math.isclose(report["overall"]["contrast_ratio_mean"], 1.0)
    assert (tmp_path / "quality_frames.csv").is_file()
    assert (tmp_path / "quality_by_sequence.csv").is_file()
    assert (tmp_path / "quality_summary.json").is_file()
    assert normalized_variance_contrast(np.zeros((2, 2))) is None


def test_m3ed_scores_every_frame_even_when_png_count_is_limited(tmp_path):
    from scripts import eval_m3ed_tracking as m3ed

    class Weighter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.2))

        def forward(self, video, return_weights=False):
            weights = torch.ones_like(video) * (1 + self.scale)
            return video * weights, None, {"event_weights": weights}

    sample = SimpleNamespace(
        name="test/left",
        voxels=torch.randn(7, 2, 8, 8),
        timestamps_us=np.arange(7, dtype=np.int64) * 1000,
    )
    tracker = SimpleNamespace(event_weighter=Weighter(), window_len=4)
    for online in (False, True):
        saved = []
        with patch.object(m3ed, "save_event_weight_frame", side_effect=lambda *args: saved.append(args)):
            rows = m3ed.visualize_m3ed_event_weights(
                tracker, sample, (8, 8), Path(tmp_path), online,
                frame_stride=3, max_frames=1,
            )
        assert [row["frame_index"] for row in rows] == list(range(7))
        assert [row["timestamp"] for row in rows] == list(sample.timestamps_us)
        assert len(saved) == 1


def test_thinner_ridge_has_smaller_paired_edge_width():
    x = np.arange(64, dtype=np.float32)
    raw_line = np.exp(-0.5 * ((x - 32) / 2.0) ** 2)
    thin_line = np.exp(-0.5 * ((x - 32) / 1.0) ** 2)
    raw = torch.from_numpy(np.tile(raw_line, (64, 1))[None])
    weighted = torch.from_numpy(np.tile(thin_line, (64, 1))[None])
    row = event_weight_quality_row(raw, weighted, "ridge", 0, 0.0, "s")
    assert row["edge_candidates"] > 10
    assert row["paired_width_samples"] > 10
    assert row["weighted_edge_width_px"] < row["raw_edge_width_px"]
    assert row["edge_retention_rate"] > 0.9
    assert row["weighted_offedge_energy_fraction"] < row["raw_offedge_energy_fraction"]


def test_deleting_edges_cannot_count_as_narrower():
    x = np.arange(64, dtype=np.float32)
    line = np.exp(-0.5 * ((x - 32) / 2.0) ** 2)
    raw = torch.from_numpy(np.tile(line, (64, 1))[None])
    row = event_weight_quality_row(raw, torch.zeros_like(raw), "ridge", 0, 0.0, "s")
    assert row["edge_candidates"] > 10
    assert row["edge_retention_rate"] == 0.0
    assert row["paired_width_samples"] == 0
    assert row["edge_width_change_px"] is None


def test_uniform_rescaling_preserves_edge_diagnostics():
    x = np.arange(64, dtype=np.float32)
    line = np.exp(-0.5 * ((x - 32) / 2.0) ** 2)
    raw = torch.from_numpy(np.tile(line, (64, 1))[None])
    row = event_weight_quality_row(raw, raw * 3.0, "ridge", 0, 0.0, "s")
    assert row["edge_candidates"] > 10
    assert row["edge_retention_rate"] == 1.0
    assert abs(row["edge_width_change_px"]) < 1e-5
    assert abs(row["offedge_energy_change"]) < 1e-5
