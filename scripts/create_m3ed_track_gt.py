#!/usr/bin/env python3
"""Prepare, review and export world-static scene point tracks in M3ED.

Depth and GT camera poses project fixed world points into the event camera.
Tracks survive leaving/re-entering the image; out-of-view samples are occluded.
All geometric proposals remain unreviewed until explicitly corrected/confirmed.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import h5py
import numpy as np
import yaml

try:
    import hdf5plugin  # noqa: F401 - register optional codecs
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.representations.event_stack import MixedDensityEventStack
from m3ed_tracking_utils import (
    _m3ed_event_index_at_timestamp,
    _m3ed_make_output_camera,
    _m3ed_rectify_representation,
)

from m3ed_geometry_tracks import GeometryContext, camera_motion_speeds

DEFAULT_CONFIG = "config/exe/prepare_event_representations/m3ed_tracking.yaml"
MAX_TRACKS = 128


class IntegerPixelEventStack(MixedDensityEventStack):
    """Equivalent histogram for integer raw event pixels, without zero splats.

    At integer pixels three of the four bilinear weights are zero. Counting
    signed polarities gives the same float64 image, with much less allocation.
    Fractional-coordinate inputs use the original bilinear implementation.
    """

    def stack_data_bilinear(self, events):
        if events.ndim != 2 or not np.issubdtype(events.dtype, np.integer):
            return super().stack_data_bilinear(events)
        height, width = self.image_shape
        y, x = events[:, 0], events[:, 1]
        if np.any((y < 0) | (y >= height) | (x < 0) | (x >= width)):
            return super().stack_data_bilinear(events)
        index = y.astype(np.int64) * width + x
        polarity = events[:, 3].astype(np.float64)
        polarity[polarity == 0] = -1
        return np.bincount(index, weights=polarity, minlength=height * width).reshape(height, width)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    common = config["common"]
    if common.get("m3ed_task") != "static_tracking":
        raise ValueError("Use a config with common.m3ed_task: static_tracking")
    sides = common.get("m3ed_camera_sides", ["left"])
    if not isinstance(sides, list) or not sides or any(s not in ("left", "right") for s in sides):
        raise ValueError("m3ed_camera_sides must be a nonempty list of left/right")
    if len(sides) != len(set(sides)):
        raise ValueError("Duplicate camera sides")
    directory = common.get("m3ed_tracking_directory", "tracking_annotations")
    if not isinstance(directory, str) or directory in ("", ".", "..") or Path(directory).name != directory:
        raise ValueError("m3ed_tracking_directory must be a single directory name")
    return config


def sequence_paths(config):
    root = Path(config["common"]["dataset_path"])
    if not root.is_dir():
        raise FileNotFoundError(root)
    selected = config["common"].get("sequences")
    if selected is not None:
        if any(Path(str(name)).name != str(name) or str(name) in (".", "..") for name in selected):
            raise ValueError("sequences must contain directory names, not paths")
        return [root / str(name) for name in selected]
    return sorted(path for path in root.iterdir() if path.is_dir())


def validate_source(sequence, config):
    """Validate matched recording files; do not silently borrow other stems."""
    sequence = Path(sequence)
    common = config["common"]
    suffixes = ["data"]
    if common.get("m3ed_require_geometry", True):
        suffixes += ["depth_gt", "pose_gt"]
    paths = {suffix: sequence / f"{sequence.name}_{suffix}.h5" for suffix in suffixes}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError("missing matching files: " + ", ".join(missing))
    with h5py.File(paths["data"], "r") as data:
        for side in common.get("m3ed_camera_sides", ["left"]):
            group = data[f"prophesee/{side}"]
            arrays = [group[key] for key in ("x", "y", "t", "p")]
            n = len(arrays[0])
            if n == 0 or any(a.ndim != 1 or len(a) != n for a in arrays):
                raise ValueError(f"{side}: empty or inconsistent event arrays")
            # Small probes catch unreadable/truncated chunks without loading billions of events.
            probes = np.unique(np.linspace(0, n - 1, min(n, 33)).astype(np.int64))
            ts = np.asarray(group["t"][probes], dtype=np.int64)
            if np.any(np.diff(ts) < 0) or ts[-1] <= ts[0]:
                raise ValueError(f"{side}: non-monotonic/empty event time range")
            for array in arrays:
                array[probes]
            _m3ed_make_output_camera(data, side, config)
    for suffix in suffixes[1:]:
        with h5py.File(paths[suffix], "r") as geometry:
            ts = np.asarray(geometry["ts"], dtype=np.int64)
            poses = geometry["Cn_T_C0"]
            if len(ts) < 2 or np.any(np.diff(ts) <= 0) or poses.shape != (len(ts), 4, 4):
                raise ValueError(f"{suffix}: inconsistent poses/timestamps")
            poses[[0, len(ts) - 1]]
            if suffix == "depth_gt":
                depths = geometry["depth/prophesee/left"]
                if depths.ndim != 3 or len(depths) != len(ts):
                    raise ValueError("depth_gt: inconsistent depth/timestamp lengths")
    return paths["data"]


def detect_camera_motion_start(pose_path, config, lower_us, upper_us, duration_us,
                               geometry=None, data=None):
    """Choose a stable moving segment, after startup transients."""
    common = config["common"]
    if geometry is None:
        geometry = GeometryContext(Path(pose_path).parent,
                                   common.get("m3ed_camera_sides", ["left"])[0], config)
    timeline = geometry.timeline
    timestamps = timeline.timestamps
    translation_speed, angular_speed = camera_motion_speeds(
        timeline, int(common.get("m3ed_motion_smooth_frames", 3)))
    translation_threshold = float(common.get("m3ed_motion_translation_speed_mps", 0.20))
    angular_threshold = float(common.get("m3ed_motion_angular_speed_dps", 5.0))
    consecutive = int(common.get("m3ed_motion_consecutive_frames", 5))
    probe_us = int(round(float(common.get("m3ed_motion_probe_s", 0.3)) * 1e6))
    min_probe = float(common.get("m3ed_motion_min_probe_displacement_px", 4.0))
    min_window = float(common.get("m3ed_motion_min_window_displacement_px", 20.0))
    fraction_threshold = float(common.get("m3ed_motion_min_window_moving_fraction", 0.70))
    if (not np.isfinite([translation_threshold, angular_threshold, min_probe, min_window,
                         fraction_threshold]).all() or min(translation_threshold, angular_threshold,
                         min_probe, min_window) <= 0 or consecutive < 1 or
            not 0 < probe_us <= duration_us or not 0 < fraction_threshold <= 1):
        raise ValueError("Invalid camera/image-motion thresholds")
    lower_us = max(int(lower_us), int(timestamps[0]), int(geometry.depth_timestamps[0]))
    upper_us = min(int(upper_us), int(timestamps[-1]), int(geometry.depth_timestamps[-1]))
    moving = (translation_speed >= translation_threshold) | (angular_speed >= angular_threshold)
    onset = next((i for i in range(len(moving) - consecutive + 1)
                  if np.all(moving[i:i + consecutive])), None)
    if onset is None:
        raise ValueError("No sustained pose motion; startup transient is not a valid window")
    warmup_us = int(round(float(common.get("m3ed_motion_warmup_s", 5.0)) * 1e6))
    lead_in_us = int(round(float(common.get("m3ed_motion_lead_in_s", 0.0)) * 1e6))
    step_us = int(round(float(common.get("m3ed_motion_search_step_s", 0.5)) * 1e6))
    sequence_fraction = float(common.get("m3ed_motion_min_sequence_fraction", 0.15))
    minimum_starts = common.get("m3ed_motion_min_starts_s", {})
    if not isinstance(minimum_starts, dict):
        raise ValueError("m3ed_motion_min_starts_s must map sequence names to seconds")
    minimum_start_s = minimum_starts.get(Path(pose_path).parent.name)
    if minimum_start_s is not None and not np.isfinite(float(minimum_start_s)):
        raise ValueError("m3ed_motion_min_starts_s must contain finite seconds")
    max_angular = float(common.get("m3ed_motion_max_angular_speed_dps", 30.0))
    max_cv = float(common.get("m3ed_motion_max_speed_cv", 0.50))
    max_preview = float(common.get("m3ed_motion_max_preview_displacement_px", 4.0))
    if (warmup_us < 0 or step_us < 1 or not 0 <= sequence_fraction < 1 or
            not np.isfinite([max_angular, max_cv, max_preview]).all() or
            min(max_angular, max_cv, max_preview) <= 0):
        raise ValueError("Invalid motion warmup/search parameters")
    search_start = max(lower_us, int(timestamps[onset]) + warmup_us + lead_in_us,
                       int(timestamps[0] + (timestamps[-1] - timestamps[0]) * sequence_fraction))
    if minimum_start_s is not None:
        search_start = max(search_start, int(round(float(minimum_start_s) * 1e6)))
    candidate_starts = np.arange(search_start, upper_us - duration_us + 1, step_us, dtype=np.int64)
    max_candidates = max(1, int(common.get("m3ed_motion_max_candidates", 64)))
    # Pose-only rejection is cheap: scan at the configured step across the
    # recording, and budget only candidates that need an actual depth read.
    rejected, geometry_checked, last_reason = 0, 0, "no candidate window"
    for candidate_index, start in enumerate(candidate_starts):
        start = int(start)
        first_interval = max(0, int(np.searchsorted(timestamps, start, side="right")) - 1)
        end_interval = min(len(moving), max(first_interval + 1,
                                            int(np.searchsorted(timestamps, start + duration_us))))
        durations = np.maximum(0, np.minimum(timestamps[1:end_interval + 1], start + duration_us)
                               - np.maximum(timestamps[:end_interval], start))
        moving_fraction = float(np.sum(durations * moving[:end_interval]) / duration_us)
        segment = slice(first_interval, min(end_interval, len(translation_speed)))
        segment_speed = translation_speed[segment]
        segment_angular = angular_speed[segment]
        speed_mean = max(float(np.mean(segment_speed)), 1e-9)
        speed_cv = float(np.std(segment_speed) / speed_mean)
        if (moving_fraction < fraction_threshold or
                len(segment_speed) < 2 or np.max(segment_angular) > max_angular or
                speed_cv > max_cv):
            rejected += 1
            last_reason = "startup/unstable or excessively rotating motion"
            continue
        try:
            if geometry_checked >= max_candidates:
                last_reason = "depth candidate budget exhausted"
                break
            geometry_checked += 1
            history_ms = None
            if data is not None:
                history_ms = max(
                    event_history(data[f"prophesee/{side}"], timestamp,
                                  int(common.get("num_events", 2000000)))[3] / 1000
                    for side in common.get("m3ed_camera_sides", ["left"])
                    for timestamp in (start, start + duration_us // 2, start + duration_us)
                )
            metrics = geometry.motion_metrics(
                start, duration_us, probe_us,
                exposure_s=None if history_ms is None else history_ms / 1000)
            if history_ms is not None:
                metrics["max_probed_event_history_ms"] = history_ms
            if (metrics["probe_displacement_px"] < min_probe or
                    metrics["preview_displacement_px"] > max_preview or
                    metrics["window_displacement_px"] < min_window):
                raise ValueError("projected image motion is outside stable preview thresholds")
        except ValueError as exc:
            rejected += 1
            last_reason = str(exc)
            continue
        return start, {
            "pose_onset_index": int(onset), "pose_onset_us": int(timestamps[onset]),
            "pose_onset_s": float(timestamps[onset] / 1e6),
            "translation_speed_mps": float(translation_speed[first_interval]),
            "angular_speed_dps": float(angular_speed[first_interval]),
            "translation_threshold_mps": translation_threshold,
            "angular_threshold_dps": angular_threshold, "consecutive_frames": consecutive,
            "warmup_s": warmup_us / 1e6, "speed_cv": speed_cv,
            "search_lower_s": search_start / 1e6, "min_sequence_fraction": sequence_fraction,
            "minimum_start_s": None if minimum_start_s is None else float(minimum_start_s),
            "max_angular_speed_dps": max_angular, "search_step_s": step_us / 1e6,
            "min_probe_displacement_px": min_probe, "min_window_displacement_px": min_window,
            "moving_fraction": moving_fraction, "min_moving_fraction": fraction_threshold,
            "rejected_candidates": rejected, "candidate_start_index": candidate_index,
            "depth_candidates_checked": geometry_checked,
            "max_preview_displacement_px": max_preview, **metrics,
        }
    raise ValueError(f"No {duration_us / 1e6:g}s window passes sustained camera/image-motion thresholds "
                     f"({rejected} candidates rejected; {last_reason}); "
                     "adjust thresholds or set m3ed_tracking_starts_s explicitly")


def choose_tracking_timestamps(data, sequence_name, config, pose_path=None, geometry=None):
    """Choose a configured-duration stable moving window unless overridden."""
    common = config["common"]
    duration = float(common.get("m3ed_tracking_duration_s", 2.0))
    fps = float(common.get("m3ed_tracking_fps", 25.0))
    intervals = int(round(duration * fps))
    if not np.isfinite([duration, fps]).all() or duration <= 0 or fps <= 0:
        raise ValueError("duration and fps must be finite and positive")
    if intervals < 1 or not np.isclose(intervals, duration * fps):
        raise ValueError("duration * fps must be a positive integer")
    num_events = int(common.get("num_events", 2000000))
    if num_events < 1:
        raise ValueError("num_events must be positive")
    first, last = [], []
    for side in common.get("m3ed_camera_sides", ["left"]):
        ts = data[f"prophesee/{side}/t"]
        if len(ts) <= num_events:
            raise ValueError(f"{side}: insufficient event history")
        first.append(int(ts[num_events - 1]) + 1)
        last.append(int(ts[-1]))
    lower, upper = max(first), min(last)
    duration_us = int(round(duration * 1e6))
    requested = common.get("m3ed_tracking_starts_s", {}).get(
        sequence_name, common.get("m3ed_tracking_start_s")
    )
    if requested is None:
        if pose_path is None:
            raise ValueError("pose_path is required for automatic camera-motion onset selection")
        start, motion = detect_camera_motion_start(
            pose_path, config, lower, upper, duration_us, geometry, data)
    else:
        start, motion = int(round(float(requested) * 1e6)), {"selection": "explicit_start_override"}
    if start < lower or start + duration_us > upper:
        raise ValueError(
            f"{duration:g}-second window not covered by events/history: available [{lower / 1e6}, {upper / 1e6}] s"
        )
    timestamps = np.rint(np.linspace(start, start + duration_us, intervals + 1)).astype(np.int64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("frame interval is smaller than one microsecond")
    return timestamps, motion


def choose_timestamps(data, sequence_name, config, pose_path=None):
    """Compatibility wrapper returning only the selected timestamps."""
    timestamps, _ = choose_tracking_timestamps(data, sequence_name, config, pose_path)
    return timestamps


def render_event_frame(group, timestamp_us, camera, display_ms=10.0, num_events=None):
    """Causal count exposure, matching model history; optional legacy time exposure."""
    if num_events is None:
        half = int(round(float(display_ms) * 500))
        begin = _m3ed_event_index_at_timestamp(group, int(timestamp_us) - half)
        end = _m3ed_event_index_at_timestamp(group, int(timestamp_us) + half)
    else:
        num_events = int(num_events)
        end = _m3ed_event_index_at_timestamp(group, int(timestamp_us))
        begin = end - num_events
        if num_events < 1 or begin < 0:
            raise ValueError("Insufficient causal event history for annotation image")
    h, w = camera["raw_height"], camera["raw_width"]
    counts = np.zeros(h * w, dtype=np.float32)
    previous = None
    # Bound memory even for unusually high event rates.
    for offset in range(begin, end, 500000):
        stop = min(end, offset + 500000)
        times = np.asarray(group["t"][offset:stop], dtype=np.int64)
        if np.any(np.diff(times) < 0) or (previous is not None and times[0] < previous):
            raise ValueError("Non-monotonic events in annotation window")
        if len(times):
            previous = times[-1]
        x = np.asarray(group["x"][offset:stop], dtype=np.int64)
        y = np.asarray(group["y"][offset:stop], dtype=np.int64)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        counts += np.bincount(y[valid] * w + x[valid], minlength=h * w).astype(np.float32)
    frame = _m3ed_rectify_representation(counts.reshape(1, h, w), camera)[0]
    nonzero = frame[frame > 0]
    scale = float(np.percentile(nonzero, 99)) if len(nonzero) else 1.0
    return np.clip(frame * (255.0 / max(scale, 1e-8)), 0, 255).astype(np.uint8)


def event_history(group, timestamp_us, num_events):
    """Return the exact causal event-index window and its elapsed time."""
    end = _m3ed_event_index_at_timestamp(group, int(timestamp_us))
    begin = end - int(num_events)
    if num_events < 1 or begin < 0:
        raise ValueError("Insufficient causal event history for annotation image")
    start_us = int(group["t"][begin])
    duration_us = int(timestamp_us) - start_us
    if duration_us <= 0:
        raise ValueError("Event history has no positive time span")
    return begin, end, start_us, duration_us


def _write_count_previews(group, timestamps, camera, num_events, histories, frames_dir):
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i, (timestamp, history) in enumerate(zip(timestamps, histories)):
        if history[1] - history[0] != int(num_events):
            raise ValueError("Preview event count differs from model history")
        image = render_event_frame(group, int(timestamp), camera, num_events=num_events)
        if not cv2.imwrite(str(frames_dir / f"{i:06d}.png"), image):
            raise OSError("Could not write fixed-count annotation image")


def _legacy_preview_window_id(meta, display_ms):
    """Recover the ID of an unchanged window with the old PNG display."""
    prior = {key: value for key, value in meta.items() if key not in (
        "window_id", "display_num_events", "display_history_start_us",
        "display_history_duration_us")}
    prior.update(display_mode="short_time_exposure", display_ms=float(display_ms))
    return hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()


def _colored_preview_window_id(meta):
    """Recover the ID of a window generated with the earlier color previews."""
    prior = {key: value for key, value in meta.items() if key != "window_id"}
    prior["display_mode"] = "event_time_accumulation"
    return hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()


def _balanced_feature_indices(points, scores, width, height, maximum, rows, cols,
                              max_per_cell=None):
    """Select strong corners in spatial rounds rather than from one cluster."""
    if min(width, height, maximum, rows, cols) < 1:
        raise ValueError("Invalid candidate grid or image size")
    buckets = {}
    for index in np.argsort(-scores, kind="stable"):
        x, y = points[index]
        column = min(cols - 1, int(x * cols / width))
        row = min(rows - 1, int(y * rows / height))
        buckets.setdefault((row, column), []).append(int(index))
    selected = []
    rounds = max(map(len, buckets.values()), default=0)
    if max_per_cell is not None:
        if max_per_cell < 1:
            raise ValueError("max_per_cell must be positive")
        rounds = min(rounds, max_per_cell)
    for rank in range(rounds):
        available = sorted((key for key, bucket in buckets.items() if len(bucket) > rank),
                           key=lambda key: -scores[buckets[key][rank]])
        for key in available:
            selected.append(buckets[key][rank])
            if len(selected) == maximum:
                return selected
    return selected


def _event_corner_candidates(image, support, common, maximum):
    """Use local contrast thresholds so one bright tree cannot hide buildings."""
    h, w = image.shape
    rows, cols = int(common.get("m3ed_auto_grid_rows", 4)), int(common.get("m3ed_auto_grid_cols", 8))
    quality = float(common.get("m3ed_auto_corner_quality", .001))
    distance = float(common.get("m3ed_auto_corner_min_distance", 8.0))
    block = int(common.get("m3ed_auto_corner_block_size", 5))
    floor = float(common.get("m3ed_auto_min_relative_corner_strength", .005))
    response = cv2.cornerMinEigenVal(image, blockSize=block)
    margin = block + 1
    candidates = []
    for row in range(rows):
        ya, yb = row * h // rows, (row + 1) * h // rows
        for col in range(cols):
            xa, xb = col * w // cols, (col + 1) * w // cols
            local_mask = support[ya:yb, xa:xb]
            if not local_mask.any():
                continue
            left, top, right, bottom = max(0, xa - margin), max(0, ya - margin), min(w, xb + margin), min(h, yb + margin)
            mask = np.zeros((bottom - top, right - left), np.uint8)
            mask[ya - top:yb - top, xa - left:xb - left] = local_mask
            found = cv2.goodFeaturesToTrack(
                image[top:bottom, left:right], maxCorners=max(16, maximum),
                qualityLevel=quality, minDistance=distance, blockSize=block,
                mask=mask, useHarrisDetector=False)
            if found is None:
                continue
            points = found.reshape(-1, 2) + [left, top]
            xy = np.rint(points).astype(np.int64)
            strengths = response[xy[:, 1], xy[:, 0]]
            strong = strengths >= strengths.max() * floor
            candidates.extend(zip(points[strong], strengths[strong]))
    # Suppress neighbours across tile borders with the same global spacing.
    candidates.sort(key=lambda item: -float(item[1]))
    selected, strength = [], []
    for point, value in candidates:
        if selected and np.min(np.sum((np.asarray(selected) - point) ** 2, axis=1)) < distance ** 2:
            continue
        selected.append(point)
        strength.append(float(value))
    return np.asarray(selected, dtype=np.float64).reshape(-1, 2), np.asarray(strength)


def _candidate_region_mask(shape, sequence, common):
    """Optional static-scene regions in rectified event-image coordinates."""
    regions = common.get("m3ed_auto_regions", {}).get(sequence)
    if regions is None:
        return np.full(shape, 255, np.uint8)
    mask = np.zeros(shape, np.uint8)
    h, w = shape
    for rectangle in regions:
        if (len(rectangle) != 4 or not np.isfinite(rectangle).all() or
                not 0 <= rectangle[0] < rectangle[2] <= 1 or
                not 0 <= rectangle[1] < rectangle[3] <= 1):
            raise ValueError("m3ed_auto_regions must contain normalized [x0,y0,x1,y1] rectangles")
        x0, y0, x1, y1 = rectangle
        mask[int(np.ceil(y0 * h)):int(np.ceil(y1 * h)),
             int(np.ceil(x0 * w)):int(np.ceil(x1 * w))] = 255
    return mask


def _auto_generate_tracks(frames_dir, meta, common, geometry):
    """Depth-supported corners, ranked for persistence and spatial coverage."""
    image = cv2.imread(str(Path(frames_dir) / "000000.png"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Candidate frame 0 is unreadable")
    maximum = min(MAX_TRACKS, max(1, int(common.get("m3ed_auto_num_points", MAX_TRACKS))))
    quality = float(common.get("m3ed_auto_corner_quality", 0.001))
    min_distance = float(common.get("m3ed_auto_corner_min_distance", 8.0))
    block_size = int(common.get("m3ed_auto_corner_block_size", 5))
    rows = int(common.get("m3ed_auto_grid_rows", 4))
    cols = int(common.get("m3ed_auto_grid_cols", 8))
    strength_floor = float(common.get("m3ed_auto_min_relative_corner_strength", 0.01))
    support_radius = int(common.get("m3ed_auto_temporal_support_radius_px", 3))
    support_intensity = int(common.get("m3ed_auto_temporal_support_min_intensity", 15))
    if (not 0 < quality <= 1 or min_distance < 1 or block_size < 2 or
            min(rows, cols) < 1 or not 0 <= strength_floor <= 1 or
            support_radius < 0 or not 0 <= support_intensity <= 255):
        raise ValueError("Automatic corner parameters are invalid")
    times = meta["timestamps_us"]
    depth = geometry.depth_at(times[0])
    radius = int(common.get("m3ed_geometry_depth_radius", 1))
    if radius < 0:
        raise ValueError("m3ed_geometry_depth_radius must be nonnegative")
    support = np.isfinite(depth).astype(np.uint8) * 255
    support = cv2.dilate(support, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    support &= _candidate_region_mask(image.shape, meta["sequence"], common)
    points, corner_strength = _event_corner_candidates(image, support, common, maximum)
    h, w = image.shape
    if not len(points):
        return []
    world = geometry.world_from_pixels(points, times[0])
    projected, inside = geometry.project_world(world, times)
    valid = inside[0] & np.isfinite(world).all(axis=1)
    points, corner_strength, world = points[valid], corner_strength[valid], world[valid]
    projected, inside = projected[:, valid], inside[:, valid]
    if not len(points):
        return []
    # A projected static landmark should remain event-supported in later
    # frames. This is a soft ranking term, not automatic visibility/occlusion.
    support, observed = np.zeros(len(points)), np.zeros(len(points))
    kernel = np.ones((2 * support_radius + 1, 2 * support_radius + 1), np.uint8)
    probe_indices = np.unique(np.rint(np.linspace(0, len(times) - 1, 5)).astype(int))[1:]
    for frame_index in probe_indices:
        probe = cv2.imread(str(Path(frames_dir) / f"{frame_index:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if probe is None or probe.shape != image.shape:
            raise ValueError(f"Candidate support frame {frame_index} is unreadable")
        nearby_events = cv2.dilate(probe, kernel)
        active = inside[frame_index] & np.isfinite(projected[frame_index]).all(axis=1)
        if not active.any():
            continue
        xy = np.rint(projected[frame_index, active]).astype(np.int64)
        xy[:, 0] = np.clip(xy[:, 0], 0, w - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, h - 1)
        observed[active] += 1
        support[active] += nearby_events[xy[:, 1], xy[:, 0]] >= support_intensity
    visible_fraction = inside.mean(axis=0)
    temporal_fraction = support / np.maximum(observed, 1)
    minimum_support = float(common.get("m3ed_auto_min_temporal_support_by_sequence", {}).get(
        meta["sequence"], common.get("m3ed_auto_min_temporal_support_fraction", 0.0)))
    if not 0 <= minimum_support <= 1:
        raise ValueError("Minimum temporal event support must be in [0,1]")
    if minimum_support > 0:
        reliable = (temporal_fraction >= minimum_support) & (observed >= 2)
        points, corner_strength = points[reliable], corner_strength[reliable]
        projected, inside = projected[:, reliable], inside[:, reliable]
        visible_fraction, temporal_fraction = visible_fraction[reliable], temporal_fraction[reliable]
    scores = corner_strength * (0.4 + 0.6 * visible_fraction) * (0.4 + 0.6 * temporal_fraction)
    max_per_cell = int(common.get("m3ed_auto_max_points_per_cell", max(1, int(np.ceil(maximum / (rows * cols))))))
    # Depth/rectification may shift a detected corner across a tile boundary.
    # Limit density using the actual first annotated positions.
    selected = _balanced_feature_indices(projected[0], scores, w, h, maximum,
                                         rows, cols, max_per_cell)
    tracks = []
    # A first-frame query needs measured depth. Later out-of-view samples stay
    # on the same track, including points that subsequently re-enter the view.
    for index in selected:
        ident = len(tracks)
        tracks.append({
            "id": ident, "object_id": f"candidate_{ident}",
            "static_confirmed": False, "candidate": True,
            "trajectory_source": "depth_pose_static_world",
            "points": [xy.tolist() if np.isfinite(xy).all() else None
                       for xy in projected[:, index]],
            "occluded": (~inside[:, index]).tolist(),
            "reviewed": [False] * len(times),
        })
    return tracks


def pack_path(sequence, side, config):
    return Path(sequence) / config["common"].get("m3ed_tracking_directory", "tracking_annotations") / side


def empty_annotations(meta):
    return {"window_id": meta["window_id"], "tracks": [], "no_static_points": False}


def _has_human_annotation_edits(labels):
    if labels.get("no_static_points") or labels.get("no_dynamic_objects") or labels.get("human_edited"):
        return True
    if "candidate_count" in labels and len(labels.get("tracks", [])) != labels["candidate_count"]:
        return True  # Deleting automatic candidates is a human edit, too.
    for track in labels.get("tracks", []):
        if track.get("static_confirmed") or track.get("dynamic_confirmed") or any(track.get("reviewed", [])):
            return True
        candidate_id = f"candidate_{track.get('id')}"
        if track.get("object_id") != candidate_id:
            return True
    return False


def prepare_sequence(sequence, config, force=False, dry_run=False):
    source = validate_source(sequence, config)
    common = config["common"]
    results = []
    geometry = {side: GeometryContext(sequence, side, config)
                for side in common.get("m3ed_camera_sides", ["left"])}
    with h5py.File(source, "r") as data:
        pose_path = Path(sequence) / f"{Path(sequence).name}_pose_gt.h5"
        requested = common.get("m3ed_tracking_starts_s", {}).get(
            Path(sequence).name, common.get("m3ed_tracking_start_s")
        )
        timestamps, motion = choose_tracking_timestamps(
            data, Path(sequence).name, config,
            pose_path=pose_path if requested is None else None,
            geometry=next(iter(geometry.values())),
        )
        for side in common.get("m3ed_camera_sides", ["left"]):
            context = geometry[side]
            camera = context.camera
            # Explicit overrides still require synchronized geometry coverage.
            context.timeline.at(timestamps)
            context.depth_at(timestamps[0])
            meta = {
                "format_version": 4, "tracking_task": "static_scene",
                "sequence": Path(sequence).name, "side": side,
                "source": str(source.resolve()), "source_size": source.stat().st_size,
                "source_mtime_ns": source.stat().st_mtime_ns,
                "timestamps_us": timestamps.tolist(),
                "duration_s": float((timestamps[-1] - timestamps[0]) / 1e6),
                "height": camera["target_height"], "width": camera["target_width"],
                "K_out": camera["K_out"].tolist(), "K_raw": camera["K_raw"].tolist(),
                "distortion": camera["D"].tolist(), "distortion_model": camera["distortion_model"],
                "resize_mode": camera["resize_mode"], "coordinate_space": "rectified_event_camera_xy_pixels",
                "display_mode": "fixed_event_count",
                "display_num_events": int(common.get("num_events", 2000000)),
                "num_events": int(common.get("num_events", 2000000)),
                "model_history_events": int(common.get("num_events", 2000000)),
                "max_tracks": MAX_TRACKS,
                "trajectory_generator": "depth_pose_static_v6_balanced",
                "trajectory_assumption": "fixed world points; camera ego-motion changes image coordinates",
                "visibility_definition": "inside image and not manually marked occluded; outside/behind camera is occluded",
                "automatic_scene_occlusion_test": False,
                "geometry_sources": _geometry_source_fingerprints(sequence),
                "geometry_relation": {
                    "pose": "Cn_T_C0 maps reference-left-camera coordinates into current-left-camera coordinates",
                    "depth": "depth/prophesee/left is current-left-camera Z depth in metres",
                    "extrinsic": "T_to_prophesee_left maps side-camera coordinates into left-event-camera coordinates",
                    "query_transform": "C_side_t_T_C0 = T_side_left @ C_left_t_T_C0",
                },
                "geometry_config": {key: value for key, value in common.items()
                                    if key in ("height", "width", "m3ed_resize_mode", "m3ed_rect_alpha",
                                               "m3ed_rect_balance", "m3ed_rect_fov_scale", "m3ed_min_depth",
                                               "m3ed_max_depth", "m3ed_geometry_depth_radius",
                                               "m3ed_geometry_max_depth_gap_s",
                                               "m3ed_geometry_depth_spread_m",
                                               "m3ed_geometry_depth_spread_relative")},
                "generation_config": {
                    **{key: value for key, value in common.items()
                       if key.startswith(("m3ed_auto_", "m3ed_motion_"))
                       and key not in ("m3ed_auto_regions",
                                       "m3ed_auto_min_temporal_support_by_sequence")},
                    "m3ed_auto_regions": common.get("m3ed_auto_regions", {}).get(Path(sequence).name),
                    "m3ed_auto_min_temporal_support_fraction": common.get(
                        "m3ed_auto_min_temporal_support_by_sequence", {}).get(
                            Path(sequence).name,
                            common.get("m3ed_auto_min_temporal_support_fraction", 0.0)),
                },
                "selection": "stable sustained motion after startup, with bounded exposure displacement",
                "motion_selection": motion,
            }
            group = data[f"prophesee/{side}"]
            histories = [event_history(group, timestamp, meta["num_events"]) for timestamp in timestamps]
            meta["display_history_start_us"] = [history[2] for history in histories]
            meta["display_history_duration_us"] = [history[3] for history in histories]
            meta["window_id"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
            target = pack_path(sequence, side, config)
            result = {"sequence": Path(sequence).name, "side": side, "path": str(target),
                      "start_s": float(timestamps[0] / 1e6), "end_s": float(timestamps[-1] / 1e6),
                      "frames": len(timestamps), "motion_selection": motion,
                      "num_events": meta["num_events"], "status": "ready" if dry_run else "prepared",
                      "history_duration_ms_min": min(meta["display_history_duration_us"]) / 1000,
                      "history_duration_ms_median": float(np.median(meta["display_history_duration_us"])) / 1000,
                      "history_duration_ms_max": max(meta["display_history_duration_us"]) / 1000}
            if dry_run:
                results.append(result)
                continue
            if target.exists():
                old = read_json(target / "metadata.json")
                labels = read_json(target / "annotations.json")
                matching_window = old.get("window_id") in (
                    meta["window_id"],
                    _legacy_preview_window_id(meta, common.get("m3ed_tracking_display_ms", 20.0)),
                    _colored_preview_window_id(meta))
                if matching_window and labels.get("window_id") == old["window_id"]:
                    preview_path = target / "preview_metadata.json"
                    preview = read_json(preview_path) if preview_path.is_file() else old
                    ready = (preview.get("window_id") == old["window_id"]
                             and preview.get("display_mode") == "fixed_event_count"
                             and preview.get("display_num_events") == meta["num_events"]
                             and preview.get("display_history_start_us") == meta["display_history_start_us"]
                             and preview.get("display_history_duration_us") == meta["display_history_duration_us"]
                             and all((target / "frames" / f"{i:06d}.png").is_file()
                                     for i in range(len(timestamps))))
                    if ready and not force:
                        result["status"] = "exists"
                        results.append(result)
                        continue
                    if ready and force and _has_human_annotation_edits(labels):
                        raise ValueError(f"{target}: annotations already exist; do not force-rebuild a reviewed pack")
                    # Only PNGs and a sidecar change. Keep the hashed original
                    # metadata, window ID, annotations, GT and event stack.
                    temporary = Path(tempfile.mkdtemp(prefix=f".{side}.preview.", dir=target.parent))
                    try:
                        _write_count_previews(group, timestamps, camera, meta["num_events"],
                                              histories, temporary / "frames")
                        updated = {"window_id": old["window_id"]}
                        for key in ("display_mode", "display_num_events",
                                    "display_history_start_us", "display_history_duration_us"):
                            updated[key] = meta[key]
                        atomic_json(temporary / "preview_metadata.json", updated)
                        (target / "frames").mkdir(exist_ok=True)
                        for i in range(len(timestamps)):
                            os.replace(temporary / "frames" / f"{i:06d}.png",
                                       target / "frames" / f"{i:06d}.png")
                        os.replace(temporary / "preview_metadata.json", preview_path)
                    finally:
                        shutil.rmtree(temporary, ignore_errors=True)
                    result["status"] = "previews_updated"
                    results.append(result)
                    continue
                if _has_human_annotation_edits(labels):
                    raise ValueError(f"{target}: annotations already exist; use another tracking directory for a new window")
                if not force:
                    raise ValueError(f"{target}: window/config changed or incomplete; use --force to rebuild unannotated data")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=f".{side}.", dir=target.parent))
            try:
                _write_count_previews(group, timestamps, camera, meta["num_events"],
                                      histories, temporary / "frames")
                atomic_json(temporary / "metadata.json", meta)
                labels = empty_annotations(meta)
                labels["tracks"] = _auto_generate_tracks(temporary / "frames", meta, common, context)
                labels["candidate_count"] = len(labels["tracks"])
                labels["candidate_source"] = (
                    "strong depth-supported event corners + temporal event support + "
                    "spatially balanced selection + interpolated GT pose projection; "
                    "fixed world points, no optical flow; out-of-view marked occluded; human review required"
                )
                if not labels["tracks"]:
                    raise ValueError("No first-frame depth-supported feature trajectories; sequence skipped")
                result["candidate_count"] = len(labels["tracks"])
                result["out_of_view_track_count"] = sum(any(t["occluded"]) for t in labels["tracks"])
                atomic_json(temporary / "annotations.json", labels)
                # Only replace unannotated packs after all frames were successfully written.
                if target.exists():
                    shutil.rmtree(target)
                os.replace(temporary, target)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            results.append(result)
    return results


def prepare_dataset(config, force=False, dry_run=False):
    report = []
    cv2.setNumThreads(1)
    for sequence in sequence_paths(config):
        try:
            rows = prepare_sequence(sequence, config, force, dry_run)
            report.extend(rows)
            for row in rows:
                print(f"[{row['status'].upper()}] {row['sequence']}/{row['side']}: "
                      f"{row['start_s']:.6f}--{row['end_s']:.6f}s, {row['frames']} frames, "
                      f"{row['num_events']:,} events/frame, history "
                      f"{row['history_duration_ms_min']:.3f}--{row['history_duration_ms_max']:.3f} ms", flush=True)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
            report.append({"sequence": sequence.name, "status": "skipped", "reason": str(exc)})
            print(f"[SKIP] {sequence.name}: {exc}", flush=True)
    path = Path(config["common"].get("m3ed_tracking_report", "output/m3ed_tracking/prepare_report.json"))
    atomic_json(path, report)
    return report


def validate_annotations(meta, labels, final=False):
    if meta.get("tracking_task") != "static_scene":
        raise ValueError("Legacy task metadata: prepare a new static-scene annotation directory")
    if labels.get("window_id") != meta["window_id"]:
        raise ValueError("Annotation window_id does not match images/timestamps")
    tracks = labels.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("tracks must be a list")
    if len(tracks) > MAX_TRACKS:
        raise ValueError(f"At most {MAX_TRACKS} tracks/points per image are allowed")
    no_static = labels.get("no_static_points", False)
    if type(no_static) is not bool or (no_static and tracks):
        raise ValueError("no_static_points requires an empty track list")
    if final and not tracks and not no_static:
        raise ValueError("No annotations: mark no reliable static points or annotate tracks first")
    seen = set()
    t = len(meta["timestamps_us"])
    for track in tracks:
        ident = track.get("id")
        if type(ident) is not int or ident < 0 or ident in seen:
            raise ValueError("Track ids must be unique nonnegative integers")
        seen.add(ident)
        if not isinstance(track.get("object_id"), str) or not track["object_id"].strip():
            raise ValueError(f"Track {ident}: object_id is required")
        if type(track.get("static_confirmed", False)) is not bool:
            raise ValueError("static_confirmed must be a boolean")
        if final and track.get("static_confirmed") is not True:
            raise ValueError(f"Track {ident}: world-static scene point not confirmed")
        points, reviewed, occluded = (track.get(key, []) for key in ("points", "reviewed", "occluded"))
        if any(not isinstance(values, list) or len(values) != t for values in (points, reviewed, occluded)):
            raise ValueError(f"Track {ident}: expected {t} positions, review and occlusion flags")
        for i, (point, checked, hidden) in enumerate(zip(points, reviewed, occluded)):
            if type(checked) is not bool or type(hidden) is not bool:
                raise ValueError("Review and occlusion flags must be booleans")
            if final and not checked:
                raise ValueError(f"Track {ident}, frame {i}: unreviewed position/occlusion state")
            if point is None:
                if (checked or final) and not hidden:
                    raise ValueError(f"Track {ident}, frame {i}: missing position")
                if final and i == 0:
                    raise ValueError(f"Track {ident}: first-frame query must be visible")
                continue
            if (not isinstance(point, list) or len(point) != 2 or
                    any(type(v) not in (int, float) for v in point) or not np.isfinite(point).all()):
                raise ValueError(f"Track {ident}, frame {i}: invalid xy position")
            inside = 0 <= point[0] < meta["width"] and 0 <= point[1] < meta["height"]
            if not inside and not hidden:
                raise ValueError(f"Track {ident}, frame {i}: out of image must be marked occluded")
            if final and i == 0 and (hidden or not inside):
                raise ValueError(f"Track {ident}: first-frame query must be visible")
    return tracks


def propose_track(pack, meta, track, start):
    """Reproject from depth/pose anchors; preserve every human-reviewed position."""
    if (not 0 <= start < len(meta["timestamps_us"]) or track["points"][start] is None
            or track["occluded"][start]):
        raise ValueError("Select a visible annotated starting point/frame")
    if meta.get("trajectory_generator") not in (
            "depth_pose_static_v4", "depth_pose_static_v5_balanced",
            "depth_pose_static_v6_balanced"):
        raise ValueError("Prepare a depth/pose window before requesting geometric trajectories")
    _validate_geometry_sources(meta)
    geometry = GeometryContext(Path(meta["source"]).parent, meta["side"],
                               {"common": meta["geometry_config"]})
    if not np.allclose(geometry.camera["K_out"], meta["K_out"], rtol=0, atol=1e-8):
        raise ValueError("Geometry camera differs from annotation coordinate plane")
    track = copy.deepcopy(track)
    times = meta["timestamps_us"]
    anchors = [start] + [i for i in range(start + 1, len(times))
                         if track["reviewed"][i] and not track["occluded"][i]
                         and track["points"][i] is not None]
    for number, anchor in enumerate(anchors):
        stop = anchors[number + 1] if number + 1 < len(anchors) else len(times)
        world = geometry.world_from_pixels([track["points"][anchor]], times[anchor])
        if not np.isfinite(world).all():
            raise ValueError(f"No measured depth near the point in frame {anchor}; correct it manually")
        projected, inside = geometry.project_world(world, times[anchor:stop])
        for offset, i in enumerate(range(anchor + 1, stop), start=1):
            if track["reviewed"][i]:
                continue  # Preserve reviewed invisible states as well as visible anchors.
            xy = projected[offset, 0]
            track["points"][i] = xy.tolist() if np.isfinite(xy).all() else None
            track["occluded"][i] = not bool(inside[offset, 0])
            track["reviewed"][i] = False
    track["trajectory_source"] = "depth_pose_static_world_with_manual_anchors"
    return track


def _geometry_source_fingerprints(sequence):
    return [{"path": str(path.resolve()), "size": path.stat().st_size,
             "mtime_ns": path.stat().st_mtime_ns}
            for path in (Path(sequence) / f"{Path(sequence).name}_{suffix}.h5"
                         for suffix in ("depth_gt", "pose_gt"))]


def _validate_geometry_sources(meta):
    for item in meta.get("geometry_sources", []):
        path = Path(item["path"])
        if (not path.is_file() or path.stat().st_size != item["size"] or
                path.stat().st_mtime_ns != item["mtime_ns"]):
            raise ValueError("Depth/pose source changed; prepare a new window before regenerating tracks")


def finalize_pack(pack):
    meta, labels = read_json(pack / "metadata.json"), read_json(pack / "annotations.json")
    _validate_geometry_sources(meta)
    tracks = validate_annotations(meta, labels, final=True)
    destination = pack / "tracks_gt.h5"
    if not tracks:
        # An explicit empty-window decision invalidates older exported labels.
        destination.unlink(missing_ok=True)
        (pack / "tracks.gt.txt").unlink(missing_ok=True)
        (pack / "tracks.visibility.txt").unlink(missing_ok=True)
        return {"status": "no_static_points", "path": str(pack), "tracks": 0}
    tracks = sorted(tracks, key=lambda row: row["id"])
    trajectory = np.asarray([[xy if xy is not None else [np.nan, np.nan]
                              for xy in track["points"]] for track in tracks],
                            dtype=np.float32).transpose(1, 0, 2)
    valid = np.isfinite(trajectory).all(axis=-1)
    in_frame = (valid & (trajectory[..., 0] >= 0) & (trajectory[..., 0] < meta["width"])
                & (trajectory[..., 1] >= 0) & (trajectory[..., 1] < meta["height"]))
    hidden = np.asarray([track["occluded"] for track in tracks], dtype=np.bool_).T
    visibility = in_frame & ~hidden
    timestamps = np.asarray(meta["timestamps_us"], dtype=np.int64)
    temporary = destination.with_suffix(".h5.tmp")
    try:
        with h5py.File(temporary, "w") as output:
            output.create_dataset("trajectory", data=trajectory, compression="gzip")
            output.create_dataset("valid", data=valid)
            output.create_dataset("in_frame", data=in_frame)
            output.create_dataset("visibility", data=visibility)
            output.create_dataset("occluded", data=~visibility)
            output.create_dataset("query_points", data=np.c_[np.zeros(len(tracks)), trajectory[0]].astype(np.float32))
            output.create_dataset("timestamps_us", data=timestamps)
            output.create_dataset("timestamps", data=timestamps / 1e6)
            output.create_dataset("timestamps_relative", data=(timestamps - timestamps[0]) / 1e6)
            output.create_dataset("track_ids", data=[track["id"] for track in tracks])
            output.create_dataset("object_ids", data=[track["object_id"] for track in tracks], dtype=h5py.string_dtype())
            output.create_dataset("human_reviewed", data=np.ones(trajectory.shape[:2], dtype=np.bool_))
            output.create_dataset("intrinsics", data=np.asarray(meta["K_out"]))
            for key in ("window_id", "sequence", "side", "coordinate_space", "duration_s", "width", "height"):
                output.attrs[key] = meta[key]
            output.attrs["gt_source"] = "human_reviewed_static_scene_point_annotations"
            output.attrs["initialization_source"] = meta.get("trajectory_generator", "manual")
            output.attrs["initialization_assumption"] = meta.get("trajectory_assumption", "none")
            output.attrs["static_only"] = True
            output.attrs["tracking_task"] = "static_scene"
            output.attrs["occlusion_evaluated"] = True
            output.attrs["visibility_is_placeholder"] = False
            output.attrs["visibility_source"] = "field_of_view_and_manual_annotations"
            output.attrs["automatic_scene_occlusion_test"] = False
            output.attrs["valid_definition"] = "finite front-camera projection; may be outside image or occluded"
            confirmation = labels.get("review_confirmation", {})
            output.attrs["review_method"] = confirmation.get("method", "per_frame_ui_review")
            if confirmation:
                output.attrs["review_note"] = confirmation["note"]
                output.attrs["review_confirmed_at_utc"] = confirmation["confirmed_at_utc"]
            output.attrs["annotation_sha256"] = hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    rows = np.asarray([[track["id"], timestamp / 1e6, *trajectory[i, j]]
                       for j, track in enumerate(tracks) for i, timestamp in enumerate(timestamps)])
    # Existing feature tracking utilities expect [id, absolute_seconds, x, y].
    text_path = pack / "tracks.gt.txt"
    temporary_text = text_path.with_suffix(".txt.tmp")
    np.savetxt(temporary_text, rows, fmt=["%d", "%.6f", "%.6f", "%.6f"])
    os.replace(temporary_text, text_path)
    visibility_rows = [[track["id"], timestamp / 1e6, int(visibility[i, j]), int(valid[i, j])]
                       for j, track in enumerate(tracks) for i, timestamp in enumerate(timestamps)]
    text_path = pack / "tracks.visibility.txt"
    temporary_text = text_path.with_suffix(".txt.tmp")
    np.savetxt(temporary_text, visibility_rows, fmt=["%d", "%.6f", "%d", "%d"])
    os.replace(temporary_text, text_path)
    return {"status": "exported", "path": str(destination), "tracks": len(tracks)}


def prepared_packs(config):
    return {f"{sequence.name}/{side}": pack_path(sequence, side, config)
            for sequence in sequence_paths(config)
            for side in config["common"].get("m3ed_camera_sides", ["left"])
            if (pack_path(sequence, side, config) / "metadata.json").is_file()}


def finalize_dataset(config):
    report = []
    for name, pack in prepared_packs(config).items():
        try:
            result = finalize_pack(pack)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            result = {"status": "pending", "reason": str(exc)}
        result["sample"] = name
        print(json.dumps(result, ensure_ascii=False), flush=True)
        report.append(result)
    atomic_json(Path(config["common"].get("m3ed_tracking_report", "output/m3ed_tracking/prepare_report.json")).with_name("finalize_report.json"), report)
    return report


def confirm_dataset(config, note):
    """Record the user's explicit confirmation of all retained static tracks.

    This is an explicit CLI action, never part of automatic preparation. Keep
    the original draft and distinguish whole-window review from UI clicks.
    """
    if not note or not note.strip():
        raise ValueError("confirm requires --note describing the human confirmation")
    for name, pack in prepared_packs(config).items():
        meta, labels = read_json(pack / "metadata.json"), read_json(pack / "annotations.json")
        validate_annotations(meta, labels)
        if not labels["tracks"] and not labels.get("no_static_points"):
            raise ValueError(f"{name}: empty unconfirmed window")
        confirmed = copy.deepcopy(labels)
        for track in confirmed["tracks"]:
            track["static_confirmed"] = True
            track["reviewed"] = [True] * len(meta["timestamps_us"])
        validate_annotations(meta, confirmed, final=True)
        digest = hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
        backup = pack / f"annotations.before_confirmation.{digest[:12]}.json"
        if not backup.exists():
            atomic_json(backup, labels)
        confirmed["human_edited"] = True
        confirmed["review_confirmation"] = {
            "method": "explicit_user_batch_confirmation", "note": note.strip(),
            "confirmed_at_utc": datetime.now(timezone.utc).isoformat(),
            "prior_annotations_sha256": digest,
        }
        atomic_json(pack / "annotations.json", confirmed)
        print(f"[CONFIRMED] {name}: {len(confirmed['tracks'])} static tracks", flush=True)
    return finalize_dataset(config)


def prepare_tracking_representations(config, args):
    """Event-only test mode called by prepare_event_representations.py."""
    report = []
    for name, pack in prepared_packs(config).items():
        try:
            meta = read_json(pack / "metadata.json")
            _validate_geometry_sources(meta)
            # Validate reviewed labels before spending time generating test inputs.
            labels = read_json(pack / "annotations.json")
            validate_annotations(meta, labels, final=True)
            if not labels["tracks"]:
                continue
            expected_hash = hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
            with h5py.File(pack / "tracks_gt.h5", "r") as ground_truth:
                if (ground_truth.attrs.get("annotation_sha256") != expected_hash or
                        ground_truth.attrs.get("window_id") != meta["window_id"] or
                        not np.array_equal(ground_truth["timestamps_us"][:], meta["timestamps_us"])):
                    raise ValueError("Ground truth is stale; finalize the current annotations first")
            source = validate_source(Path(meta["source"]).parent, config)
            if (source.resolve() != Path(meta["source"]) or source.stat().st_size != meta["source_size"] or
                    source.stat().st_mtime_ns != meta["source_mtime_ns"]):
                raise ValueError("Raw source changed since annotation preparation")
            with h5py.File(source, "r") as data:
                camera = _m3ed_make_output_camera(data, meta["side"], config)
                if (camera["target_height"] != meta["height"] or camera["target_width"] != meta["width"] or
                        not np.allclose(camera["K_out"], meta["K_out"], rtol=0, atol=1e-8)):
                    raise ValueError("Preprocessing camera differs from annotated coordinate plane")
                rep_config = copy.deepcopy(config["event_representation"])
                rep_config["image_shape"] = (camera["raw_height"], camera["raw_width"])
                if rep_config.get("representation_name") != "event_stack" or rep_config.get("centered_channels", False):
                    raise ValueError("Static-scene tracking supports causal event_stack representations")
                converter = IntegerPixelEventStack(**{key: value for key, value in rep_config.items()
                                                      if key != "representation_name"})
                num_events = int(config["common"]["num_events"])
                if meta.get("num_events") is not None and num_events != meta["num_events"]:
                    raise ValueError("num_events differs from recorded model history; prepare a matching window first")
                signature = hashlib.sha256(json.dumps({"representation": rep_config, "num_events": num_events}, sort_keys=True).encode()).hexdigest()
                destination = pack / "event_representations" / f"event_stack_{config['common'].get('save_prefix', 'static')}.h5"
                if destination.exists() and not args.force:
                    with h5py.File(destination, "r") as previous:
                        if (previous.attrs.get("window_id") == meta["window_id"] and
                                previous.attrs.get("representation_sha256") == signature and
                                len(previous["representations"]) == len(meta["timestamps_us"]) and
                                np.array_equal(previous["timestamps_us"][:], meta["timestamps_us"])):
                            print(f"[EXISTS] {destination}", flush=True)
                            report.append({"sample": name, "status": "exists"})
                            continue
                    raise ValueError("Representation config changed; use --force")
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".h5.tmp")
                try:
                    with h5py.File(temporary, "w") as output:
                        representations = None
                        group = data[f"prophesee/{meta['side']}"]
                        for i, timestamp in enumerate(meta["timestamps_us"]):
                            end = _m3ed_event_index_at_timestamp(group, timestamp)
                            begin = end - num_events
                            if begin < 0:
                                raise ValueError("Insufficient causal event history")
                            events = np.stack([np.asarray(group[key][begin:end]) for key in ("y", "x", "t", "p")], axis=1)
                            if np.any(np.diff(events[:, 2]) < 0):
                                raise ValueError("Non-monotonic events")
                            boundary = ((events[:, 0] >= 0) & (events[:, 0] < camera["raw_height"]) &
                                        (events[:, 1] >= 0) & (events[:, 1] < camera["raw_width"]))
                            representation = _m3ed_rectify_representation(converter(events[boundary]), camera)
                            if not np.isfinite(representation).all():
                                raise ValueError("Non-finite event representation")
                            if representations is None:
                                representations = output.create_dataset("representations", shape=(len(meta["timestamps_us"]), *representation.shape), dtype=np.float32, chunks=(1, *representation.shape), compression="lzf")
                            representations[i] = representation
                        output.create_dataset("timestamps_us", data=meta["timestamps_us"])
                        output.create_dataset("timestamps", data=np.asarray(meta["timestamps_us"]) / 1e6)
                        output.create_dataset("intrinsics", data=camera["K_out"])
                        output.attrs["window_id"] = meta["window_id"]
                        output.attrs["representation_sha256"] = signature
                        output.attrs["num_events"] = num_events
                        output.attrs["channel_overlap"] = bool(rep_config.get("channel_overlap", False))
                        output.attrs["coordinate_space"] = meta["coordinate_space"]
                        output.attrs["contains_depth_derived_gt"] = False
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
            report.append({"sample": name, "status": "prepared", "path": str(destination)})
            print(f"[SAVED] {destination}", flush=True)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
            print(f"[SKIP] {name}: {exc}", flush=True)
            report.append({"sample": name, "status": "skipped", "reason": str(exc)})
    atomic_json(Path(config["common"].get("m3ed_tracking_report", "output/m3ed_tracking/prepare_report.json")).with_name("representations_report.json"), report)
    return report


def make_handler(config):
    packs = prepared_packs(config)
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def respond(self, value, status=200, mime="application/json; charset=utf-8"):
            payload = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            try:
                parsed = urlparse(self.path)
                if parsed.path == "/":
                    return self.respond(Path(__file__).with_name("m3ed_annotation.html").read_bytes(), mime="text/html; charset=utf-8")
                if parsed.path == "/api/sequences":
                    return self.respond(list(packs))
                query = parse_qs(parsed.query)
                pack = packs[query["id"][0]]
                if parsed.path == "/api/sample":
                    meta = read_json(pack / "metadata.json")
                    preview_path = pack / "preview_metadata.json"
                    if preview_path.is_file():
                        preview = read_json(preview_path)
                        if preview.get("window_id") != meta["window_id"]:
                            raise ValueError("Preview metadata belongs to a different window")
                        meta.update(preview)
                    return self.respond({"metadata": meta, "annotations": read_json(pack / "annotations.json")})
                if parsed.path == "/frame":
                    index = int(query["index"][0])
                    meta = read_json(pack / "metadata.json")
                    if not 0 <= index < len(meta["timestamps_us"]):
                        raise ValueError("Frame outside window")
                    return self.respond((pack / "frames" / f"{index:06d}.png").read_bytes(), mime="image/png")
                self.respond({"error": "Unknown endpoint"}, 404)
            except (OSError, KeyError, ValueError) as exc:
                self.respond({"error": str(exc)}, 400)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 20000000:
                    raise ValueError("Invalid annotation request size")
                body = json.loads(self.rfile.read(size))
                pack = packs[body["id"]]
                meta = read_json(pack / "metadata.json")
                labels = body["annotations"]
                validate_annotations(meta, labels)
                with lock:
                    if self.path == "/api/propose":
                        track = next(t for t in labels["tracks"] if t["id"] == body["track_id"])
                        return self.respond(propose_track(pack, meta, track, int(body["frame"])))
                    if self.path not in ("/api/save", "/api/finalize"):
                        return self.respond({"error": "Unknown endpoint"}, 404)
                    if self.path == "/api/finalize":
                        validate_annotations(meta, labels, final=True)
                    # Draft edits invalidate previous GT so stale labels cannot be evaluated.
                    for filename in ("tracks_gt.h5", "tracks.gt.txt", "tracks.visibility.txt"):
                        (pack / filename).unlink(missing_ok=True)
                    labels["human_edited"] = True
                    atomic_json(pack / "annotations.json", labels)
                    result = finalize_pack(pack) if self.path == "/api/finalize" else {"status": "saved"}
                    return self.respond(result)
            except (OSError, KeyError, ValueError, TypeError, StopIteration, cv2.error) as exc:
                self.respond({"error": str(exc)}, 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "serve", "finalize", "confirm", "inspect"))
    parser.add_argument("--note", help="Human confirmation note; required for explicit whole-dataset confirm")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--force", action="store_true", help="Rebuild unannotated packs only")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command in ("prepare", "inspect"):
        report = prepare_dataset(config, force=args.force, dry_run=args.command == "inspect")
        if not any(row["status"] != "skipped" for row in report):
            raise SystemExit("No usable sequences; see prepare_report.json")
    elif args.command in ("finalize", "confirm"):
        report = confirm_dataset(config, args.note) if args.command == "confirm" else finalize_dataset(config)
        if not report or any(row["status"] == "pending" for row in report):
            raise SystemExit("Some annotations remain pending; see finalize_report.json")
    else:
        if not prepared_packs(config):
            raise SystemExit("No prepared windows; run prepare first")
        server = ThreadingHTTPServer((args.host, args.port), make_handler(config))
        print(f"Annotation UI: http://{args.host}:{server.server_port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
