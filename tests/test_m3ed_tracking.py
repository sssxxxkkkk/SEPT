"""Synthetic regression tests; no synthetic labels are written to real M3ED."""
import copy
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import create_m3ed_track_gt as gt
import prepare_event_representations as preparation
from m3ed_tracking_utils import _m3ed_event_index_at_timestamp
from m3ed_geometry_tracks import GeometryContext, PoseTimeline, camera_motion_speeds
from check_m3ed_geometry import audit_sequence, depth_residuals
from src.data.m3ed_tracking import (feature_age_metrics, normalize_events,
                                     read_tracking_sample, tracking_metrics)
from src.model.etap.inference_loader import _get_checkpoint_args, _resolve_model_config
from eval_m3ed_tracking import (event_stack_image, model_inputs, predict_online,
                                render_saved_videos)
import torch
from src.representations.event_stack import MixedDensityEventStack


@pytest.fixture
def recording(tmp_path):
    sequence = tmp_path / "moving_scene"
    sequence.mkdir()
    timestamps = np.arange(0, 4000001, 1000, dtype=np.int64)
    with h5py.File(sequence / "moving_scene_data.h5", "w") as data:
        for side in ("left", "right"):
            group = data.create_group(f"prophesee/{side}")
            for name, values in {"t": timestamps, "x": 16 + (timestamps // 100000) % 30,
                                 "y": 16 + (timestamps // 1000) % 10,
                                 "p": (timestamps // 1000) % 2}.items():
                group.create_dataset(name, data=values)
            group.create_dataset("ms_map_idx", data=np.searchsorted(timestamps, np.arange(4002) * 1000))
            calib = group.create_group("calib")
            calib.create_dataset("intrinsics", data=[50, 50, 32, 24])
            calib.create_dataset("distortion_coeffs", data=np.zeros(4))
            calib.create_dataset("distortion_model", data=np.bytes_("radtan"))
            calib.create_dataset("resolution", data=[64, 48])
            calib.create_dataset("T_to_prophesee_left", data=np.eye(4))
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "w") as f:
            geometry_ts = np.arange(0, 4000001, 100000, dtype=np.int64)
            f.create_dataset("ts", data=geometry_ts)
            f.create_dataset("Cn_T_C0", data=np.repeat(np.eye(4)[None], len(geometry_ts), axis=0))
            if suffix == "depth_gt":
                f.create_dataset("depth/prophesee/left", data=np.ones((len(geometry_ts), 48, 64), dtype=np.float32))
    config = {"common": {"dataset_path": str(tmp_path), "m3ed_task": "static_tracking",
                         "m3ed_camera_sides": ["left"], "height": 48, "width": 64,
                         "m3ed_resize_mode": "native", "m3ed_tracking_duration_s": 2.0,
                         "m3ed_tracking_fps": 2.0, "m3ed_tracking_start_s": 1.0,
                         "m3ed_tracking_directory": "tracking_annotations", "num_events": 200,
                         "save_prefix": "test", "m3ed_tracking_report": str(tmp_path / "report.json")},
              "event_representation": {"representation_name": "event_stack", "num_stacks": 3,
                                       "interpolation": "bilinear", "channel_overlap": True,
                                       "centered_channels": False}}
    return sequence, config


def reviewed_labels(meta):
    labels = gt.empty_annotations(meta)
    labels["tracks"] = [{"id": 7, "object_id": "synthetic_static_landmark",
                         "static_confirmed": True,
                         "occluded": [False] * len(meta["timestamps_us"]),
                         "points": [[20.0 + i, 20.0] for i in range(len(meta["timestamps_us"]))],
                         "reviewed": [True] * len(meta["timestamps_us"])}]
    return labels


def test_mismatched_stems_are_not_borrowed(recording):
    sequence, config = recording
    wrong = sequence.parent / "wrong_directory"
    wrong.mkdir()
    for path in sequence.glob("*.h5"):
        (wrong / path.name).symlink_to(path)
    with pytest.raises(ValueError, match="missing matching"):
        gt.validate_source(wrong, config)
    report = gt.prepare_dataset(config, dry_run=True)
    assert [r["status"] for r in report] == ["ready", "skipped"]
    assert not (wrong / "tracking_annotations").exists()


def test_exact_duration_including_endpoints_and_same_stereo_times(recording):
    sequence, config = recording
    config["common"]["m3ed_camera_sides"] = ["left", "right"]
    with h5py.File(sequence / "moving_scene_data.h5") as source:
        times = gt.choose_timestamps(source, sequence.name, config)
    assert times.tolist() == [1000000, 1500000, 2000000, 2500000, 3000000]
    rows = gt.prepare_sequence(sequence, config, dry_run=True)
    assert rows[0]["start_s"] == rows[1]["start_s"]
    config["common"]["m3ed_tracking_start_s"] = 3.5
    with h5py.File(sequence / "moving_scene_data.h5") as source:
        with pytest.raises(ValueError, match="not covered"):
            gt.choose_timestamps(source, sequence.name, config)


def test_three_second_window_has_seventy_six_frames(recording):
    sequence, config = recording
    config["common"].update(m3ed_tracking_duration_s=3.0, m3ed_tracking_fps=25.0,
                            m3ed_tracking_start_s=1.0)
    with h5py.File(sequence / "moving_scene_data.h5") as source:
        timestamps = gt.choose_timestamps(source, sequence.name, config)
    assert len(timestamps) == 76
    assert timestamps[0] == 1000000
    assert timestamps[-1] == 4000000
    np.testing.assert_array_equal(np.diff(timestamps), np.full(75, 40000))


def test_balanced_feature_selection_covers_sparse_image_regions():
    points = np.array([[1, 2], [2, 4], [3, 6], [4, 8], [7, 10],
                       [70, 2], [72, 4], [74, 6]], dtype=float)
    scores = np.array([10, 9, 8, 7, 6, 5, 4, 3], dtype=float)
    selected = gt._balanced_feature_indices(points, scores, 100, 20, 4, 1, 2)
    assert sum(points[i, 0] < 50 for i in selected) == 2
    assert sum(points[i, 0] >= 50 for i in selected) == 2
    assert selected == [0, 5, 1, 6]
    assert gt._balanced_feature_indices(points, scores, 100, 20, 4, 1, 2,
                                        max_per_cell=1) == [0, 5]


def test_candidate_region_mask_limits_initial_queries():
    mask = gt._candidate_region_mask((20, 40), "example", {
        "m3ed_auto_regions": {"example": [[0.0, 0.5, 0.5, 1.0]]},
    })
    assert np.count_nonzero(mask) == 10 * 20
    assert np.count_nonzero(mask[:10]) == 0
    assert np.count_nonzero(mask[:, 20:]) == 0
    with pytest.raises(ValueError, match="normalized"):
        gt._candidate_region_mask((20, 40), "example", {
            "m3ed_auto_regions": {"example": [[0.0, 0.5, 1.2, 1.0]]},
        })


def test_local_corner_detection_preserves_lower_contrast_region():
    image = np.zeros((40, 80), dtype=np.uint8)
    cv2.rectangle(image, (8, 8), (30, 30), 255, -1)
    cv2.rectangle(image, (48, 8), (70, 30), 40, -1)
    points, strengths = gt._event_corner_candidates(
        image, np.full_like(image, 255),
        {"m3ed_auto_grid_rows": 1, "m3ed_auto_grid_cols": 2,
         "m3ed_auto_corner_quality": 0.1}, 16)
    assert len(points) == len(strengths)
    assert np.any(points[:, 0] < 40)
    assert np.any(points[:, 0] >= 40)


def test_camera_motion_onset_selection_and_bounded_auto_candidates(recording):
    sequence, config = recording
    config = copy.deepcopy(config)
    config["common"].pop("m3ed_tracking_start_s")
    config["common"].update({
        "m3ed_motion_smooth_frames": 1,
        "m3ed_motion_consecutive_frames": 1,
        "m3ed_motion_translation_speed_mps": 0.01,
        "m3ed_motion_angular_speed_dps": 100.0,
        "m3ed_auto_num_points": 255,
        "m3ed_motion_min_probe_displacement_px": 0.5,
        "m3ed_motion_min_window_displacement_px": 4.0,
        "m3ed_motion_warmup_s": 0.0,
        "m3ed_motion_min_sequence_fraction": 0.0,
    })
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as pose:
            poses = pose["Cn_T_C0"][:]
            poses[:, 0, 3] = pose["ts"][:] / 1e6 * 0.1
            pose["Cn_T_C0"][:] = poses
    with h5py.File(sequence / "moving_scene_data.h5", "r") as data:
        timestamps, motion = gt.choose_tracking_timestamps(
            data, sequence.name, config, sequence / "moving_scene_pose_gt.h5"
        )
    assert motion["pose_onset_us"] == 0
    assert motion["probe_displacement_px"] >= 0.5
    assert motion["window_displacement_px"] >= 4
    assert timestamps[-1] - timestamps[0] == 2000000
    gt.prepare_sequence(sequence, config, force=True)
    labels = gt.read_json(gt.pack_path(sequence, "left", config) / "annotations.json")
    assert 0 < len(labels["tracks"]) <= 128
    assert all(not track["reviewed"][0] for track in labels["tracks"])


@pytest.mark.parametrize("broken_map", [False, True])
def test_event_lower_bound_handles_duplicates_empty_and_bad_accelerator(tmp_path, broken_map):
    values = np.sort(np.random.default_rng(2).integers(5000, 40000, 3000))
    with h5py.File(tmp_path / "index.h5", "w") as f:
        g = f.create_group("events")
        g.create_dataset("t", data=values)
        mapping = np.searchsorted(values, np.arange(42) * 1000)
        if broken_map:
            mapping[:] = len(values) // 2  # Invalid accelerator must not affect correctness.
            mapping[::2] += 10
        g.create_dataset("ms_map_idx", data=mapping)
        for query in np.r_[-1, 0, values[::7], np.arange(4900, 41000, 123), 1000000]:
            assert _m3ed_event_index_at_timestamp(g, query) == np.searchsorted(values, query)
        empty = f.create_group("empty")
        empty.create_dataset("t", shape=(0,), dtype=np.int64)
        assert _m3ed_event_index_at_timestamp(empty, 0) == 0


def test_exports_only_reviewed_static_tracks_and_aligned_representations(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    assert len(list((pack / "frames").glob("*.png"))) == 5
    assert cv2.imread(str(pack / "frames/000002.png")).shape[:2] == (48, 64)
    with pytest.raises(ValueError, match="world-static"):
        gt.finalize_pack(pack)
    labels = reviewed_labels(meta)
    for changed, match in [("static", "world-static"), ("review", "unreviewed"),
                           ("missing", "missing position"), ("bounds", "out of image"),
                           ("window", "window_id")]:
        draft = copy.deepcopy(labels)
        if changed == "static": draft["tracks"][0]["static_confirmed"] = False
        if changed == "review": draft["tracks"][0]["reviewed"][2] = False
        if changed == "missing": draft["tracks"][0]["points"][2] = None
        if changed == "bounds": draft["tracks"][0]["points"][2] = [64.0, 1.0]
        if changed == "window": draft["window_id"] = "different-window"
        with pytest.raises(ValueError, match=match):
            gt.validate_annotations(meta, draft, final=True)
    gt.atomic_json(pack / "annotations.json", labels)
    result = gt.finalize_pack(pack)
    assert result["status"] == "exported"
    with h5py.File(pack / "tracks_gt.h5") as f:
        assert f["trajectory"].shape == (5, 1, 2)
        assert f["query_points"][:].tolist() == [[0, 20, 20]]
        assert f["timestamps_us"][-1] - f["timestamps_us"][0] == 2000000
        assert f.attrs["occlusion_evaluated"]
        assert f.attrs["static_only"]
        assert f["visibility"][:].all()
        assert not f.attrs["visibility_is_placeholder"]
        assert f["track_ids"][:].tolist() == [7]
    txt = np.loadtxt(pack / "tracks.gt.txt")
    assert txt.shape == (5, 4)
    np.testing.assert_array_equal(txt[:, 1], np.arange(1.0, 3.01, .5))
    assert gt.prepare_sequence(sequence, config)[0]["status"] == "exists"
    with pytest.raises(ValueError, match="annotations already exist"):
        gt.prepare_sequence(sequence, config, force=True)
    report = gt.prepare_tracking_representations(config, SimpleNamespace(force=False))
    assert report[0]["status"] == "prepared"
    with h5py.File(report[0]["path"]) as f:
        assert f["representations"].shape == (5, 3, 48, 64)
        np.testing.assert_array_equal(f["timestamps_us"][:], meta["timestamps_us"])
        assert f.attrs["window_id"] == meta["window_id"]
        assert np.isfinite(f["representations"][:]).all()
    assert gt.prepare_tracking_representations(config, SimpleNamespace(force=False))[0]["status"] == "exists"
    config["common"]["width"] = 32
    config["common"]["m3ed_resize_mode"] = "stretch"
    rejected = gt.prepare_tracking_representations(config, SimpleNamespace(force=True))
    assert rejected[0]["status"] == "skipped"
    assert "coordinate plane" in rejected[0]["reason"]


def test_no_static_point_window_is_excluded(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    gt.atomic_json(pack / "annotations.json", reviewed_labels(meta))
    gt.finalize_pack(pack)
    labels = gt.empty_annotations(meta)
    labels["no_static_points"] = True
    gt.atomic_json(pack / "annotations.json", labels)
    assert gt.finalize_pack(pack)["status"] == "no_static_points"
    assert not (pack / "tracks_gt.h5").exists()


def test_legacy_failed_rebuild_preserves_existing_outputs(recording):
    sequence, config = recording
    config["common"]["m3ed_force_rebuild"] = True
    output = sequence / "event_representations/event_stack_test_left.h5"
    output.parent.mkdir()
    output.write_bytes(b"existing user output")
    with h5py.File(sequence / "moving_scene_depth_gt.h5", "r+") as depth:
        del depth["Cn_T_C0"]
    with pytest.raises(KeyError, match="missing"):
        preparation.process_m3ed_sequence(sequence, config, SimpleNamespace(force=True))
    assert output.read_bytes() == b"existing user output"


def test_static_entry_point_and_stale_annotation_guard(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    labels = reviewed_labels(gt.read_json(pack / "metadata.json"))
    gt.atomic_json(pack / "annotations.json", labels)
    with pytest.raises(RuntimeError, match="No reviewed"):
        preparation.process_m3ed_dataset(config, SimpleNamespace(force=False))
    gt.finalize_pack(pack)
    preparation.process_m3ed_dataset(config, SimpleNamespace(force=False))
    labels["tracks"][0]["points"][1][0] += 1
    gt.atomic_json(pack / "annotations.json", labels)
    rows = gt.prepare_tracking_representations(config, SimpleNamespace(force=False))
    assert rows[0]["status"] == "skipped"
    assert "stale" in rows[0]["reason"]


def test_geometry_projection_and_manual_anchors(recording):
    sequence, config = recording
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as f:
            poses = f["Cn_T_C0"][:]
            poses[:, 0, 3] = -f["ts"][:] / 1e6 * 0.1
            f["Cn_T_C0"][:] = poses
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    # f=50, z=1, camera speed=.1m/s -> exactly -5 pixels/second.
    track = {"id": 0, "object_id": "test", "static_confirmed": False,
             "points": [[30, 30], None, [31, 29], None, None],
             "occluded": [False] * 5,
             "reviewed": [True, False, True, False, False]}
    proposed = gt.propose_track(pack, meta, track, 0)
    assert proposed["points"][1] == pytest.approx([27.5, 30], abs=1e-6)
    assert proposed["points"][2] == [31, 29]  # Preserve and re-anchor human correction.
    assert proposed["points"][-1] == pytest.approx([26, 29], abs=1e-6)
    assert proposed["reviewed"] == [True, False, True, False, False]
    assert proposed["static_confirmed"] is False
    assert track["points"][1] is None


def test_static_candidates_survive_leaving_and_reentering_view(recording):
    sequence, config = recording
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as source:
            times = source["ts"][:] / 1e6
            poses = source["Cn_T_C0"][:]
            # A static z=1 plane, camera goes right by .8m and returns.
            poses[:, 0, 3] = -.8 * np.maximum(0, 1 - np.abs(times - 2))
            source["Cn_T_C0"][:] = poses
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta, labels = gt.read_json(pack / "metadata.json"), gt.read_json(pack / "annotations.json")
    returning = [t for t in labels["tracks"] if t["occluded"][2] and not t["occluded"][-1]]
    assert returning, "Do not drop tracks that leave and re-enter the image"
    track = returning[0]
    assert track["points"][2][0] == pytest.approx(track["points"][0][0] - 40)
    assert track["points"][-1] == pytest.approx(track["points"][0])
    labels["tracks"] = [track]
    track["reviewed"] = [True] * 5
    track["static_confirmed"] = True
    gt.atomic_json(pack / "annotations.json", labels)
    gt.finalize_pack(pack)
    with h5py.File(pack / "tracks_gt.h5") as output:
        assert output["valid"][:, 0].all()  # Finite off-image xy remains useful.
        assert not output["in_frame"][2, 0]
        assert not output["visibility"][2, 0]
        assert output["occluded"][2, 0]
        assert output["visibility"][-1, 0]
        assert output["track_ids"][:].tolist() == [track["id"]]
    visibility = np.loadtxt(pack / "tracks.visibility.txt")
    assert visibility[2, 2:].tolist() == [0, 1]
    # Invisible GT samples still align with all five model-input timestamps.
    result = gt.prepare_tracking_representations(config, SimpleNamespace(force=False))[0]
    assert result["status"] == "prepared"
    with h5py.File(result["path"]) as output:
        np.testing.assert_array_equal(output["timestamps_us"][:], meta["timestamps_us"])


def test_behind_camera_projection_has_no_fabricated_coordinate(recording):
    sequence, config = recording
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as source:
            times = source["ts"][:] / 1e6
            poses = source["Cn_T_C0"][:]
            poses[:, 2, 3] = -2 * np.maximum(0, 1 - np.abs(times - 2))
            source["Cn_T_C0"][:] = poses
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    labels = gt.read_json(pack / "annotations.json")
    labels["tracks"] = labels["tracks"][:1]
    track = labels["tracks"][0]
    assert track["points"][2] is None
    assert track["occluded"][2]
    assert track["points"][-1] == pytest.approx(track["points"][0])
    track["reviewed"] = [True] * 5
    track["static_confirmed"] = True
    gt.atomic_json(pack / "annotations.json", labels)
    gt.finalize_pack(pack)
    with h5py.File(pack / "tracks_gt.h5") as output:
        assert np.isnan(output["trajectory"][2, 0]).all()
        assert not output["valid"][2, 0]
        assert not output["visibility"][2, 0]
        assert output["visibility"][-1, 0]


def test_manual_occlusion_and_visible_first_frame_query(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    labels = reviewed_labels(meta)
    track = labels["tracks"][0]
    track["occluded"][1] = True  # Inside image, but reviewer cannot see it.
    track["points"][2] = None
    track["occluded"][2] = True
    gt.validate_annotations(meta, labels, final=True)
    gt.atomic_json(pack / "annotations.json", labels)
    gt.finalize_pack(pack)
    with h5py.File(pack / "tracks_gt.h5") as output:
        assert output["in_frame"][1, 0] and output["valid"][1, 0]
        assert not output["visibility"][1, 0]
        assert not output["valid"][2, 0]
    track["occluded"][0] = True
    with pytest.raises(ValueError, match="first-frame query must be visible"):
        gt.validate_annotations(meta, labels, final=True)
    track["points"][0] = None
    with pytest.raises(ValueError, match="first-frame query must be visible"):
        gt.validate_annotations(meta, labels, final=True)


def test_regeneration_preserves_reviewed_occlusion_states(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    track = reviewed_labels(meta)["tracks"][0]
    track["points"][1] = None
    track["occluded"][1] = True
    track["reviewed"] = [True, True, False, False, False]
    proposed = gt.propose_track(pack, meta, track, 0)
    assert proposed["points"][1] is None
    assert proposed["occluded"][1] and proposed["reviewed"][1]
    assert proposed["points"][2] == pytest.approx(track["points"][0])
    assert not proposed["occluded"][2]
    with pytest.raises(ValueError, match="visible annotated"):
        gt.propose_track(pack, meta, track, 1)


def test_motion_probes_need_not_stay_inside_view(recording):
    sequence, config = recording
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as source:
            poses = source["Cn_T_C0"][:]
            poses[:, 0, 3] = -source["ts"][:] / 1e6
            source["Cn_T_C0"][:] = poses
    geometry = GeometryContext(sequence, "left", config)
    metrics = geometry.motion_metrics(1000000, 2000000, 300000)
    actual_history = geometry.motion_metrics(1000000, 2000000, 300000, exposure_s=.2)
    assert metrics["in_frame_probe_points"] == 0
    assert metrics["depth_probe_points"] >= 64
    assert metrics["window_displacement_px"] == pytest.approx(100)
    assert actual_history["preview_displacement_px"] == pytest.approx(
        10 * metrics["preview_displacement_px"])


def test_legacy_dynamic_task_cannot_be_silently_exported(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    meta = gt.read_json(gt.pack_path(sequence, "left", config) / "metadata.json")
    labels = reviewed_labels(meta)
    del meta["tracking_task"]
    with pytest.raises(ValueError, match="Legacy task metadata"):
        gt.validate_annotations(meta, labels, final=True)
    config["common"]["m3ed_task"] = "dynamic_tracking"
    with pytest.raises(ValueError, match="static_tracking"):
        preparation.process_m3ed_dataset(config, SimpleNamespace(force=False))


def test_camera_centre_interpolation_does_not_mistake_rotation_for_translation():
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, :3, :3] = cv2.Rodrigues(np.array([0., 0., np.pi / 2]))[0]
    centre = np.array([2., 3., 0.])
    for pose in poses:
        pose[:3, 3] = -pose[:3, :3] @ centre
    timeline = PoseTimeline([0, 1000000], poses)
    translation, angular = camera_motion_speeds(timeline, 1)
    assert translation[0] == pytest.approx(0, abs=1e-12)
    assert angular[0] == pytest.approx(90)
    middle = timeline.at([500000])[0]
    np.testing.assert_allclose(-middle[:3, :3].T @ middle[:3, 3], centre, atol=1e-12)
    np.testing.assert_allclose(middle[:3, :3],
                              cv2.Rodrigues(np.array([0., 0., np.pi / 4]))[0], atol=1e-12)
    with pytest.raises(ValueError, match="outside pose"):
        timeline.at([-1])


def test_geometric_depth_time_compensation_and_stereo_projection(recording):
    sequence, config = recording
    with h5py.File(sequence / "moving_scene_data.h5", "r+") as data:
        transform = data["prophesee/right/calib/T_to_prophesee_left"][:]
        transform[0, 3] = 0.2
        data["prophesee/right/calib/T_to_prophesee_left"][:] = transform
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as f:
            poses = f["Cn_T_C0"][:]
            poses[:, 2, 3] = -f["ts"][:] / 1e6 * 0.1
            f["Cn_T_C0"][:] = poses
    left, right = (GeometryContext(sequence, side, config) for side in ("left", "right"))
    assert left.depth_at(1050000)[24, 32] == pytest.approx(.995, abs=1e-9)
    world = left.world_from_pixels([[32, 24]], 1000000)
    uv, valid = right.project_world(world, [1000000])
    assert valid[0, 0]
    assert uv[0, 0] == pytest.approx([22, 24], abs=1e-9)
    # Missing measurement must stay missing.
    with h5py.File(sequence / "moving_scene_depth_gt.h5", "r+") as depth:
        depth["depth/prophesee/left"][:] = np.nan
    blank = GeometryContext(sequence, "left", config)
    assert not np.isfinite(blank.world_from_pixels([[32, 24]], 1000000)).any()


def test_pose_motion_alone_does_not_select_visually_static_distant_scene(recording):
    sequence, config = recording
    config["common"].pop("m3ed_tracking_start_s")
    config["common"]["m3ed_motion_warmup_s"] = 0
    config["common"]["m3ed_motion_min_sequence_fraction"] = 0
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as f:
            poses = f["Cn_T_C0"][:]
            poses[:, 0, 3] = f["ts"][:] / 1e6 * .3
            f["Cn_T_C0"][:] = poses
            if suffix == "depth_gt":
                f["depth/prophesee/left"][:] = 100.
    with h5py.File(sequence / "moving_scene_data.h5") as data:
        with pytest.raises(ValueError, match="image-motion thresholds"):
            gt.choose_tracking_timestamps(data, sequence.name, config,
                                          sequence / "moving_scene_pose_gt.h5")


def test_count_preview_and_model_history_must_match(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    gt.atomic_json(pack / "annotations.json", reviewed_labels(meta))
    gt.finalize_pack(pack)
    config["common"]["num_events"] += 1
    report = gt.prepare_tracking_representations(config, SimpleNamespace(force=True))
    assert "num_events differs" in report[0]["reason"]


def test_annotation_preview_shows_fixed_count_and_true_elapsed_time(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    assert meta["display_mode"] == "fixed_event_count"
    assert meta["display_num_events"] == 200
    assert meta["num_events"] == meta["model_history_events"] == 200
    assert meta["max_tracks"] == 128
    assert meta["display_history_start_us"][0] == 800000
    assert meta["display_history_duration_us"][0] == 200000
    original = cv2.imread(str(pack / "frames/000000.png"), cv2.IMREAD_UNCHANGED)
    assert original.ndim == 2
    with h5py.File(sequence / "moving_scene_data.h5", "r+") as data:
        group = data["prophesee/left"]
        geometry = GeometryContext(sequence, "left", config)
        np.testing.assert_array_equal(
            gt.render_event_frame(group, 1000000, geometry.camera, num_events=200), original)
        # An older event in the fixed-count history must affect the display;
        # each PNG is no longer restricted to a short exposure.
        group["x"][850] = 20
        group["y"][850] = 20
        changed = gt.render_event_frame(group, 1000000, geometry.camera, num_events=200)
    assert np.any(changed != original)


@pytest.mark.parametrize("old_mode", ["short_time_exposure", "event_time_accumulation"])
def test_prepare_upgrades_legacy_previews_without_touching_reviewed_gt(recording, old_mode):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    if old_mode == "short_time_exposure":
        old = {k: v for k, v in meta.items() if k not in (
            "display_num_events", "display_history_start_us", "display_history_duration_us")}
        old["display_mode"] = old_mode
        old["display_ms"] = 20.0
        old["window_id"] = gt._legacy_preview_window_id(meta, 20.0)
    else:
        old = dict(meta)
        old["display_mode"] = old_mode
        old["window_id"] = gt._colored_preview_window_id(meta)
    gt.atomic_json(pack / "metadata.json", old)
    gt.atomic_json(pack / "annotations.json", reviewed_labels(old))
    gt.finalize_pack(pack)
    assert gt.prepare_tracking_representations(config, SimpleNamespace(force=False))[0]["status"] == "prepared"
    annotations_before = (pack / "annotations.json").read_bytes()
    metadata_before = (pack / "metadata.json").read_bytes()
    ground_truth_before = (pack / "tracks_gt.h5").read_bytes()
    event_stack_before = (pack / "event_representations/event_stack_test.h5").read_bytes()
    with h5py.File(sequence / "moving_scene_data.h5") as data:
        camera = GeometryContext(sequence, "left", config).camera
        if old_mode == "short_time_exposure":
            old_preview = gt.render_event_frame(data["prophesee/left"], 1000000, camera, display_ms=20)
        else:
            old_preview = cv2.applyColorMap(
                gt.render_event_frame(data["prophesee/left"], 1000000, camera, num_events=200),
                cv2.COLORMAP_JET)
        cv2.imwrite(str(pack / "frames/000000.png"), old_preview)
    assert gt.prepare_sequence(sequence, config)[0]["status"] == "previews_updated"
    updated = gt.read_json(pack / "preview_metadata.json")
    assert updated["window_id"] == old["window_id"]
    assert updated["display_mode"] == "fixed_event_count"
    assert updated["display_history_duration_us"][0] == 200000
    assert cv2.imread(str(pack / "frames/000000.png"), cv2.IMREAD_UNCHANGED).ndim == 2
    assert (pack / "metadata.json").read_bytes() == metadata_before
    assert (pack / "annotations.json").read_bytes() == annotations_before
    assert (pack / "tracks_gt.h5").read_bytes() == ground_truth_before
    assert (pack / "event_representations/event_stack_test.h5").read_bytes() == event_stack_before
    assert gt.prepare_sequence(sequence, config)[0]["status"] == "exists"
    assert read_tracking_sample(pack, "event_stack_test").window_id == old["window_id"]
    server = ThreadingHTTPServer(("127.0.0.1", 0), gt.make_handler(config))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/sample?id=moving_scene/left") as response:
            served = json.load(response)
        assert served["metadata"]["display_mode"] == "fixed_event_count"
        assert served["metadata"]["display_history_duration_us"][0] == 200000
        assert served["metadata"]["window_id"] == old["window_id"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_maximum_128_includes_manually_added_tracks(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    meta = gt.read_json(gt.pack_path(sequence, "left", config) / "metadata.json")
    labels = reviewed_labels(meta)
    labels["tracks"] = [dict(copy.deepcopy(labels["tracks"][0]), id=i) for i in range(129)]
    with pytest.raises(ValueError, match="At most 128"):
        gt.validate_annotations(meta, labels)


def test_reject_mismatched_depth_pose_frames_and_timestamps(recording):
    sequence, config = recording
    path = sequence / "moving_scene_depth_gt.h5"
    with h5py.File(path, "r+") as depth:
        poses = depth["Cn_T_C0"][:]
        poses[:, 0, 3] = .1
        depth["Cn_T_C0"][:] = poses
    with pytest.raises(ValueError, match="inconsistent timestamps/camera poses"):
        GeometryContext(sequence, "left", config)
    with h5py.File(path, "r+") as depth:
        depth["Cn_T_C0"][:] = np.eye(4)[None]
        depth["ts"][:] += 100
    with pytest.raises(ValueError, match="inconsistent timestamps/camera poses"):
        GeometryContext(sequence, "left", config)


def test_depth_edges_cannot_lend_foreground_depth_to_background(recording):
    sequence, config = recording
    with h5py.File(sequence / "moving_scene_depth_gt.h5", "r+") as depth:
        depth["depth/prophesee/left"][:, :, 32:] = 10.
    geometry = GeometryContext(sequence, "left", config)
    assert not np.isfinite(geometry.world_from_pixels([[31, 24]], 1000000)).any()
    assert np.isfinite(geometry.world_from_pixels([[20, 24]], 1000000)).all()


def test_saved_integer_pixel_reprojection_keeps_depth_neighbour_choice(recording):
    sequence, config = recording
    with h5py.File(sequence / "moving_scene_depth_gt.h5", "r+") as depth:
        raw = depth["depth/prophesee/left"][:]
        raw[:] = np.inf
        raw[:, 24, 19], raw[:, 24, 21] = 1.0, 1.01
        depth["depth/prophesee/left"][:] = raw
    geometry = GeometryContext(sequence, "left", config)
    original = geometry.world_from_pixels([[20, 24]], 1000000)
    restored = geometry.world_from_pixels([[20 + 5e-11, 24 - 1e-11]], 1000000)
    np.testing.assert_array_equal(restored, original)


def test_geometry_audit_roundtrip_and_static_plane_depth_residual(recording):
    sequence, config = recording
    result = audit_sequence(sequence, config)
    assert result["status"] == "checked"
    assert result["depth_pose_max_timestamp_difference_us"] == 0
    assert result["raw_distortion_roundtrip_p95_px"] < 1e-9
    assert result["cross_frame_depth"]["median_depth_residual_m"] == pytest.approx(0)
    assert result["cross_frame_depth"]["fraction_within_0_20m_plus_5percent"] == 1


def test_motion_selection_waits_past_startup(recording):
    sequence, config = recording
    config["common"].pop("m3ed_tracking_start_s")
    config["common"].update({
        "m3ed_motion_smooth_frames": 1, "m3ed_motion_consecutive_frames": 1,
        "m3ed_motion_warmup_s": 1., "m3ed_motion_min_sequence_fraction": 0.,
        "m3ed_motion_translation_speed_mps": .01, "m3ed_motion_angular_speed_dps": 100.,
        "m3ed_motion_min_probe_displacement_px": .5,
        "m3ed_motion_min_window_displacement_px": 4.,
        "m3ed_motion_min_starts_s": {"moving_scene": 1.5},
    })
    for suffix in ("pose_gt", "depth_gt"):
        with h5py.File(sequence / f"moving_scene_{suffix}.h5", "r+") as poses:
            transforms = poses["Cn_T_C0"][:]
            transforms[:, 0, 3] = poses["ts"][:] / 1e6 * .1
            poses["Cn_T_C0"][:] = transforms
    with h5py.File(sequence / "moving_scene_data.h5") as data:
        times, motion = gt.choose_tracking_timestamps(
            data, sequence.name, config, sequence / "moving_scene_pose_gt.h5")
    assert times[0] >= motion["pose_onset_us"] + 1000000
    assert times[0] >= 1500000
    assert motion["minimum_start_s"] == 1.5
    assert motion["speed_cv"] < .01


def test_annotation_http_api_and_invalid_export(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    server = ThreadingHTTPServer(("127.0.0.1", 0), gt.make_handler(config))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(origin + "/api/sequences") as response:
            assert json.load(response) == ["moving_scene/left"]
        with urlopen(origin + "/api/sample?id=moving_scene/left") as response:
            sample = json.load(response)
        body = {"id": "moving_scene/left", "annotations": sample["annotations"]}
        request = Request(origin + "/api/finalize", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 400
        body["annotations"] = reviewed_labels(sample["metadata"])
        request = Request(origin + "/api/finalize", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request) as response:
            assert json.load(response)["status"] == "exported"
        # A subsequent draft edit invalidates the prior export.
        body["annotations"]["tracks"][0]["reviewed"][1] = False
        request = Request(origin + "/api/save", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request) as response:
            assert json.load(response)["status"] == "saved"
        assert not (gt.pack_path(sequence, "left", config) / "tracks_gt.h5").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_explicit_user_confirmation_preserves_draft_and_provenance(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    original = gt.read_json(pack / "annotations.json")
    with pytest.raises(ValueError, match="requires --note"):
        gt.confirm_dataset(config, None)
    report = gt.confirm_dataset(config, "User checked and accepted these static-scene candidates")
    assert report[0]["status"] == "exported"
    backup, = pack.glob("annotations.before_confirmation.*.json")
    assert gt.read_json(backup) == original
    labels = gt.read_json(pack / "annotations.json")
    assert all(t["static_confirmed"] and all(t["reviewed"]) for t in labels["tracks"])
    assert labels["review_confirmation"]["method"] == "explicit_user_batch_confirmation"
    with h5py.File(pack / "tracks_gt.h5") as output:
        assert output.attrs["review_method"] == "explicit_user_batch_confirmation"
        assert "User checked" in output.attrs["review_note"]


def test_m3ed_reader_aligns_tracks_and_events_and_rejects_stale_data(recording):
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    labels = reviewed_labels(meta)
    labels["tracks"][0]["points"][2] = None
    labels["tracks"][0]["occluded"][2] = True
    gt.atomic_json(pack / "annotations.json", labels)
    gt.finalize_pack(pack)
    report = gt.prepare_tracking_representations(config, SimpleNamespace(force=False))
    sample = read_tracking_sample(pack, "event_stack_test")
    assert sample.voxels.shape == (5, 3, 48, 64)
    assert np.isnan(sample.trajectory[2, 0]).all()
    assert not sample.valid[2, 0] and not sample.visibility[2, 0]
    assert sample.queries.tolist() == [[0, 20, 20]]
    with h5py.File(report[0]["path"], "r+") as representation:
        representation["timestamps_us"][1] += 1
    with pytest.raises(ValueError, match="time/camera mismatch"):
        read_tracking_sample(pack, "event_stack_test")


def test_input_resize_maps_queries_and_preserves_empty_channels():
    voxels = torch.zeros((3, 2, 4, 8))
    voxels[:, 0, 1:3, 2:5] = torch.arange(1, 19).reshape(3, 2, 3).float()
    queries = torch.tensor([[0., 7., 3.]])
    normalized, resized_queries, scale = model_inputs(voxels, queries, [8, 16])
    assert normalized.shape == (1, 3, 2, 8, 16)
    assert torch.isfinite(normalized).all()
    assert not normalized[:, :, 1].any()
    assert resized_queries[0, 0].tolist() == pytest.approx([0, 15, 7])
    np.testing.assert_allclose((resized_queries[0, :, 1:] / scale).numpy(), queries[:, 1:].numpy())
    assert queries.tolist() == [[0, 7, 3]]
    assert not normalize_events(torch.zeros((2, 3, 4, 4))).any()


def test_event_stack_video_background_uses_full_fixed_count_history():
    overlap = np.array([[[2., -1., 0.]], [[-4., 3., 0.]]], dtype=np.float32)
    image = event_stack_image(overlap, channel_overlap=True)
    np.testing.assert_array_equal(image[0, :, 0], [255, 63, 128])
    disjoint = np.array([[[1., 0., 0.]], [[1., -1., 0.]]], dtype=np.float32)
    image = event_stack_image(disjoint, channel_overlap=False)
    np.testing.assert_array_equal(image[0, :, 0], [255, 63, 128])


def test_m3ed_metrics_mask_nan_occlusions_and_use_256_coordinates():
    gt_xy = np.array([[[0., 0.]], [[10., 10.]], [[np.nan, np.nan]], [[12., 10.]]])
    visible = np.array([[True], [True], [False], [True]])
    predictions = np.nan_to_num(gt_xy, nan=100.)
    predictions[0] = 999  # Query frame must not contribute to any score.
    result = tracking_metrics(gt_xy, visible, predictions, visible, 640, 360)
    assert result["epe_px"] == 0
    assert result["occlusion_accuracy"] == result["average_jaccard"] == result["average_pts_within_thresh"] == 1
    predicted_visible = visible.copy()
    predicted_visible[2] = True
    result = tracking_metrics(gt_xy, visible, predictions, predicted_visible, 640, 360)
    assert result["epe_px"] == 0 and result["occlusion_accuracy"] == pytest.approx(2 / 3)
    assert result["average_jaccard"] == pytest.approx(2 / 3)
    predictions[1, 0, 0] += 5  # Two pixels in 256-normalized x; native EPE=2.5.
    result = tracking_metrics(gt_xy, visible, predictions, visible, 640, 360)
    assert result["epe_px"] == pytest.approx(2.5)
    assert result["pts_within_1"] == .5
    assert result["pts_within_2"] == .5  # TAP-Vid uses strict < threshold.
    assert result["pts_within_4"] == 1


def test_feature_age_includes_immediate_failures_and_threshold_sweep():
    timestamps = np.arange(5, dtype=np.int64) * 1_000_000
    gt_xy = np.zeros((5, 2, 2), dtype=np.float32)
    visible = np.ones((5, 2), bool)
    pred = gt_xy.copy()
    pred[3, 0, 0] = 6  # Last correct t=2, opportunity=4s -> age .5 at 5px.
    pred[1, 1, 0] = 100  # Immediate failure: zero lifetime.
    result, curve = feature_age_metrics(gt_xy, visible, pred, timestamps, 5, [1, 5, 10])
    assert result["feature_age_tracks"] == 2
    assert result["fa"] == pytest.approx((.5 + .5 + 1) / 3)
    assert result["fa_at_fa_threshold"] == pytest.approx(.5)
    assert result["efa_at_fa_threshold"] == pytest.approx(.25)
    assert result["efa"] == pytest.approx((.25 + .25 + .5) / 3)
    assert result["fa_seconds"] == 2
    assert result["fa_inlier_ratio"] == .5
    assert result["fa_inlier_ratio_mean"] == .5
    assert [r["fa"] for r in curve] == [.5, .5, 1]
    assert [r["efa"] for r in curve] == [.25, .25, .5]
    assert all(r["efa"] == pytest.approx(r["fa"] * r["inlier_ratio"]) for r in curve)


def test_feature_age_report_sync_preserves_unrelated_metrics(tmp_path):
    import csv
    from benchmark_m3ed_tracking import sync_inference_results, AGE_METRIC_KEYS

    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    csv_path = tmp_path / "sequence_metrics.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sequence", "fa", "efa", "epe_px"])
        writer.writeheader()
        writer.writerows([{"sequence": "test/left", "fa": .2, "efa": .3, "epe_px": 4},
                          {"sequence": "average", "fa": .2, "efa": .3, "epe_px": 4}])
    (tmp_path / "feature_age_thresholds.csv").write_text("sequence,threshold_px,fa,efa,inlier_ratio\n")
    (tmp_path / "summary.json").write_text(json.dumps({
        "average": {"fa": .2, "efa": .3, "epe_px": 4},
        "samples": [{"sample": "test/left", "window_id": "window",
                     "annotation_sha256": "annotation"}], "protocol": {"epe": "keep"},
    }))
    scores = {key: .8 for key in AGE_METRIC_KEYS}
    rows = [{"sequence": "test/left", "feature_age_tracks": 2,
             "feature_age_excluded_tracks": 0, **scores}]
    provenance = [{"sequence": "test/left", "window_id": "window",
                   "annotation_sha256": "annotation"}]
    curve = [{"sequence": "test/left", "threshold_px": 5, "fa": .8,
              "efa": .8, "inlier_ratio": 1}]
    sync_inference_results(pred_dir, rows, curve, scores, provenance, 5, [5])
    with csv_path.open(newline="") as stream:
        saved_rows = list(csv.DictReader(stream))
    assert float(saved_rows[0]["fa"]) == .8
    assert float(saved_rows[0]["fa_at_fa_threshold"]) == .8
    assert float(saved_rows[0]["epe_px"]) == 4
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["average"]["fa"] == .8
    assert saved["average"]["epe_px"] == 4
    assert saved["protocol"]["epe"] == "keep"
    with pytest.raises(ValueError, match="different annotation window"):
        sync_inference_results(pred_dir, rows, curve, scores,
                               [{**provenance[0], "annotation_sha256": "other"}], 5, [5])


def test_feature_age_ends_at_first_occlusion_and_ignores_reentry():
    timestamps = np.arange(5, dtype=np.int64) * 1_000_000
    gt_xy = np.zeros((5, 1, 2), np.float32)
    visible = np.array([[True], [True], [False], [True], [True]])
    gt_xy[2, 0] = [1000, 1000]  # Finite out-of-view GT is excluded, too.
    pred = gt_xy.copy()
    pred[2:] = 9999
    result, _ = feature_age_metrics(gt_xy, visible, pred, timestamps)
    assert result["fa"] == result["efa"] == 1
    assert result["fa_seconds"] == 1
    gt_xy[2, 0] = np.nan  # Behind-camera NaN has the same invisible semantics.
    result, _ = feature_age_metrics(gt_xy, visible, pred, timestamps)
    assert result["fa"] == result["efa"] == 1


def test_feature_age_uses_real_timestamps_and_last_correct_boundary():
    timestamps = np.array([1_000_000, 1_100_000, 1_900_000, 3_000_000])
    gt_xy = np.zeros((4, 1, 2))
    visible = np.ones((4, 1), bool)
    pred = gt_xy.copy()
    pred[1, 0, 0] = 5  # Equality is correct; failure is strictly greater.
    pred[2, 0, 0] = 6
    result, _ = feature_age_metrics(gt_xy, visible, pred, timestamps, 5, [5])
    assert result["fa"] == result["efa"] == pytest.approx(.05)
    assert result["fa_seconds"] == pytest.approx(.1)
    pred[1, 0] = np.nan
    result, _ = feature_age_metrics(gt_xy, visible, pred, timestamps, 5, [5])
    assert result["fa"] == result["efa"] == 0


def test_feature_age_excludes_zero_duration_and_never_rewards_late_recovery():
    timestamps = np.arange(4) * 40_000
    gt_xy = np.zeros((4, 2, 2))
    visible = np.ones((4, 2), bool)
    visible[1:, 0] = False  # No visible interval beyond query: undefined age.
    pred = gt_xy.copy()
    pred[1, 1, 0] = 10
    result, _ = feature_age_metrics(gt_xy, visible, pred, timestamps, 5, [5])
    assert result["feature_age_tracks"] == result["feature_age_excluded_tracks"] == 1
    assert result["fa"] == result["efa"] == 0  # Later recovery does not reset lifetime.
    visible[1:, 1] = False
    result, _ = feature_age_metrics(gt_xy, visible, pred, timestamps)
    assert result["fa"] is result["efa"] is None
    assert result["feature_age_tracks"] == 0


@pytest.mark.parametrize("thresholds", [[], [0], [1, 1], [float("nan")]])
def test_feature_age_rejects_invalid_thresholds(thresholds):
    with pytest.raises(ValueError, match="thresholds"):
        feature_age_metrics(np.zeros((2, 1, 2)), np.ones((2, 1), bool),
                            np.zeros((2, 1, 2)), np.array([0, 40_000]), efa_thresholds_px=thresholds)


def test_checkpoint_dictionary_args_are_validated():
    checkpoint = {"args": {"window_len": 8, "resolution": 512, "use_event_weighting": True}}
    assert _get_checkpoint_args(checkpoint) == checkpoint["args"]
    with pytest.raises(ValueError, match="window_len"):
        _resolve_model_config({"type": "etap", "window_len": 12}, checkpoint)
    with pytest.raises(ValueError, match="use_event_weighting"):
        _resolve_model_config({"type": "sept", "use_event_weighting": False}, checkpoint)


@pytest.mark.parametrize("overlap", [False, True])
def test_integer_event_histogram_exactly_matches_bilinear_reference(overlap):
    rng = np.random.default_rng(0)
    events = np.stack([rng.integers(0, 8, 1001), rng.integers(0, 12, 1001),
                       np.arange(1001), rng.integers(0, 2, 1001)], axis=1)
    reference = MixedDensityEventStack((8, 12), 10, "bilinear", overlap)
    optimized = gt.IntegerPixelEventStack((8, 12), 10, "bilinear", overlap)
    np.testing.assert_array_equal(optimized(events.copy()), reference(events.copy()))
    fractional = events.astype(np.float64)
    fractional[:, :2] += .25
    np.testing.assert_array_equal(optimized(fractional.copy()), reference(fractional.copy()))


class OnlineTrackerProbe:
    window_len = 8

    def init_video_online_processing(self):
        self.online_ind = 0
        self.starts, self.windows = [], []

    def __call__(self, video, queries, is_online, iters):
        assert is_online is True and iters == 4
        assert video.shape[1] == self.window_len
        assert queries[0, 0].tolist() == pytest.approx([0., 15., 7.])
        self.starts.append(self.online_ind)
        self.windows.append(video.clone())
        count = self.online_ind + self.window_len
        xy = queries[:, None, :, 1:].repeat(1, count, 1, 1)
        xy[..., 0] += torch.arange(count)[None, :, None]
        self.online_ind += self.window_len // 2
        return {"coords_predicted": xy, "vis_predicted": torch.full((1, count, queries.shape[1]), .9)}


@pytest.mark.parametrize("frames", [1, 5, 8, 9, 12, 51])
def test_online_windows_preserve_every_timestamp_and_trim_padding(frames):
    tracker = OnlineTrackerProbe()
    voxels = torch.arange(frames * 2 * 4 * 8).reshape(frames, 2, 4, 8).float()
    predictions, visibility = predict_online(tracker, voxels, torch.tensor([[0., 7., 3.]]), (8, 16))
    assert predictions.shape == (frames, 1, 2)
    assert visibility.shape == (frames, 1)
    assert predictions[-1, 0].tolist() == pytest.approx([7 + (frames - 1) * 7 / 15, 3])
    assert tracker.starts == list(range(0, ((max(frames - 8, 0) + 3) // 4) * 4 + 1, 4))
    if frames == 51:
        assert tracker.starts[-1] == 44
        torch.testing.assert_close(tracker.windows[-1][0, -1], tracker.windows[-1][0, -2])


def test_online_normalization_does_not_read_later_windows():
    voxels = torch.arange(51 * 2 * 4 * 8).reshape(51, 2, 4, 8).float()
    first, second = OnlineTrackerProbe(), OnlineTrackerProbe()
    queries = torch.tensor([[0., 7., 3.]])
    predict_online(first, voxels, queries, (8, 16))
    changed = voxels.clone()
    changed[8:] *= 1000
    predict_online(second, changed, queries, (8, 16))
    torch.testing.assert_close(first.windows[0], second.windows[0])


def test_existing_online_cli_dispatches_m3ed_without_loading_models(tmp_path, monkeypatch):
    import inference_online
    import eval_m3ed_tracking
    config = {"data": {"dataset_name": "m3ed_tracking"}, "inference": {"save_video": False}}
    path = tmp_path / "online.yaml"
    path.write_text(gt.yaml.safe_dump(config))
    calls = []
    monkeypatch.setattr(eval_m3ed_tracking, "run_evaluation", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(sys, "argv", ["inference_online.py", "--config", str(path),
                                    "--device", "cpu", "--max-sequences", "1"])
    inference_online.main()
    args, kwargs = calls[0]
    assert args[1:] == ("cpu", 1, True)
    assert args[0]["runtime_info"]["command"].startswith("inference_online.py")
    assert kwargs == {"online": True}


def test_generation_entry_produces_the_pack_read_by_online_inference(recording):
    from prepare_m3ed_tracking_data import generate
    sequence, config = recording
    generate(config, "prepare")
    with pytest.raises(RuntimeError, match="human confirmation"):
        generate(config, "finalize")
    gt.confirm_dataset(config, "Synthetic human confirmation")
    assert generate(config, "events")[0]["status"] == "prepared"
    pack = gt.pack_path(sequence, "left", config)
    sample = read_tracking_sample(pack, "event_stack_test")
    assert sample.voxels.shape[0] == len(sample.timestamps_us) == 5


def test_online_inference_reports_missing_event_stack_before_loading_model(recording, monkeypatch):
    import eval_m3ed_tracking as evaluation
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    gt.atomic_json(pack / "annotations.json", reviewed_labels(meta))
    gt.finalize_pack(pack)
    monkeypatch.setattr(evaluation, "load_tracker_from_checkpoint",
                        lambda *args: pytest.fail("Model should not load before input preflight"))
    run_config = {
        "common": {"output_dir": str(sequence.parent / "results"), "exp_name": "missing_events",
                   "checkpoint": "unused.pt"},
        "data": {"data_root": str(sequence.parent), "tracking_directory": "tracking_annotations",
                 "preprocessed_name": "event_stack_test", "sequences": [sequence.name]},
        "model": {"num_in_channels": 3}, "inference": {"precision": "fp32"},
    }
    with pytest.raises(FileNotFoundError, match="--stage events"):
        evaluation.run_evaluation(run_config, "cpu", online=True)


def test_online_result_files_and_metrics_with_synthetic_tracker(recording, monkeypatch):
    import eval_m3ed_tracking as evaluation
    sequence, config = recording
    gt.prepare_sequence(sequence, config)
    pack = gt.pack_path(sequence, "left", config)
    meta = gt.read_json(pack / "metadata.json")
    labels = reviewed_labels(meta)
    track = labels["tracks"][0]
    track["points"] = [[20., 20.] for _ in meta["timestamps_us"]]
    track["points"][2], track["occluded"][2] = None, True
    gt.atomic_json(pack / "annotations.json", labels)
    gt.finalize_pack(pack)
    gt.prepare_tracking_representations(config, SimpleNamespace(force=False))

    class FixedPointTracker:
        window_len = 8
        model_resolution = (48, 64)

        def init_video_online_processing(self):
            self.online_ind = 0

        def __call__(self, video, queries, is_online, iters):
            assert is_online and len(video[0]) == 8
            count = self.online_ind + 8
            self.online_ind += 4
            return {"coords_predicted": queries[:, None, :, 1:].repeat(1, count, 1, 1),
                    "vis_predicted": torch.ones((1, count, len(queries[0])))}

    monkeypatch.setattr(evaluation, "load_tracker_from_checkpoint", lambda *args: FixedPointTracker())
    checkpoint = sequence.parent / "synthetic_checkpoint.pt"
    checkpoint.write_bytes(b"synthetic checkpoint used only for testing the output manifest")
    run_config = {
        "common": {"output_dir": str(sequence.parent / "results"), "exp_name": "online_synthetic",
                   "checkpoint": str(checkpoint)},
        "data": {"data_root": str(sequence.parent), "tracking_directory": "tracking_annotations",
                 "preprocessed_name": "event_stack_test", "sequences": [sequence.name]},
        "model": {"num_in_channels": 3}, "inference": {"precision": "fp32", "iters": 4},
    }
    summary = evaluation.run_evaluation(run_config, "cpu", online=True)
    assert summary["average"]["epe_px"] == 0
    assert summary["average"]["occlusion_accuracy"] == .75
    assert summary["average"]["average_jaccard"] == .75
    assert summary["protocol"]["inference_mode"] == "online"
    assert summary["average"]["fa"] == summary["average"]["efa"] == 1
    assert summary["protocol"]["feature_age_threshold_px"] == 5
    assert summary["protocol"]["efa_thresholds_px"] == list(range(1, 32))
    output = sequence.parent / "results/online_synthetic"
    saved = np.load(output / "predictions/moving_scene__left.npz")
    assert saved["coords_predicted"].shape == (5, 1, 2)
    assert saved["gt_valid"][:, 0].tolist() == [True, True, False, True, True]
    assert saved["track_ids"].tolist() == [7]
    text = np.loadtxt(output / "predictions/moving_scene__left.txt")
    assert text.shape == (5, 4) and (text[:, 0] == 7).all()
    np.testing.assert_array_equal(text[:, 1], np.array(meta["timestamps_us"]) / 1e6)
    assert (output / "predictions/moving_scene__left.visibility.txt").is_file()
    assert (output / "sequence_metrics.csv").read_text().splitlines()[-1].startswith("average,")
    assert (output / "config.yaml").is_file() and (output / "summary.json").is_file()
    assert len((output / "feature_age_thresholds.csv").read_text().splitlines()) == 32
    # Re-render from saved predictions without reading short-exposure PNGs or
    # calling the tracker, even if an existing video needs replacement.
    old_pngs = list((pack / "frames").glob("*.png"))
    for png in old_pngs:
        png.unlink()
    rerendered = render_saved_videos(run_config)
    assert rerendered[0]["num_events"] == 200
    assert rerendered[0]["channel_overlap"] is True
    assert (output / "videos/manifest.json").is_file()
    # Re-score saved predictions without invoking a model or loading event stacks.
    from benchmark_m3ed_tracking import benchmark
    run_config["data"]["dataset_name"] = "m3ed_tracking"
    rescored = benchmark(run_config)
    assert rescored["average"]["fa"] == summary["average"]["fa"]
    assert rescored["average"]["efa"] == summary["average"]["efa"]
    assert (output / "feature_age/feature_age_metrics.csv").is_file()
    assert (output / "feature_age/feature_age_thresholds.csv").is_file()
    # A stale prediction is rejected instead of comparing different point sets.
    prediction_path = output / "predictions/moving_scene__left.npz"
    with np.load(prediction_path) as archive:
        changed = {key: archive[key] for key in archive.files}
    changed["timestamps_us"] = changed["timestamps_us"].copy()
    changed["timestamps_us"][1] += 1
    np.savez_compressed(prediction_path, **changed)
    with pytest.raises(ValueError, match="misaligned prediction"):
        benchmark(run_config)
    video = cv2.VideoCapture(str(output / "videos/moving_scene__left.mp4"))
    try:
        assert video.isOpened()
        assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 5
        assert video.get(cv2.CAP_PROP_FPS) == 2
    finally:
        video.release()
