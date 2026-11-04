#!/usr/bin/env python3
"""Audit M3ED calibration/pose chains and measured cross-frame depth residuals.

Reads source recordings without changing annotations. The depth residual is a
diagnostic, not an occlusion label or a proof of dynamic-object correspondence.
"""

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np

from create_m3ed_track_gt import (
    DEFAULT_CONFIG, atomic_json, choose_tracking_timestamps, load_config,
    pack_path, read_json, sequence_paths, validate_source,
)
from m3ed_geometry_tracks import GeometryContext
from m3ed_tracking_utils import _m3ed_invert_rigid


def _raw_points(depth, camera, maximum=4096):
    y, x = np.nonzero(np.isfinite(depth) & (depth > .1) & (depth < 200))
    stride = max(1, int(np.ceil(len(x) / maximum)))
    y, x = y[::stride], x[::stride]
    pixels = np.c_[x, y].astype(np.float64).reshape(-1, 1, 2)
    if not len(pixels):
        raise ValueError("No measured depth in audit frame")
    if "equidistant" in camera["distortion_model"] or "fisheye" in camera["distortion_model"]:
        normalized = cv2.fisheye.undistortPoints(pixels, camera["K_raw"], camera["D"].reshape(-1, 1))
    else:
        normalized = cv2.undistortPoints(pixels, camera["K_raw"], camera["D"])
    xyz = np.c_[normalized.reshape(-1, 2), np.ones(len(pixels))] * depth[y, x, None]
    return pixels.reshape(-1, 2), xyz


def _distorted_project(xyz, camera):
    function = cv2.fisheye.projectPoints if (
        "equidistant" in camera["distortion_model"] or "fisheye" in camera["distortion_model"]
    ) else cv2.projectPoints
    return function(xyz.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                    camera["K_raw"], camera["D"])[0].reshape(-1, 2)


def depth_residuals(xyz, source_pose, target_pose, target_depth, camera):
    transform = target_pose @ _m3ed_invert_rigid(source_pose)
    transformed = xyz @ transform[:3, :3].T + transform[:3, 3]
    transformed = transformed[np.isfinite(transformed).all(axis=1) & (transformed[:, 2] > .1)]
    projected = _distorted_project(transformed, camera)
    differences, relatives, tolerances = [], [], []
    height, width = target_depth.shape
    for point, uv in zip(transformed, projected):
        if not np.isfinite(uv).all() or not (0 <= uv[0] < width and 0 <= uv[1] < height):
            continue
        u, v = np.rint(uv).astype(int)
        xa, xb, ya, yb = max(0, u - 2), min(width, u + 3), max(0, v - 2), min(height, v + 3)
        patch = target_depth[ya:yb, xa:xb]
        y, x = np.nonzero(np.isfinite(patch) & (patch > .1) & (patch < 200))
        if not len(x):
            continue
        distance2 = (x + xa - uv[0]) ** 2 + (y + ya - uv[1]) ** 2
        nearest = int(np.argmin(distance2))
        if distance2[nearest] > 2.5 ** 2:
            continue
        difference = abs(float(patch[y[nearest], x[nearest]]) - float(point[2]))
        differences.append(difference)
        relatives.append(difference / float(point[2]))
        tolerances.append(.20 + .05 * float(point[2]))
    if not differences:
        return {"matched_depth_samples": 0}
    return {
        "matched_depth_samples": len(differences),
        "median_depth_residual_m": float(np.median(differences)),
        "p95_depth_residual_m": float(np.percentile(differences, 95)),
        "median_relative_depth_residual": float(np.median(relatives)),
        "fraction_within_0_20m_plus_5percent": float(np.mean(
            np.asarray(differences) <= np.asarray(tolerances))),
        "interpretation": "diagnostic only; occlusions, dynamics and sparse aggregated depth can cause residuals",
    }


def audit_sequence(sequence, config):
    source = validate_source(sequence, config)
    geometry = GeometryContext(sequence, "left", config)
    camera = geometry.left_camera
    metadata = pack_path(sequence, "left", config) / "metadata.json"
    with h5py.File(source, "r") as data, h5py.File(geometry.depth_path, "r") as depths:
        if metadata.is_file():
            selected = np.asarray(read_json(metadata)["timestamps_us"], dtype=np.int64)
        else:
            selected, _ = choose_tracking_timestamps(
                data, sequence.name, config, geometry.pose_path, geometry)
        extrinsic = np.asarray(data["prophesee/left/calib/T_to_prophesee_left"])
        left_error = float(np.max(np.abs(extrinsic - np.eye(4))))
        if left_error > 1e-8:
            raise ValueError("Left-camera-to-left-camera extrinsic is not identity")
        chain_error = None
        if "Ln_T_L0" in depths and "ouster/calib/T_to_prophesee_left" in data:
            left_from_lidar = np.asarray(data["ouster/calib/T_to_prophesee_left"])
            expected = left_from_lidar[None] @ depths["Ln_T_L0"][:] @ _m3ed_invert_rigid(left_from_lidar)[None]
            chain_error = float(np.max(np.abs(expected - geometry.depth_poses)))
            if chain_error > 1e-8:
                raise ValueError(f"Camera/lidar pose chain disagrees by {chain_error:g}")
        first = int(np.argmin(np.abs(geometry.depth_timestamps - selected[0])))
        second = int(np.argmin(np.abs(geometry.depth_timestamps - (selected[0] + 1000000))))
        raw = depths["depth/prophesee/left"][first]
        pixels, xyz = _raw_points(raw, camera)
        loop = np.linalg.norm(_distorted_project(xyz, camera) - pixels, axis=1)
        if np.percentile(loop, 95) > .01:
            raise ValueError("Raw distorted projection/unprojection roundtrip exceeds 0.01 pixel")
        measured = depth_residuals(
            xyz, geometry.depth_poses[first], geometry.depth_poses[second],
            depths["depth/prophesee/left"][second], camera)
        return {
            "sequence": sequence.name, "status": "checked",
            "annotation_interval_us": int(np.median(np.diff(selected))),
            "native_pose_interval_us_median": float(np.median(np.diff(geometry.timeline.timestamps))),
            "depth_offset_from_first_annotation_us": int(geometry.depth_timestamps[first] - selected[0]),
            "left_event_camera": {
                "raw_resolution_width_height": [camera["raw_width"], camera["raw_height"]],
                "raw_intrinsics": camera["K_raw"].tolist(),
                "distortion_model": camera["distortion_model"],
                "distortion_coefficients": camera["D"].tolist(),
                "output_intrinsics": camera["K_out"].tolist(),
                "left_from_left_extrinsic": extrinsic.tolist(),
                "left_from_lidar_extrinsic": left_from_lidar.tolist() if chain_error is not None else None,
            },
            "depth_pose_max_timestamp_difference_us": int(np.max(np.abs(
                geometry.depth_timestamps - geometry.timeline.timestamps))),
            "depth_pose_max_matrix_difference": float(np.max(np.abs(
                geometry.depth_poses - geometry.timeline.poses))),
            "left_to_left_extrinsic_identity_error": left_error,
            "camera_lidar_pose_chain_max_error": chain_error,
            "raw_distortion_roundtrip_p95_px": float(np.percentile(loop, 95)),
            "depth_kind": "left_event_camera_Z_metres",
            "pose_direction": "current_left_camera_from_reference_left_camera",
            "relative_transform": "C_left_target_T_C_left_source = pose_target @ inverse(pose_source)",
            "depth_frame_times_us": geometry.depth_timestamps[[first, second]].tolist(),
            "cross_frame_depth": measured,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output", default="output/m3ed_geometry_audit/geometry_report.json")
    args = parser.parse_args()
    config, report = load_config(args.config), []
    cv2.setNumThreads(1)
    for sequence in sequence_paths(config):
        try:
            row = audit_sequence(sequence, config)
        except (OSError, KeyError, ValueError, RuntimeError, cv2.error) as exc:
            row = {"sequence": sequence.name, "status": "skipped", "reason": str(exc)}
        report.append(row)
        print(f"[{row['status'].upper()}] {sequence.name}", flush=True)
    atomic_json(Path(args.output), report)
    if not any(row["status"] == "checked" for row in report):
        raise SystemExit("No geometry passed structural checks")


if __name__ == "__main__":
    main()
