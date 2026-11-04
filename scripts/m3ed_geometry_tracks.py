"""Project fixed world points with M3ED depth and GT camera geometry.

The trajectory uses camera ego-motion, not image optical flow. Out-of-view
samples remain on their tracks. Surface occlusion inside the image is reviewed
manually rather than inferred from sparse depth.
"""

from pathlib import Path

import cv2
import h5py
import numpy as np

from m3ed_tracking_utils import (
    _m3ed_h5_string, _m3ed_invert_rigid, _m3ed_make_output_camera, _m3ed_project,
)


class PoseTimeline:
    """Interpolate camera centres linearly and rotations on SO(3)."""

    def __init__(self, timestamps, poses):
        self.timestamps = np.asarray(timestamps, dtype=np.int64)
        self.poses = np.asarray(poses, dtype=np.float64)
        if (len(self.timestamps) < 2 or self.poses.shape != (len(self.timestamps), 4, 4)
                or np.any(np.diff(self.timestamps) <= 0) or not np.isfinite(self.poses).all()):
            raise ValueError("Invalid pose timeline")
        rotations = self.poses[:, :3, :3]
        if (not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3)
                or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-3)
                or not np.allclose(self.poses[:, 3], [0, 0, 0, 1], atol=1e-6)):
            raise ValueError("Pose GT contains invalid rigid transforms")
        # For world-to-camera [R|t], camera position is -R.T @ t, not t.
        self.centres = -np.einsum("nji,nj->ni", rotations, self.poses[:, :3, 3])

    def at(self, timestamps):
        requested = np.atleast_1d(np.asarray(timestamps, dtype=np.int64))
        if np.any(requested < self.timestamps[0]) or np.any(requested > self.timestamps[-1]):
            raise ValueError("Requested timestamps are outside pose GT coverage")
        indices = np.clip(np.searchsorted(self.timestamps, requested, side="right") - 1,
                          0, len(self.timestamps) - 2)
        output = []
        for timestamp, index in zip(requested, indices):
            alpha = float(timestamp - self.timestamps[index]) / float(
                self.timestamps[index + 1] - self.timestamps[index])
            r0, r1 = self.poses[index:index + 2, :3, :3]
            axis_angle = cv2.Rodrigues(r0.T @ r1)[0]
            rotation = r0 @ cv2.Rodrigues(alpha * axis_angle)[0]
            centre = (1.0 - alpha) * self.centres[index] + alpha * self.centres[index + 1]
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3], pose[:3, 3] = rotation, -rotation @ centre
            output.append(pose)
        return np.asarray(output, dtype=np.float64)


def camera_motion_speeds(timeline, smooth_frames=3):
    """Median smoothing rejects isolated pose spikes without inventing motion."""
    if smooth_frames < 1 or smooth_frames % 2 == 0:
        raise ValueError("m3ed_motion_smooth_frames must be a positive odd integer")
    dt = np.diff(timeline.timestamps) / 1e6
    translation = np.linalg.norm(np.diff(timeline.centres, axis=0), axis=1) / dt
    rotations = timeline.poses[:, :3, :3]
    relative = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
    angular = np.degrees(np.arccos(cosine)) / dt
    if smooth_frames > 1:
        radius = smooth_frames // 2
        translation = np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(translation, radius, mode="edge"), smooth_frames), axis=-1)
        angular = np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(angular, radius, mode="edge"), smooth_frames), axis=-1)
    return translation, angular


class GeometryContext:
    """Read sparse left depth, compensate its timestamp, project to either side."""

    def __init__(self, sequence, side, config):
        sequence = Path(sequence)
        self.common = config["common"]
        self.pose_path = sequence / f"{sequence.name}_pose_gt.h5"
        self.depth_path = sequence / f"{sequence.name}_depth_gt.h5"
        with h5py.File(sequence / f"{sequence.name}_data.h5", "r") as data:
            self.camera = _m3ed_make_output_camera(data, side, config)
            self.left_camera = _m3ed_make_output_camera(data, "left", config)
            if not np.allclose(self.left_camera["T_to_left"], np.eye(4), rtol=0, atol=1e-8):
                raise ValueError("Left event camera extrinsic must be identity")
            left_from_lidar = (np.asarray(data["ouster/calib/T_to_prophesee_left"])
                               if "ouster/calib/T_to_prophesee_left" in data else None)
        with h5py.File(self.pose_path, "r") as poses:
            if "cam_name" in poses.attrs and _m3ed_h5_string(poses.attrs["cam_name"]) not in (
                    "/prophesee/left", "prophesee/left"):
                raise ValueError("Pose GT must belong to the left event camera")
            self.timeline = PoseTimeline(poses["ts"][:], poses["Cn_T_C0"][:])
        with h5py.File(self.depth_path, "r") as depth:
            self.depth_timestamps = np.asarray(depth["ts"], dtype=np.int64)
            self.depth_poses = np.asarray(depth["Cn_T_C0"], dtype=np.float64)
            PoseTimeline(self.depth_timestamps, self.depth_poses)
            if (not np.array_equal(self.depth_timestamps, self.timeline.timestamps) or
                    not np.allclose(self.depth_poses, self.timeline.poses, rtol=0, atol=1e-8)):
                raise ValueError("Depth and pose GT have inconsistent timestamps/camera poses")
            if "Ln_T_L0" in depth and left_from_lidar is not None:
                expected = (left_from_lidar[None] @ depth["Ln_T_L0"][:] @
                            _m3ed_invert_rigid(left_from_lidar)[None])
                if not np.allclose(expected, self.depth_poses, rtol=0, atol=1e-8):
                    raise ValueError("Camera/lidar pose chain disagrees with left-camera calibration")
            if "cam_name" in depth.attrs and _m3ed_h5_string(depth.attrs["cam_name"]) not in (
                    "/prophesee/left", "prophesee/left"):
                raise ValueError("Depth poses must belong to the left event camera")
            if tuple(depth["depth/prophesee/left"].shape[1:]) != (
                    self.left_camera["raw_height"], self.left_camera["raw_width"]):
                raise ValueError("Depth shape differs from left event camera calibration")
        self.max_depth_gap_us = int(round(float(
            self.common.get("m3ed_geometry_max_depth_gap_s", 0.15)) * 1e6))
        if self.max_depth_gap_us <= 0:
            raise ValueError("m3ed_geometry_max_depth_gap_s must be positive")
        self._depth_cache = {}

    def side_poses(self, timestamps):
        # World here is always the REFERENCE LEFT camera, including right tracks.
        return self.camera["T_from_left"][None] @ self.timeline.at(timestamps)

    def depth_at(self, timestamp):
        timestamp = int(timestamp)
        if timestamp in self._depth_cache:
            return self._depth_cache[timestamp]
        index = int(np.argmin(np.abs(self.depth_timestamps - timestamp)))
        if abs(int(self.depth_timestamps[index]) - timestamp) > self.max_depth_gap_us:
            raise ValueError(f"No depth GT within {self.max_depth_gap_us / 1e6:g}s of {timestamp / 1e6:.6f}s")
        with h5py.File(self.depth_path, "r") as depth:
            raw = np.asarray(depth["depth/prophesee/left"][index], dtype=np.float64)
        minimum = float(self.common.get("m3ed_min_depth", 0.1))
        maximum = float(self.common.get("m3ed_max_depth", 200.0))
        if not 0 < minimum < maximum:
            raise ValueError("Depth limits must satisfy 0 < min < max")
        y, x = np.nonzero(np.isfinite(raw) & (raw > minimum) & (raw < maximum))
        camera = self.left_camera
        pixels = np.column_stack([x, y]).astype(np.float64).reshape(-1, 1, 2)
        if len(pixels):
            if "equidistant" in camera["distortion_model"] or "fisheye" in camera["distortion_model"]:
                normalized = cv2.fisheye.undistortPoints(pixels, camera["K_raw"], camera["D"].reshape(-1, 1))
            else:
                normalized = cv2.undistortPoints(pixels, camera["K_raw"], camera["D"])
            xyz = np.c_[normalized.reshape(-1, 2), np.ones(len(x))] * raw[y, x, None]
        else:
            xyz = np.empty((0, 3), dtype=np.float64)
        # Depth may be tens of ms from the query. Transport to the exact query
        # camera before constructing its z-buffer (never reuse depth in-place).
        transform = self.side_poses([timestamp])[0] @ _m3ed_invert_rigid(self.depth_poses[index])
        xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
        uv = _m3ed_project(xyz, self.camera["K_out"])
        height, width = self.camera["target_height"], self.camera["target_width"]
        finite = np.isfinite(uv).all(axis=1)
        uv, xyz = uv[finite], xyz[finite]
        rounded = np.rint(uv).astype(np.int64)
        inside = ((rounded[:, 0] >= 0) & (rounded[:, 0] < width) &
                  (rounded[:, 1] >= 0) & (rounded[:, 1] < height))
        zbuffer = np.full((height, width), np.inf, dtype=np.float64)
        flat = rounded[inside, 1] * width + rounded[inside, 0]
        np.minimum.at(zbuffer.ravel(), flat, xyz[inside, 2])
        if len(self._depth_cache) >= 4:
            self._depth_cache.pop(next(iter(self._depth_cache)))
        self._depth_cache[timestamp] = zbuffer
        return zbuffer

    def world_from_pixels(self, pixels, timestamp):
        """Unproject rays using nearby measured depth; do not fill missing depth."""
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        # A reprojection of an integer query may differ by 1e-10 pixels.
        # Stabilize radius boundaries and equidistant-neighbour ties when the
        # same saved point is used again as an annotation anchor.
        rounded_pixels = np.rint(pixels)
        pixels = np.where(np.abs(pixels - rounded_pixels) < 1e-7, rounded_pixels, pixels)
        zbuffer = self.depth_at(timestamp)
        height, width = zbuffer.shape
        radius = int(self.common.get("m3ed_geometry_depth_radius", 1))
        if radius < 0:
            raise ValueError("m3ed_geometry_depth_radius must be nonnegative")
        depths = np.full(len(pixels), np.nan)
        for i, (x, y) in enumerate(pixels):
            if not np.isfinite([x, y]).all() or not (0 <= x < width and 0 <= y < height):
                continue
            u, v = int(round(x)), int(round(y))
            xa, xb = max(0, u - radius), min(width, u + radius + 1)
            ya, yb = max(0, v - radius), min(height, v + radius + 1)
            yy, xx = np.nonzero(np.isfinite(zbuffer[ya:yb, xa:xb]))
            if len(xx):
                distance2 = (xx + xa - x) ** 2 + (yy + ya - y) ** 2
                nearby = distance2 <= max(0.75, float(radius)) ** 2
                if not nearby.any():
                    continue
                xx, yy, distance2 = xx[nearby], yy[nearby], distance2[nearby]
                values = zbuffer[yy + ya, xx + xa]
                spread = float(np.ptp(values))
                tolerance = float(self.common.get("m3ed_geometry_depth_spread_m", .20)) + float(
                    self.common.get("m3ed_geometry_depth_spread_relative", .05)) * float(np.median(values))
                if spread > tolerance:
                    continue  # Never borrow a foreground/background edge's depth.
                depths[i] = values[int(np.argmin(distance2))]
        rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(self.camera["K_out"]).T
        xyz = rays * depths[:, None]
        inverse = _m3ed_invert_rigid(self.side_poses([timestamp])[0])
        return xyz @ inverse[:3, :3].T + inverse[:3, 3]

    def project_world(self, world, timestamps):
        world = np.asarray(world, dtype=np.float64).reshape(-1, 3)
        poses = self.side_poses(timestamps)
        trajectories, in_frame = [], []
        for pose in poses:
            xyz = world @ pose[:3, :3].T + pose[:3, 3]
            uv = _m3ed_project(xyz, self.camera["K_out"])
            inside = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) &
                      (uv[:, 0] < self.camera["target_width"]) & (uv[:, 1] >= 0) &
                      (uv[:, 1] < self.camera["target_height"]))
            trajectories.append(uv)
            in_frame.append(inside)
        # Field-of-view visibility only; surface occlusion inside the image
        # requires manual review rather than a sparse-depth comparison.
        return np.asarray(trajectories), np.asarray(in_frame)

    def motion_metrics(self, start, duration_us, probe_us, exposure_s=None):
        depth = self.depth_at(start)
        y, x = np.nonzero(np.isfinite(depth))
        if not len(x):
            raise ValueError("No valid depth for motion selection")
        stride = max(1, int(np.ceil(len(x) / 2048)))
        pixels = np.column_stack([x[::stride], y[::stride]])
        world = self.world_from_pixels(pixels, start)
        count_frames = max(9, int(round(duration_us / 1e6 * float(
            self.common.get("m3ed_tracking_fps", 25.0)))) + 1)
        frame_steps = np.linspace(start, start + duration_us, count_frames).astype(np.int64)
        steps = np.unique(np.r_[start, start + probe_us, frame_steps])
        projected, inside = self.project_world(world, steps)
        minimum = int(self.common.get("m3ed_motion_min_depth_points", 64))
        displacement = np.linalg.norm(projected - projected[0:1], axis=-1)
        finite = np.isfinite(displacement).all(axis=0)
        count = int(finite.sum())
        if count < minimum:
            raise ValueError(f"Only {count} depth-supported motion probes (need {minimum})")
        probe_index = int(np.flatnonzero(steps == start + probe_us)[0])
        # Motion probes can leave the image; this is valid camera motion.
        # Keep the depth-backed projections to measure speed and exposure blur.
        keep = finite
        frames = projected[np.searchsorted(steps, frame_steps)][:, keep]
        speeds_px = np.linalg.norm(np.diff(frames, axis=0), axis=-1) / (
            np.diff(frame_steps)[:, None] / 1e6)
        if exposure_s is None:
            exposure_s = float(self.common.get("m3ed_tracking_display_ms", 20.0)) / 1000.0
        if not np.isfinite(exposure_s) or exposure_s <= 0:
            raise ValueError("Preview event-history duration must be positive")
        return {
            "probe_displacement_px": float(np.median(displacement[probe_index, finite])),
            "window_displacement_px": float(np.median(np.max(displacement[:, finite], axis=0))),
            "depth_probe_points": count,
            "in_frame_probe_points": int((finite & inside.all(axis=0)).sum()),
            "preview_displacement_px": float(np.max(np.median(speeds_px, axis=1))) * exposure_s,
            "probe_s": probe_us / 1e6,
            "measurement": "depth_pose_projection_at_output_resolution",
        }
