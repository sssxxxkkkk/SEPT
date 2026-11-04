"""Shared M3ED camera mapping and bounded-memory event indexing."""

import cv2
import numpy as np

def _m3ed_h5_string(value):
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _m3ed_invert_rigid(T):
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _m3ed_project(xyz, K):
    xyz = np.asarray(xyz, dtype=np.float64)
    uv = np.full((len(xyz), 2), np.nan, dtype=np.float64)
    if len(xyz) == 0:
        return uv
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-8)
    if np.any(valid):
        q = (K @ xyz[valid].T).T
        uv[valid] = q[:, :2] / q[:, 2:3]
    return uv


def _m3ed_make_output_camera(data_h5, side, config):
    group_name = f"/prophesee/{side}"
    if group_name not in data_h5:
        raise KeyError(f"Missing M3ED event group: {group_name}")

    calib_group = data_h5[group_name + "/calib"]
    fx, fy, cx, cy = np.asarray(
        calib_group["intrinsics"], dtype=np.float64
    ).reshape(-1)[:4]

    K_raw = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    D = np.asarray(
        calib_group["distortion_coeffs"], dtype=np.float64
    ).reshape(-1)
    model = _m3ed_h5_string(
        calib_group["distortion_model"][...]
    ).lower()

    raw_width, raw_height = map(
        int, np.asarray(calib_group["resolution"]).reshape(-1)[:2]
    )
    raw_size = (raw_width, raw_height)

    common = config["common"]
    rect_alpha = float(common.get("m3ed_rect_alpha", 0.0))
    rect_balance = float(common.get("m3ed_rect_balance", 0.0))
    rect_fov_scale = float(common.get("m3ed_rect_fov_scale", 1.0))

    if "equidistant" in model or "fisheye" in model:
        K_rect_native = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K_raw,
            D.reshape(-1, 1),
            raw_size,
            np.eye(3, dtype=np.float64),
            balance=rect_balance,
            new_size=raw_size,
            fov_scale=rect_fov_scale,
        )
    else:
        K_rect_native, _ = cv2.getOptimalNewCameraMatrix(
            K_raw,
            D,
            raw_size,
            rect_alpha,
            raw_size,
            centerPrincipalPoint=False,
        )

    target_height = int(common.get("height", raw_height))
    target_width = int(common.get("width", raw_width))
    resize_mode = str(
        common.get("m3ed_resize_mode", "letterbox")
    ).lower()

    if target_height < 1 or target_width < 1:
        raise ValueError("M3ED target height/width must be positive")

    if resize_mode == "native":
        target_height, target_width = raw_height, raw_width
        A = np.eye(3, dtype=np.float64)
    elif resize_mode == "stretch":
        sx = target_width / float(raw_width)
        sy = target_height / float(raw_height)
        A = np.array(
            [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    elif resize_mode == "letterbox":
        scale = min(
            target_width / float(raw_width),
            target_height / float(raw_height),
        )
        out_w = raw_width * scale
        out_h = raw_height * scale
        offset_x = 0.5 * (target_width - out_w)
        offset_y = 0.5 * (target_height - out_h)
        A = np.array(
            [
                [scale, 0.0, offset_x],
                [0.0, scale, offset_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(
            "m3ed_resize_mode must be native, stretch, or letterbox"
        )

    K_out = A @ np.asarray(K_rect_native, dtype=np.float64)

    if "equidistant" in model or "fisheye" in model:
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K_raw,
            D.reshape(-1, 1),
            np.eye(3, dtype=np.float64),
            K_out,
            (target_width, target_height),
            cv2.CV_32FC1,
        )
    else:
        map1, map2 = cv2.initUndistortRectifyMap(
            K_raw,
            D,
            np.eye(3, dtype=np.float64),
            K_out,
            (target_width, target_height),
            cv2.CV_32FC1,
        )

    T_to_left = (
        np.asarray(
            calib_group["T_to_prophesee_left"],
            dtype=np.float64,
        )
        if "T_to_prophesee_left" in calib_group
        else np.eye(4, dtype=np.float64)
    )

    return {
        "side": side,
        "group_name": group_name,
        "K_raw": K_raw,
        "D": D,
        "distortion_model": model,
        "raw_width": raw_width,
        "raw_height": raw_height,
        "target_width": target_width,
        "target_height": target_height,
        "K_rect_native": np.asarray(K_rect_native, dtype=np.float64),
        "K_out": np.asarray(K_out, dtype=np.float64),
        "map1": map1,
        "map2": map2,
        # C_left <- C_side
        "T_to_left": T_to_left,
        # C_side <- C_left
        "T_from_left": _m3ed_invert_rigid(T_to_left),
        "resize_mode": resize_mode,
    }


def _m3ed_rectify_representation(representation, camera):
    representation = np.asarray(representation, dtype=np.float32)
    output = np.empty(
        (
            representation.shape[0],
            camera["target_height"],
            camera["target_width"],
        ),
        dtype=np.float32,
    )
    for channel in range(representation.shape[0]):
        output[channel] = cv2.remap(
            representation[channel],
            camera["map1"],
            camera["map2"],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return output


def _m3ed_h5_searchsorted(dataset, value):
    """Binary search an HDF5 1-D monotonic dataset without loading it all."""
    lo, hi = 0, int(dataset.shape[0])
    value = int(value)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(dataset[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _m3ed_event_index_at_timestamp(event_group, timestamp_us):
    timestamps = event_group["t"]
    ms_map = event_group.get("ms_map_idx", None)

    if len(timestamps) == 0:
        return 0

    if ms_map is not None and len(ms_map) >= 2:
        # M3ED normally uses microseconds from the common sequence origin.
        candidate_ms = int(timestamp_us) // 1000
        if not (0 <= candidate_ms < len(ms_map) - 1):
            first_t = int(timestamps[0])
            candidate_ms = (int(timestamp_us) - first_t) // 1000

        if 0 <= candidate_ms < len(ms_map) - 1:
            i0 = int(ms_map[candidate_ms])
            i1 = int(ms_map[candidate_ms + 1])
            # Only trust an accelerator if its interval brackets the true
            # lower bound. Otherwise use the full HDF5 binary search. This
            # also handles duplicated timestamps and nonzero time origins.
            if (0 <= i0 < i1 <= len(timestamps)
                    and (i0 == 0 or int(timestamps[i0 - 1]) < int(timestamp_us))
                    and (i1 == len(timestamps) or int(timestamps[i1]) >= int(timestamp_us))):
                local_t = np.asarray(
                    timestamps[i0:i1], dtype=np.int64
                )
                return i0 + int(
                    np.searchsorted(local_t, int(timestamp_us), side="left")
                )

    return _m3ed_h5_searchsorted(timestamps, timestamp_us)

