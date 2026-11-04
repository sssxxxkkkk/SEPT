#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import colorsys
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import h5py
import numpy as np
import tensorflow as tf

import itertools
SCRIPT_DIR = Path(__file__).resolve().parent


for candidate in (
    SCRIPT_DIR / "kubric" / "challenges",
    Path.cwd() / "kubric" / "challenges",
):
    if candidate.is_dir():
        candidate_string = str(candidate)

        if candidate_string not in sys.path:
            sys.path.insert(0, candidate_string)


from point_tracking.dataset import add_tracks

from movi.movi_f import (
    convert_float_to_uint16,
    read_png,
    read_tiff,
    subsample_avg,
    subsample_nearest_neighbor,
)


REQUIRED_MODALITIES = (
    "rgba",
    "segmentation",
    "depth",
    "normal",
    "object_coordinates",
)

IMAGE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
    ".exr",
    ".pfm",
}

INDEXED_STEM_RE = re.compile(
    r"^(?P<modality>.+)_(?P<index>\d+)$"
)


def detect_depth_quantization_problem(
    depth_frames: np.ndarray,
    segmentation_array: np.ndarray,
    *,
    occlusion_tolerance: float = 0.01,
    bad_fraction_threshold: float = 0.01,
    extreme_depth_threshold: float = 1e4,
    verbose: bool = True,
) -> tuple[bool, dict]:
    """
    Detect whether global float32 -> uint16 depth quantization is likely to
    corrupt foreground depth enough to trigger false occlusion in Kubric
    add_tracks().

    Parameters
    ----------
    depth_frames:
        Depth array with shape [T,H,W] or [T,H,W,1].
        Expected to contain metric float depth.

    segmentation_array:
        Instance segmentation with shape [T,H,W] or [T,H,W,1].
        Background ID must be 0, foreground IDs > 0.

    occlusion_tolerance:
        Kubric uses roughly:
            observed_depth < projected_depth * 0.99
        so 0.01 corresponds to a 1% depth tolerance.

    bad_fraction_threshold:
        Mark the sample as problematic if more than this fraction of
        foreground pixels would become >1% too shallow after uint16
        quantization.

    extreme_depth_threshold:
        Only used for diagnostics. Counts pixels above this depth.

    verbose:
        Print diagnostics.

    Returns
    -------
    is_bad:
        True if this sample is likely to suffer from the quantization issue.

    diagnostics:
        Dictionary containing detailed statistics.
    """

    depth = np.asarray(depth_frames)
    seg = np.asarray(segmentation_array)

    # ------------------------------------------------------------
    # Normalize shapes
    # ------------------------------------------------------------

    if depth.ndim == 4:
        if depth.shape[-1] != 1:
            raise ValueError(
                f"Expected depth last dimension to be 1, "
                f"got shape {depth.shape}."
            )
        depth = depth[..., 0]

    if seg.ndim == 4:
        if seg.shape[-1] != 1:
            raise ValueError(
                f"Expected segmentation last dimension to be 1, "
                f"got shape {seg.shape}."
            )
        seg = seg[..., 0]

    if depth.shape != seg.shape:
        raise ValueError(
            f"Depth and segmentation shapes do not match: "
            f"{depth.shape} vs {seg.shape}"
        )

    # ------------------------------------------------------------
    # Basic valid masks
    # ------------------------------------------------------------

    finite_positive = (
        np.isfinite(depth)
        & (depth > 0)
    )

    if not np.any(finite_positive):
        diagnostics = {
            "reason": "no_valid_depth",
        }

        if verbose:
            print(
                "[DEPTH QC] BAD: "
                "No finite positive depth values."
            )

        return True, diagnostics

    foreground = (
        finite_positive
        & (seg > 0)
    )

    background = (
        finite_positive
        & (seg == 0)
    )

    if not np.any(foreground):
        diagnostics = {
            "reason": "no_foreground_depth",
        }

        if verbose:
            print(
                "[DEPTH QC] WARNING: "
                "No valid foreground pixels."
            )

        return False, diagnostics

    # ------------------------------------------------------------
    # Exactly reproduce global uint16 depth range
    # ------------------------------------------------------------

    valid_depth = depth[finite_positive]

    depth_min = float(np.min(valid_depth))
    depth_max = float(np.max(valid_depth))

    depth_range = depth_max - depth_min

    if (
        not np.isfinite(depth_range)
        or depth_range <= 0
    ):
        diagnostics = {
            "reason": "invalid_depth_range",
            "depth_min": depth_min,
            "depth_max": depth_max,
        }

        if verbose:
            print(
                "[DEPTH QC] BAD: "
                f"Invalid depth range "
                f"[{depth_min}, {depth_max}]."
            )

        return True, diagnostics

    quantization_step = (
        depth_range / 65535.0
    )

    # ------------------------------------------------------------
    # Only simulate quantization on foreground pixels.
    #
    # This avoids allocating another full T x H x W uint16 volume.
    # ------------------------------------------------------------

    fg_depth = depth[foreground].astype(
        np.float64,
        copy=False,
    )

    normalized = (
        (fg_depth - depth_min)
        / depth_range
    )

    quantized = np.rint(
        normalized * 65535.0
    )

    quantized = np.clip(
        quantized,
        0.0,
        65535.0,
    )

    reconstructed = (
        depth_min
        + quantized
        * depth_range
        / 65535.0
    )

    # ------------------------------------------------------------
    # Quantization errors
    # ------------------------------------------------------------

    relative_error = (
        np.abs(
            reconstructed - fg_depth
        )
        / np.maximum(
            fg_depth,
            1e-12,
        )
    )

    # This one is particularly important:
    #
    # add_tracks effectively considers a point occluded when
    # observed depth is >1% shallower than its geometric depth.
    #
    # Since the raw foreground depth has already been shown to
    # agree with geometry, this is a very good proxy for
    # false depth-based occlusion caused purely by quantization.
    false_occlusion_risk = (
        reconstructed
        < fg_depth
        * (1.0 - occlusion_tolerance)
    )

    bad_fraction = float(
        np.mean(false_occlusion_risk)
    )

    # ------------------------------------------------------------
    # Outlier diagnostics
    # ------------------------------------------------------------

    extreme_mask = (
        finite_positive
        & (depth > extreme_depth_threshold)
    )

    extreme_count = int(
        np.sum(extreme_mask)
    )

    extreme_fraction = float(
        np.mean(extreme_mask)
    )

    if extreme_count > 0:

        extreme_seg_ids, extreme_seg_counts = (
            np.unique(
                seg[extreme_mask],
                return_counts=True,
            )
        )

        extreme_seg_distribution = {
            int(k): int(v)
            for k, v in zip(
                extreme_seg_ids,
                extreme_seg_counts,
            )
        }

    else:
        extreme_seg_distribution = {}

    # ------------------------------------------------------------
    # Per-frame maximum depth
    # ------------------------------------------------------------

    frame_max = np.full(
        depth.shape[0],
        np.nan,
        dtype=np.float64,
    )

    for t in range(depth.shape[0]):

        valid_t = finite_positive[t]

        if np.any(valid_t):
            frame_max[t] = float(
                np.max(
                    depth[t][valid_t]
                )
            )

    max_frame = int(
        np.nanargmax(frame_max)
    )

    # ------------------------------------------------------------
    # Final decision
    # ------------------------------------------------------------

    is_bad = (
        bad_fraction
        > bad_fraction_threshold
    )

    diagnostics = {
        "depth_min": depth_min,
        "depth_max": depth_max,
        "depth_range": depth_range,

        "quantization_step":
            quantization_step,

        "foreground_pixels":
            int(np.sum(foreground)),

        "foreground_depth_median":
            float(np.median(fg_depth)),

        "foreground_depth_p95":
            float(
                np.percentile(
                    fg_depth,
                    95,
                )
            ),

        "foreground_depth_max":
            float(np.max(fg_depth)),

        "quant_relative_error_median":
            float(
                np.median(
                    relative_error
                )
            ),

        "quant_relative_error_p95":
            float(
                np.percentile(
                    relative_error,
                    95,
                )
            ),

        "quant_relative_error_max":
            float(
                np.max(
                    relative_error
                )
            ),

        "false_occlusion_risk_fraction":
            bad_fraction,

        "extreme_depth_threshold":
            extreme_depth_threshold,

        "extreme_depth_count":
            extreme_count,

        "extreme_depth_fraction":
            extreme_fraction,

        "extreme_seg_distribution":
            extreme_seg_distribution,

        "max_depth_frame":
            max_frame,

        "max_depth_frame_value":
            float(frame_max[max_frame]),

        "is_bad":
            bool(is_bad),
    }

    # ------------------------------------------------------------
    # Pretty print
    # ------------------------------------------------------------

    if verbose:

        status = (
            "BAD"
            if is_bad
            else "OK"
        )

        print()
        print(
            "========================================"
        )
        print(
            f"DEPTH QUANTIZATION QC: {status}"
        )
        print(
            "========================================"
        )

        print(
            f"depth range: "
            f"{depth_min:.6g} .. "
            f"{depth_max:.6g}"
        )

        print(
            f"uint16 step: "
            f"{quantization_step:.6g}"
        )

        print(
            f"foreground depth median: "
            f"{diagnostics['foreground_depth_median']:.6g}"
        )

        print(
            f"foreground depth p95: "
            f"{diagnostics['foreground_depth_p95']:.6g}"
        )

        print()
        print(
            "foreground quantization relative error:"
        )

        print(
            "  median:",
            diagnostics[
                "quant_relative_error_median"
            ],
        )

        print(
            "  p95:",
            diagnostics[
                "quant_relative_error_p95"
            ],
        )

        print(
            "  max:",
            diagnostics[
                "quant_relative_error_max"
            ],
        )

        print()
        print(
            "false depth-occlusion risk:"
        )

        print(
            f"  {bad_fraction * 100:.4f}% "
            f"of foreground pixels"
        )

        print(
            f"  threshold: "
            f"{bad_fraction_threshold * 100:.4f}%"
        )

        print()
        print(
            f"depth > "
            f"{extreme_depth_threshold:g}: "
            f"{extreme_count} pixels "
            f"({extreme_fraction * 100:.8f}%)"
        )

        if extreme_seg_distribution:

            print(
                "extreme-depth segmentation IDs:"
            )

            for seg_id, count in sorted(
                extreme_seg_distribution.items()
            ):
                print(
                    f"  seg={seg_id:2d}: "
                    f"{count}"
                )

        print(
            f"largest depth occurs in frame "
            f"{max_frame}: "
            f"{frame_max[max_frame]:.6g}"
        )

    return is_bad, diagnostics



def _estimate_background_depth_replacement(
    depth: np.ndarray,
    segmentation: np.ndarray,
    t: int,
    y: int,
    x: int,
    valid_upper_bound: float,
) -> float:
    """Estimate a replacement for one invalid background depth pixel."""
    height = depth.shape[1]
    width = depth.shape[2]

    # Prefer local background values from the same frame.
    for radius in (2, 4, 8, 16):
        y0 = max(0, y - radius)
        y1 = min(height, y + radius + 1)
        x0 = max(0, x - radius)
        x1 = min(width, x + radius + 1)

        patch_depth = depth[t, y0:y1, x0:x1]
        patch_seg = segmentation[t, y0:y1, x0:x1]

        valid = (
            np.isfinite(patch_depth)
            & (patch_depth > 0)
            & (patch_depth <= valid_upper_bound)
            & (patch_seg == 0)
        )

        values = patch_depth[valid]

        if values.size >= 4:
            return float(np.median(values))

    # Fallback: background median of the same frame.
    frame_depth = depth[t]
    frame_seg = segmentation[t]

    valid_frame_background = (
        np.isfinite(frame_depth)
        & (frame_depth > 0)
        & (frame_depth <= valid_upper_bound)
        & (frame_seg == 0)
    )

    frame_values = frame_depth[valid_frame_background]

    if frame_values.size:
        return float(np.median(frame_values))

    # Last fallback: global background median.
    valid_global_background = (
        np.isfinite(depth)
        & (depth > 0)
        & (depth <= valid_upper_bound)
        & (segmentation == 0)
    )

    global_values = depth[valid_global_background]

    if global_values.size:
        return float(np.median(global_values))

    raise RuntimeError(
        "Unable to estimate a replacement value for an "
        "extreme background depth pixel."
    )


def repair_depth_quantization_outliers(
    depth_frames: np.ndarray,
    segmentation_array: np.ndarray,
    *,
    occlusion_tolerance: float = 0.01,
    bad_fraction_threshold: float = 0.01,
    extreme_depth_threshold: float = 1000.0,
    robust_percentile: float = 99.999,
    outlier_ratio: float = 100.0,
    max_repair_pixels: int = 1000,
    verbose: bool = True,
) -> tuple[np.ndarray, dict, dict, list[dict[str, Any]]]:
    """
    Conservatively repair isolated extreme BACKGROUND depth outliers.

    Automatic repair is intentionally restricted:
      * the original depth QC must report BAD;
      * only segmentation ID 0 is modified;
      * the value must be extreme relative to the robust scene depth range;
      * the repaired volume must pass the same QC afterwards.
    """
    depth = np.array(depth_frames, copy=True)
    seg = np.asarray(segmentation_array)

    if depth.ndim == 4:
        if depth.shape[-1] != 1:
            raise ValueError(
                f"Expected depth last dimension 1, got {depth.shape}."
            )
        depth_view = depth[..., 0]
    elif depth.ndim == 3:
        depth_view = depth
    else:
        raise ValueError(f"Unsupported depth shape: {depth.shape}")

    if seg.ndim == 4:
        if seg.shape[-1] != 1:
            raise ValueError(
                f"Expected segmentation last dimension 1, got {seg.shape}."
            )
        seg_view = seg[..., 0]
    elif seg.ndim == 3:
        seg_view = seg
    else:
        raise ValueError(
            f"Unsupported segmentation shape: {seg.shape}"
        )

    if depth_view.shape != seg_view.shape:
        raise ValueError(
            "Depth and segmentation shapes do not match: "
            f"{depth_view.shape} vs {seg_view.shape}"
        )

    before_bad, before_qc = detect_depth_quantization_problem(
        depth,
        seg,
        occlusion_tolerance=occlusion_tolerance,
        bad_fraction_threshold=bad_fraction_threshold,
        extreme_depth_threshold=extreme_depth_threshold,
        verbose=verbose,
    )

    if not before_bad:
        return depth, before_qc, before_qc, []

    valid = np.isfinite(depth_view) & (depth_view > 0)
    valid_values = depth_view[valid]

    if valid_values.size == 0:
        raise RuntimeError(
            "Cannot repair depth: no finite positive depth values."
        )

    robust_high = float(
        np.percentile(valid_values, robust_percentile)
    )

    candidate_threshold = max(
        float(extreme_depth_threshold),
        robust_high * float(outlier_ratio),
    )

    # Never silently repair foreground depth.
    extreme_foreground = (
        valid
        & (seg_view > 0)
        & (depth_view > candidate_threshold)
    )

    if np.any(extreme_foreground):
        t, y, x = map(
            int,
            np.argwhere(extreme_foreground)[0],
        )
        raise RuntimeError(
            "Depth QC failed, but an extreme value lies on foreground. "
            "Automatic repair is disabled for foreground pixels. "
            f"First pixel: frame={t}, y={y}, x={x}, "
            f"depth={float(depth_view[t, y, x]):.6g}, "
            f"repair_threshold={candidate_threshold:.6g}."
        )

    repair_mask = (
        valid
        & (seg_view == 0)
        & (depth_view > candidate_threshold)
    )
    locations = np.argwhere(repair_mask)

    if locations.shape[0] == 0:
        raise RuntimeError(
            "Depth QC failed, but no safely repairable extreme background "
            "outlier was found. "
            f"robust_high={robust_high:.6g}, "
            f"repair_threshold={candidate_threshold:.6g}, "
            f"depth_max={before_qc.get('depth_max')}."
        )

    if locations.shape[0] > max_repair_pixels:
        raise RuntimeError(
            "Too many extreme background pixels require repair: "
            f"{locations.shape[0]} > {max_repair_pixels}. "
            "Refusing automatic repair."
        )

    if verbose:
        print()
        print("========================================")
        print("REPAIRING EXTREME BACKGROUND DEPTH")
        print("========================================")
        print(
            f"robust p{robust_percentile:g} depth: "
            f"{robust_high:.6g}"
        )
        print(f"repair threshold: {candidate_threshold:.6g}")
        print(f"pixels to repair: {locations.shape[0]}")

    repairs: list[dict[str, Any]] = []

    for location in locations:
        t, y, x = map(int, location)

        old_depth = float(depth_view[t, y, x])

        new_depth = _estimate_background_depth_replacement(
            depth_view,
            seg_view,
            t,
            y,
            x,
            candidate_threshold,
        )

        depth_view[t, y, x] = new_depth

        repairs.append(
            {
                "frame": t,
                "y": y,
                "x": x,
                "segmentation_id": 0,
                "old_depth": old_depth,
                "new_depth": new_depth,
            }
        )

        if verbose:
            print(
                f"  frame={t:3d} x={x:4d} y={y:4d}: "
                f"{old_depth:.6e} -> {new_depth:.6g}"
            )

    after_bad, after_qc = detect_depth_quantization_problem(
        depth,
        seg,
        occlusion_tolerance=occlusion_tolerance,
        bad_fraction_threshold=bad_fraction_threshold,
        extreme_depth_threshold=extreme_depth_threshold,
        verbose=verbose,
    )

    if after_bad:
        raise RuntimeError(
            "Automatic depth repair did not make the sample pass QC. "
            "Refusing to regenerate annotations automatically. "
            f"Remaining false-occlusion risk="
            f"{after_qc.get('false_occlusion_risk_fraction')}."
        )

    return depth, before_qc, after_qc, repairs


def decode_hdf5_string(value: Any) -> str:
    """Convert an HDF5 string value into a Python string."""
    if isinstance(value, bytes):
        return value.decode("utf-8")

    return str(value)


def ensure_hwc(
    array: np.ndarray,
    modality: str,
) -> np.ndarray:
    """Ensure that an image has height, width, and channel axes."""
    array = np.asarray(array)

    if array.ndim == 2:
        return array[..., np.newaxis]

    if array.ndim == 3:
        return array

    raise ValueError(
        f"Unsupported {modality} image shape: {array.shape}"
    )


def kubric_hls_palette(
    n_colors: int,
    first_hue: float = 0.01,
    lightness: float = 0.5,
    saturation: float = 0.7,
) -> np.ndarray:
    """Reproduce the deterministic HLS palette used by Kubric."""
    if n_colors < 1:
        raise ValueError(
            f"n_colors must be at least 1, got {n_colors}"
        )

    hues = np.linspace(
        0.0,
        1.0,
        int(n_colors) + 1,
    )[:-1]

    hues = (hues + first_hue) % 1.0

    palette = [(0.0, 0.0, 0.0)]

    palette.extend(
        colorsys.hls_to_rgb(
            float(hue),
            lightness,
            saturation,
        )
        for hue in hues
    )

    return np.round(
        np.asarray(
            palette,
            dtype=np.float64,
        ) * 255.0
    ).astype(np.uint8)


class RawSceneReader:
    """Read scene data directly from a raw directory."""

    source_kind = "raw"

    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir
        self._frame_maps: dict[str, dict[int, Path]] = {}

    def close(self) -> None:
        """Match the HDF5 reader interface."""
        return None

    def _build_frame_map(
        self,
        modality: str,
    ) -> dict[int, Path]:
        if modality in self._frame_maps:
            return self._frame_maps[modality]

        frame_map: dict[int, Path] = {}

        for path in sorted(self.raw_dir.rglob("*")):
            if not path.is_file():
                continue

            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            match = INDEXED_STEM_RE.match(path.stem)

            if match is None:
                continue

            if match.group("modality") != modality:
                continue

            frame_index = int(match.group("index"))

            if frame_index in frame_map:
                raise RuntimeError(
                    f"Duplicate {modality} frame index "
                    f"{frame_index}:\n"
                    f"  {frame_map[frame_index]}\n"
                    f"  {path}"
                )

            frame_map[frame_index] = path

        self._frame_maps[modality] = frame_map
        return frame_map

    def available_indices(
        self,
        modality: str,
    ) -> set[int]:
        return set(self._build_frame_map(modality))

    def read_frame(
        self,
        modality: str,
        frame_index: int,
    ) -> np.ndarray:
        frame_map = self._build_frame_map(modality)

        if frame_index not in frame_map:
            raise KeyError(
                f"Missing raw frame "
                f"{modality}_{frame_index:05d} "
                f"under {self.raw_dir}"
            )

        path = frame_map[frame_index]

        if modality == "depth":
            return np.asarray(
                read_tiff(str(path))
            )

        return np.asarray(
            read_png(str(path))
        )

    def read_metadata(self) -> dict[str, Any]:
        metadata_path = self.raw_dir / "metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Missing metadata.json: {metadata_path}"
            )

        with metadata_path.open(
            "r",
            encoding="utf-8-sig",
        ) as handle:
            return json.load(handle)


class HDF5SceneReader:
    """Read scene data from one converted HDF5 sample."""

    source_kind = "hdf5"

    def __init__(self, hdf5_path: Path):
        self.hdf5_path = hdf5_path
        self.h5 = h5py.File(hdf5_path, "r")

        self._modality_groups: dict[str, h5py.Group] = {}
        self._index_maps: dict[str, dict[int, int]] = {}

        if "raw" not in self.h5:
            self.h5.close()

            raise RuntimeError(
                f"Missing /raw group in HDF5: "
                f"{hdf5_path}"
            )

        for encoded_name, node in self.h5["raw"].items():
            if not isinstance(node, h5py.Group):
                continue

            modality = decode_hdf5_string(
                node.attrs.get(
                    "modality",
                    unquote(encoded_name),
                )
            )

            self._modality_groups[modality] = node

    def close(self) -> None:
        self.h5.close()

    def _build_index_map(
        self,
        modality: str,
    ) -> dict[int, int]:
        if modality in self._index_maps:
            return self._index_maps[modality]

        if modality not in self._modality_groups:
            self._index_maps[modality] = {}
            return {}

        group = self._modality_groups[modality]

        if "frame_indices" not in group:
            raise RuntimeError(
                f"HDF5 modality {modality!r} "
                f"does not contain frame_indices."
            )

        if "data" not in group:
            raise RuntimeError(
                f"HDF5 modality {modality!r} "
                f"does not contain data."
            )

        frame_indices = np.asarray(
            group["frame_indices"][:],
            dtype=np.int64,
        )

        if group["data"].shape[0] != frame_indices.shape[0]:
            raise RuntimeError(
                f"HDF5 modality {modality!r} has "
                "inconsistent data and frame_indices lengths."
            )

        index_map: dict[int, int] = {}

        for row_index, frame_index_value in enumerate(
            frame_indices
        ):
            frame_index = int(frame_index_value)

            if frame_index < 0:
                continue

            if frame_index in index_map:
                raise RuntimeError(
                    f"Duplicate HDF5 frame index "
                    f"{frame_index} for modality "
                    f"{modality!r}"
                )

            index_map[frame_index] = row_index

        self._index_maps[modality] = index_map
        return index_map

    def available_indices(
        self,
        modality: str,
    ) -> set[int]:
        return set(self._build_index_map(modality))

    def read_frame(
        self,
        modality: str,
        frame_index: int,
    ) -> np.ndarray:
        index_map = self._build_index_map(modality)

        if frame_index not in index_map:
            raise KeyError(
                f"HDF5 does not contain modality "
                f"{modality!r}, frame index "
                f"{frame_index}: {self.hdf5_path}"
            )

        group = self._modality_groups[modality]
        row_index = index_map[frame_index]

        return np.asarray(
            group["data"][row_index]
        )

    def _read_raw_auxiliary_file(
        self,
        relative_name: str,
    ) -> bytes:
        if "raw_auxiliary" not in self.h5:
            raise RuntimeError(
                f"Missing /raw_auxiliary group in "
                f"{self.hdf5_path}"
            )

        exact_match: bytes | None = None
        basename_match: bytes | None = None

        auxiliary_group = self.h5["raw_auxiliary"]

        for item_name in sorted(auxiliary_group.keys()):
            item_group = auxiliary_group[item_name]

            stored_name = decode_hdf5_string(
                item_group.attrs["relative_name"]
            )

            payload = item_group["data"][:].tobytes()

            if stored_name == relative_name:
                exact_match = payload
                break

            if Path(stored_name).name == Path(relative_name).name:
                basename_match = payload

        if exact_match is not None:
            return exact_match

        if basename_match is not None:
            return basename_match

        raise FileNotFoundError(
            f"{relative_name!r} was not found under "
            f"/raw_auxiliary in {self.hdf5_path}"
        )

    def read_metadata(self) -> dict[str, Any]:
        payload = self._read_raw_auxiliary_file(
            "metadata.json"
        )

        return json.loads(
            payload.decode("utf-8-sig")
        )


SceneReader = RawSceneReader | HDF5SceneReader


def common_frame_indices(
    reader: SceneReader,
) -> list[int]:
    """Return frame indices present in every required modality."""
    index_sets = [
        reader.available_indices(modality)
        for modality in REQUIRED_MODALITIES
    ]

    missing_modalities = [
        modality
        for modality, indices in zip(
            REQUIRED_MODALITIES,
            index_sets,
        )
        if not indices
    ]

    if missing_modalities:
        raise RuntimeError(
            f"Source {reader.source_kind!r} is missing "
            "modalities: "
            + ", ".join(missing_modalities)
        )

    common = set.intersection(*index_sets)

    if not common:
        raise RuntimeError(
            f"Source {reader.source_kind!r} has no "
            "frame indices shared by all required modalities."
        )

    return sorted(common)


def choose_scene_reader(
    scene_dir: Path,
    hdf5_name: str,
    num_frames: int,
) -> tuple[SceneReader, Path]:
    """Prefer complete raw data and otherwise use the HDF5 file."""
    scene_dir = scene_dir.resolve()

    if scene_dir.is_file():
        if scene_dir.suffix.lower() not in {
            ".h5",
            ".hdf5",
        }:
            raise ValueError(
                f"Unsupported scene file: {scene_dir}"
            )

        sample_dir = scene_dir.parent
        raw_dir = sample_dir / "raw"
        hdf5_path = scene_dir

    elif scene_dir.name == "raw":
        raw_dir = scene_dir
        sample_dir = scene_dir.parent
        hdf5_path = sample_dir / hdf5_name

    else:
        sample_dir = scene_dir
        raw_dir = sample_dir / "raw"
        hdf5_path = sample_dir / hdf5_name

    if raw_dir.is_dir():
        raw_reader = RawSceneReader(raw_dir)

        try:
            raw_indices = common_frame_indices(
                raw_reader
            )

            if len(raw_indices) >= num_frames:
                print(
                    "Reading scene data from raw directory: "
                    f"{raw_dir}"
                )

                return raw_reader, sample_dir

            print(
                f"raw/ contains only {len(raw_indices)} "
                "complete aligned frames; falling back "
                "to HDF5."
            )

        except Exception as error:
            print(
                f"raw/ is not usable: {error}\n"
                "Falling back to HDF5."
            )

    if hdf5_path.is_file():
        hdf5_reader = HDF5SceneReader(
            hdf5_path
        )

        try:
            hdf5_indices = common_frame_indices(
                hdf5_reader
            )

            if len(hdf5_indices) < num_frames:
                raise RuntimeError(
                    f"HDF5 contains only "
                    f"{len(hdf5_indices)} complete "
                    "aligned frames, but "
                    f"--num_frames={num_frames}."
                )

        except Exception:
            hdf5_reader.close()
            raise

        print(
            f"Reading scene data from HDF5: "
            f"{hdf5_path}"
        )

        return hdf5_reader, sample_dir

    raise FileNotFoundError(
        "No usable scene source was found.\n"
        f"Checked raw directory: {raw_dir}\n"
        f"Checked HDF5 file:    {hdf5_path}"
    )


def validate_id_segmentation(
    segmentation: np.ndarray,
    num_instances: int,
    frame_index: int,
) -> np.ndarray:
    """Validate and normalize an instance-ID mask to int32 HWC."""
    array = ensure_hwc(
        segmentation,
        "segmentation",
    )

    if array.shape[-1] != 1:
        raise ValueError(
            f"Segmentation frame {frame_index} must "
            f"have one channel, but has shape "
            f"{array.shape}"
        )

    if array.dtype.kind not in {"u", "i"}:
        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"Segmentation frame {frame_index} "
                "contains NaN or Inf."
            )

        if not np.all(array == np.round(array)):
            raise ValueError(
                f"Segmentation frame {frame_index} "
                "contains non-integer values."
            )

    array = array.astype(
        np.int32,
        copy=False,
    )

    minimum_id = int(np.min(array))
    maximum_id = int(np.max(array))

    if minimum_id < 0:
        raise ValueError(
            f"Segmentation frame {frame_index} "
            f"contains negative ID {minimum_id}."
        )

    if maximum_id > num_instances:
        raise ValueError(
            f"Segmentation frame {frame_index} "
            f"contains ID {maximum_id}, but metadata "
            f"contains only {num_instances} instances."
        )

    return array


def segmentation_rgb(
    array: np.ndarray,
    frame_index: int,
) -> np.ndarray:
    """Return the first three channels as validated uint8 RGB data."""
    array = np.asarray(array)

    if (
        array.ndim != 3
        or array.shape[-1] not in {3, 4}
    ):
        raise ValueError(
            f"Legacy segmentation frame {frame_index} "
            "must have 3 or 4 channels, but has shape "
            f"{array.shape}"
        )

    rgb = array[..., :3]

    if rgb.dtype != np.uint8:
        if rgb.dtype.kind not in {"u", "i"}:
            raise ValueError(
                f"Legacy segmentation frame "
                f"{frame_index} has unsupported dtype "
                f"{rgb.dtype}."
            )

        minimum_value = int(np.min(rgb))
        maximum_value = int(np.max(rgb))

        if minimum_value < 0 or maximum_value > 255:
            raise ValueError(
                f"Legacy segmentation frame "
                f"{frame_index} has values outside "
                "the uint8 range: "
                f"[{minimum_value}, {maximum_value}]"
            )

        rgb = rgb.astype(np.uint8)

    return rgb


def solve_palette_mapping(
    observed_colors: np.ndarray,
    num_instances: int,
    channel_order: str,
) -> dict[tuple[int, int, int], int] | None:
    """Solve an exact color-to-ID mapping for one channel order."""
    if channel_order == "RGB":
        colors_to_match = observed_colors

    elif channel_order == "BGR":
        colors_to_match = observed_colors[:, ::-1]

    else:
        raise ValueError(
            f"Unsupported channel order: {channel_order}"
        )

    unique_solutions: dict[
        tuple[int, ...],
        list[int],
    ] = {}

    for candidate_max_id in range(
        num_instances + 1
    ):
        palette = kubric_hls_palette(
            candidate_max_id + 1
        )

        # IDs can only be between 0 and candidate_max_id.
        usable_palette = palette[
            :candidate_max_id + 1
        ]

        mapped_ids: list[int] = []
        valid_candidate = True

        for color in colors_to_match:
            matches = np.flatnonzero(
                np.all(
                    usable_palette
                    == color[np.newaxis, :],
                    axis=1,
                )
            )

            if matches.size != 1:
                valid_candidate = False
                break

            mapped_ids.append(
                int(matches[0])
            )

        if valid_candidate:
            solution_key = tuple(
                mapped_ids
            )

            unique_solutions.setdefault(
                solution_key,
                [],
            ).append(candidate_max_id)

    if not unique_solutions:
        return None

    if len(unique_solutions) > 1:
        descriptions = [
            {
                "mapped_ids": list(solution_key),
                "candidate_max_ids": candidate_max_ids,
            }
            for solution_key, candidate_max_ids
            in unique_solutions.items()
        ]

        raise RuntimeError(
            "Legacy segmentation palette decoding "
            f"is ambiguous for channel order "
            f"{channel_order}. Solutions: "
            f"{descriptions}"
        )

    mapped_ids = next(
        iter(unique_solutions)
    )

    return {
        tuple(
            int(value)
            for value in original_color
        ): int(instance_id)
        for original_color, instance_id in zip(
            observed_colors,
            mapped_ids,
        )
    }


def infer_legacy_segmentation_mapping(
    reader: SceneReader,
    num_instances: int,
) -> tuple[
    dict[tuple[int, int, int], int] | None,
    str | None,
]:
    """Infer one global palette mapping from all available frames."""
    observed_color_set: set[
        tuple[int, int, int]
    ] = set()

    saw_scalar_segmentation = False
    saw_color_segmentation = False

    segmentation_indices = sorted(
        reader.available_indices(
            "segmentation"
        )
    )

    for frame_index in segmentation_indices:
        frame = np.asarray(
            reader.read_frame(
                "segmentation",
                frame_index,
            )
        )

        if frame.ndim == 2:
            saw_scalar_segmentation = True
            continue

        if (
            frame.ndim == 3
            and frame.shape[-1] == 1
        ):
            saw_scalar_segmentation = True
            continue

        if (
            frame.ndim == 3
            and frame.shape[-1] in {3, 4}
        ):
            saw_color_segmentation = True

            rgb = segmentation_rgb(
                frame,
                frame_index,
            )

            unique_colors = np.unique(
                rgb.reshape(-1, 3),
                axis=0,
            )

            observed_color_set.update(
                tuple(
                    int(value)
                    for value in color
                )
                for color in unique_colors
            )

            continue

        raise ValueError(
            f"Unsupported segmentation shape at "
            f"frame {frame_index}: {frame.shape}"
        )

    if (
        saw_scalar_segmentation
        and saw_color_segmentation
    ):
        raise RuntimeError(
            "The segmentation modality mixes "
            "scalar-ID frames and legacy RGB frames."
        )

    if not saw_color_segmentation:
        return None, None

    if not observed_color_set:
        raise RuntimeError(
            "No colors were found in the legacy "
            "segmentation data."
        )

    observed_colors = np.asarray(
        sorted(observed_color_set),
        dtype=np.uint8,
    )

    possible_mappings: dict[
        tuple[
            tuple[
                tuple[int, int, int],
                int,
            ],
            ...,
        ],
        list[str],
    ] = {}

    for channel_order in ("RGB", "BGR"):
        mapping = solve_palette_mapping(
            observed_colors,
            num_instances,
            channel_order,
        )

        if mapping is None:
            continue

        mapping_key = tuple(
            sorted(mapping.items())
        )

        possible_mappings.setdefault(
            mapping_key,
            [],
        ).append(channel_order)

    if not possible_mappings:
        raise RuntimeError(
            "Unable to decode the legacy RGB "
            "segmentation palette.\n"
            f"Observed colors: "
            f"{observed_colors.tolist()}\n"
            f"Metadata instance count: "
            f"{num_instances}"
        )

    if len(possible_mappings) > 1:
        descriptions = [
            {
                "mapping": dict(mapping_key),
                "channel_orders": channel_orders,
            }
            for mapping_key, channel_orders
            in possible_mappings.items()
        ]

        raise RuntimeError(
            "Legacy segmentation palette decoding "
            "produced multiple different mappings: "
            f"{descriptions}"
        )

    mapping_key, channel_orders = next(
        iter(possible_mappings.items())
    )

    mapping = dict(mapping_key)

    channel_order_description = "/".join(
        channel_orders
    )

    return (
        mapping,
        channel_order_description,
    )


def decode_legacy_segmentation_frame(
    frame: np.ndarray,
    mapping: dict[
        tuple[int, int, int],
        int,
    ],
    num_instances: int,
    frame_index: int,
) -> np.ndarray:
    """Decode one RGB palette frame into scalar instance IDs."""
    rgb = segmentation_rgb(
        frame,
        frame_index,
    )

    unique_colors, inverse = np.unique(
        rgb.reshape(-1, 3),
        axis=0,
        return_inverse=True,
    )

    unique_ids = np.empty(
        unique_colors.shape[0],
        dtype=np.int32,
    )

    for color_index, color in enumerate(
        unique_colors
    ):
        color_key = tuple(
            int(value)
            for value in color
        )

        if color_key not in mapping:
            raise RuntimeError(
                f"Unknown legacy segmentation color "
                f"{color_key} at frame "
                f"{frame_index}."
            )

        unique_ids[color_index] = mapping[
            color_key
        ]

    decoded = unique_ids[inverse].reshape(
        rgb.shape[0],
        rgb.shape[1],
        1,
    )

    return validate_id_segmentation(
        decoded,
        num_instances,
        frame_index,
    )


def prepare_segmentation_frames(
    reader: SceneReader,
    frame_indices: list[int],
    target_size: tuple[int, int],
    num_instances: int,
) -> np.ndarray:
    """Load, decode, resize, and validate segmentation masks."""
    (
        legacy_mapping,
        channel_order,
    ) = infer_legacy_segmentation_mapping(
        reader,
        num_instances,
    )

    if legacy_mapping is not None:
        print(
            "Detected legacy RGB segmentation data. "
            f"Palette channel order: "
            f"{channel_order}."
        )

        print(
            "Recovered color-to-ID mapping: "
            f"{dict(sorted(legacy_mapping.items()))}"
        )

    segmentation_frames: list[
        np.ndarray
    ] = []

    for frame_index in frame_indices:
        stored_frame = np.asarray(
            reader.read_frame(
                "segmentation",
                frame_index,
            )
        )

        if legacy_mapping is None:
            id_frame = validate_id_segmentation(
                stored_frame,
                num_instances,
                frame_index,
            )

        else:
            id_frame = (
                decode_legacy_segmentation_frame(
                    stored_frame,
                    legacy_mapping,
                    num_instances,
                    frame_index,
                )
            )

        resized_frame = (
            subsample_nearest_neighbor(
                id_frame,
                target_size,
            )
        )

        resized_frame = (
            validate_id_segmentation(
                resized_frame,
                num_instances,
                frame_index,
            )
        )

        segmentation_frames.append(
            resized_frame
        )

    segmentation_array = np.stack(
        segmentation_frames,
        axis=0,
    ).astype(
        np.int32,
        copy=False,
    )

    print(
        "Segmentation summary:\n"
        f"  shape: {segmentation_array.shape}\n"
        f"  dtype: {segmentation_array.dtype}\n"
        f"  minimum ID: "
        f"{int(segmentation_array.min())}\n"
        f"  maximum ID: "
        f"{int(segmentation_array.max())}\n"
        f"  visible IDs: "
        f"{np.unique(segmentation_array).tolist()}\n"
        f"  metadata instances: "
        f"{num_instances}"
    )

    return segmentation_array


def load_resized_frames(
    reader: SceneReader,
    modality: str,
    frame_indices: list[int],
    target_size: tuple[int, int],
    average: bool = False,
) -> np.ndarray:
    """Load and resize one non-segmentation modality."""
    frames: list[np.ndarray] = []

    for frame_index in frame_indices:
        frame = ensure_hwc(
            reader.read_frame(
                modality,
                frame_index,
            ),
            modality,
        )

        if average:
            resized = subsample_avg(
                frame,
                target_size,
            )

        else:
            resized = (
                subsample_nearest_neighbor(
                    frame,
                    target_size,
                )
            )

        frames.append(resized)

    return np.stack(
        frames,
        axis=0,
    )


def select_temporal_values(
    values: Any,
    frame_indices: list[int],
    field_name: str,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Select metadata rows for the chosen original frame indices."""
    array = np.asarray(
        values,
        dtype=dtype,
    )

    if array.ndim == 0:
        raise ValueError(
            f"Metadata field {field_name} is "
            "scalar; expected a time series."
        )

    max_frame_index = max(
        frame_indices
    )

    selected_indices = np.asarray(
        frame_indices,
        dtype=np.int64,
    )

    if array.shape[0] > max_frame_index:
        return array[selected_indices]

    if array.shape[0] == len(
        frame_indices
    ):
        return array

    raise ValueError(
        f"Metadata field {field_name} has "
        f"{array.shape[0]} time steps, but "
        "the selected frame index reaches "
        f"{max_frame_index}."
    )



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate, validate, and repair point-tracking annotations "
            "from raw files or a converted HDF5 sample."
        )
    )

    parser.add_argument(
        "--scene_dir",
        type=Path,
        required=True,
        help=(
            "Sample directory, raw directory, or direct HDF5 path. "
            "Complete raw data is preferred."
        ),
    )

    parser.add_argument(
        "--hdf5_name",
        default="data.hdf5",
        help="HDF5 filename inside the sample directory.",
    )

    parser.add_argument(
        "--resolution",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--num_frames",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--tracks_to_sample",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Regenerate even when annotations.npy already exists "
            "and depth QC is clean."
        ),
    )

    parser.add_argument(
        "--depth_bad_fraction_threshold",
        type=float,
        default=0.01,
        help=(
            "Mark depth quantization unsafe when more than this fraction "
            "of foreground pixels would become >1%% too shallow. "
            "Default: 0.01."
        ),
    )

    parser.add_argument(
        "--depth_extreme_threshold",
        type=float,
        default=1000.0,
        help=(
            "Absolute lower bound for an automatically repairable "
            "extreme depth value. Default: 1000."
        ),
    )

    parser.add_argument(
        "--depth_robust_percentile",
        type=float,
        default=99.999,
        help=(
            "Robust high percentile of valid scene depth. "
            "Default: 99.999."
        ),
    )

    parser.add_argument(
        "--depth_outlier_ratio",
        type=float,
        default=100.0,
        help=(
            "A background depth must also exceed robust_high multiplied "
            "by this ratio to be repaired automatically. Default: 100."
        ),
    )

    parser.add_argument(
        "--max_depth_repairs",
        type=int,
        default=1000,
        help=(
            "Maximum number of background depth pixels that may be "
            "automatically repaired in one sample. Default: 1000."
        ),
    )

    return parser.parse_args()


def _write_depth_repair_log(
    output_dir: Path,
    before_qc: dict,
    after_qc: dict,
    repairs: list[dict[str, Any]],
) -> None:
    """Write an audit log for samples whose depth was repaired in memory."""
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "depth_repair_log.json"

    with log_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "repair_count": len(repairs),
                "before_qc": before_qc,
                "after_qc": after_qc,
                "repairs": repairs,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Saved depth repair log: {log_path}")


def main() -> int:
    args = parse_args()

    if args.resolution < 1:
        raise ValueError("--resolution must be at least 1.")

    if args.num_frames < 1:
        raise ValueError("--num_frames must be at least 1.")

    if args.tracks_to_sample < 1:
        raise ValueError("--tracks_to_sample must be at least 1.")

    if not 0.0 <= args.depth_bad_fraction_threshold <= 1.0:
        raise ValueError(
            "--depth_bad_fraction_threshold must be in [0, 1]."
        )

    if not 0.0 < args.depth_robust_percentile < 100.0:
        raise ValueError(
            "--depth_robust_percentile must be in (0, 100)."
        )

    if args.depth_outlier_ratio <= 1.0:
        raise ValueError("--depth_outlier_ratio must be > 1.")

    if args.max_depth_repairs < 1:
        raise ValueError("--max_depth_repairs must be >= 1.")

    target_size = (
        args.resolution,
        args.resolution,
    )

    output_path = (
        args.output_dir
        / "annotations.npy"
    )

    annotation_exists = output_path.is_file()

    reader, _sample_dir = choose_scene_reader(
        scene_dir=args.scene_dir,
        hdf5_name=args.hdf5_name,
        num_frames=args.num_frames,
    )

    try:
        available_indices = common_frame_indices(reader)
        frame_indices = available_indices[:args.num_frames]

        print(
            f"Using {len(frame_indices)} aligned frames: "
            f"{frame_indices[0]} .. {frame_indices[-1]}"
        )

        metadata = reader.read_metadata()

        if "instances" not in metadata:
            raise KeyError(
                "metadata.json is missing 'instances'."
            )

        if "camera" not in metadata:
            raise KeyError(
                "metadata.json is missing 'camera'."
            )

        num_instances = len(metadata["instances"])

        # ------------------------------------------------------------
        # Existing annotation fast path:
        # load only segmentation + depth first.
        # ------------------------------------------------------------

        segmentation_array = prepare_segmentation_frames(
            reader,
            frame_indices,
            target_size,
            num_instances,
        )

        depth_frames = load_resized_frames(
            reader,
            "depth",
            frame_indices,
            target_size,
        )

        depth_bad, depth_qc = detect_depth_quantization_problem(
            depth_frames,
            segmentation_array,
            occlusion_tolerance=0.01,
            bad_fraction_threshold=(
                args.depth_bad_fraction_threshold
            ),
            extreme_depth_threshold=(
                args.depth_extreme_threshold
            ),
            verbose=True,
        )

        if depth_bad:
            print(
                "Depth QC failed. Attempting conservative "
                "background-outlier repair."
            )

            (
                depth_frames,
                before_qc,
                depth_qc,
                repair_records,
            ) = repair_depth_quantization_outliers(
                depth_frames,
                segmentation_array,
                occlusion_tolerance=0.01,
                bad_fraction_threshold=(
                    args.depth_bad_fraction_threshold
                ),
                extreme_depth_threshold=(
                    args.depth_extreme_threshold
                ),
                robust_percentile=(
                    args.depth_robust_percentile
                ),
                outlier_ratio=args.depth_outlier_ratio,
                max_repair_pixels=args.max_depth_repairs,
                verbose=True,
            )

            _write_depth_repair_log(
                args.output_dir,
                before_qc,
                depth_qc,
                repair_records,
            )

            print(
                "Depth repair passed QC. "
                "Annotations will be regenerated."
            )

        elif annotation_exists and not args.force:
            print(
                "Existing annotations.npy found and depth QC is clean. "
                f"Skipping sample: {output_path}"
            )
            return 0

        elif annotation_exists and args.force:
            print(
                "Existing annotations.npy is clean, but --force was set. "
                "Regenerating."
            )

        else:
            print(
                "annotations.npy does not exist. "
                "Generating annotations."
            )

        # ------------------------------------------------------------
        # Full generation path:
        # only reached when annotation is missing, repair was needed,
        # or --force was supplied.
        # ------------------------------------------------------------

        normal_array = load_resized_frames(
            reader,
            "normal",
            frame_indices,
            target_size,
        )

        object_coordinates_array = load_resized_frames(
            reader,
            "object_coordinates",
            frame_indices,
            target_size,
        )

        video_array = load_resized_frames(
            reader,
            "rgba",
            frame_indices,
            target_size,
            average=True,
        )[..., :3]

        depth_min = float(np.min(depth_frames))
        depth_max = float(np.max(depth_frames))

        if (
            not np.isfinite(depth_min)
            or not np.isfinite(depth_max)
        ):
            raise ValueError(
                "Depth data contains NaN or Inf values."
            )

        if depth_max <= depth_min:
            raise ValueError(
                f"Invalid depth range: [{depth_min}, {depth_max}]"
            )

        # Final safety check immediately before uint16 conversion.
        final_bad, final_qc = detect_depth_quantization_problem(
            depth_frames,
            segmentation_array,
            occlusion_tolerance=0.01,
            bad_fraction_threshold=(
                args.depth_bad_fraction_threshold
            ),
            extreme_depth_threshold=(
                args.depth_extreme_threshold
            ),
            verbose=False,
        )

        if final_bad:
            raise RuntimeError(
                "Depth remains unsafe after QC/repair; refusing to "
                "generate annotations. "
                f"false_occlusion_risk="
                f"{final_qc.get('false_occlusion_risk_fraction')}."
            )

        result: dict[str, Any] = {}

        result["normal"] = tf.convert_to_tensor(
            normal_array,
            dtype=tf.float32,
        )

        result["object_coordinates"] = (
            tf.convert_to_tensor(
                object_coordinates_array
            )
        )

        result["segmentations"] = (
            tf.convert_to_tensor(
                segmentation_array,
                dtype=tf.int32,
            )
        )

        result["video"] = tf.convert_to_tensor(
            video_array
        )

        result["depth"] = convert_float_to_uint16(
            depth_frames,
            depth_min,
            depth_max,
        )

        result["metadata"] = {
            "depth_range": [
                depth_min,
                depth_max,
            ]
        }

        result["instances"] = {}
        result["camera"] = {}

        instance_bboxes: list[np.ndarray] = []
        instance_quaternions: list[np.ndarray] = []

        for instance_index, obj in enumerate(
            metadata["instances"]
        ):
            selected_bboxes = select_temporal_values(
                obj["bboxes_3d"],
                frame_indices,
                (
                    f"instances[{instance_index}]"
                    ".bboxes_3d"
                ),
                np.float32,
            )

            selected_quaternions = select_temporal_values(
                obj["quaternions"],
                frame_indices,
                (
                    f"instances[{instance_index}]"
                    ".quaternions"
                ),
                np.float32,
            )

            instance_bboxes.append(selected_bboxes)
            instance_quaternions.append(
                selected_quaternions
            )

        result["instances"]["bboxes_3d"] = (
            tf.convert_to_tensor(
                np.asarray(
                    instance_bboxes,
                    dtype=np.float32,
                ),
                dtype=tf.float32,
            )
        )

        result["instances"]["quaternions"] = (
            tf.convert_to_tensor(
                np.asarray(
                    instance_quaternions,
                    dtype=np.float32,
                ),
                dtype=tf.float32,
            )
        )

        camera = metadata["camera"]

        result["camera"]["focal_length"] = (
            camera["focal_length"]
        )
        result["camera"]["sensor_width"] = (
            camera["sensor_width"]
        )

        result["camera"]["positions"] = (
            select_temporal_values(
                camera["positions"],
                frame_indices,
                "camera.positions",
                np.float32,
            )
        )

        result["camera"]["quaternions"] = (
            select_temporal_values(
                camera["quaternions"],
                frame_indices,
                "camera.quaternions",
                np.float32,
            )
        )

        # Includes background ID 0 and foreground IDs 1..N.
        max_seg_id = num_instances + 1

        print(
            "Calling add_tracks with "
            f"max_seg_id={max_seg_id}."
        )

        point_tracking = add_tracks(
            result,
            train_size=target_size,
            random_crop=False,
            tracks_to_sample=args.tracks_to_sample,
            max_seg_id=max_seg_id,
        )

        annotations = {
            "target_points": (
                point_tracking[
                    "target_points"
                ].numpy()
            ),
            "occluded": (
                point_tracking[
                    "occluded"
                ].numpy()
            ),
            "frame_indices": np.asarray(
                frame_indices,
                dtype=np.int64,
            ),
        }

        args.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Atomic replacement: keep any old annotation intact if
        # generation crashes before the new file is complete.
        temporary_path = (
            args.output_dir
            / ".annotations.npy.tmp"
        )

        with temporary_path.open("wb") as handle:
            np.save(handle, annotations)

        temporary_path.replace(output_path)

        print(
            f"Saved annotations: {output_path}"
        )

        return 0

    finally:
        reader.close()


if __name__ == "__main__":
    raise SystemExit(main())
