#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Visualize EventKubric point-tracking annotations on RGBA and event data.

Expected sample directory structure
-----------------------------------
sample_dir/
©À©¤©¤ data.hdf5
©À©¤©¤ annotations.npy
©¸©¤©¤ event_representations/
    ©¸©¤©¤ event_stack_v1.h5


Visualization
-------------
Each selected trajectory has its own color.

¡õ : query point
¡ñ : current visible point
X : current occluded point
line : trajectory from query time to current time


Query selection
---------------
The query trajectory selection follows the training-time strategy:

1. Prefer trajectories that are visible at least once.
2. If enough visible trajectories exist, select the required number.
3. Otherwise include all visible trajectories and fill the remaining slots
   with invisible trajectories.
4. If the number of available trajectories is still insufficient, repeat
   trajectories until exactly --num_tracks trajectories are obtained.
5. Query time is the first visible frame of the selected trajectory,
   equivalent to:

       _, first_positive_inds = torch.max(visibles.int(), dim=0)

For a trajectory that is never visible, query time is 0, matching torch.max()
on an all-zero visibility vector.


Examples
--------
python visualize_annotate.py \
    --sample_dir /path/to/sample

python visualize_annotate.py \
    --sample_dir /path/to/sample \
    --view_mode side_by_side \
    --num_tracks 64 \
    --show_opencv \
    --save_gif

python visualize_annotate.py \
    --sample_dir /path/to/sample \
    --num_tracks 32 \
    --random_points

OpenCV controls (--show_opencv)
------------------------------
Space: pause / resume
n:     advance one frame while paused
s:     save the currently displayed frame as a PNG
q/Esc: stop

Every rendered frame is also saved automatically under
track_visualization/frames/.
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import h5py
import numpy as np


# ============================================================
# Fixed file paths
# ============================================================

DATA_HDF5_NAME = "data.hdf5"

ANNOTATIONS_NAME = "annotations.npy"

EVENT_HDF5_RELATIVE_PATH = (
    Path("event_representations")
    / "event_stack_v1.h5"
)

DEFAULT_OUTPUT_DIRECTORY_NAME = (
    "track_visualization"
)


# ============================================================
# EventKubric temporal alignment
#
# prepare_event_representations.py:
#
# frame_indices = np.arange(3, 93, 3)[3:-3]
#
# produces:
#
# 12, 15, 18, ..., 81
#
# total: 24 event representations
# ============================================================

EVENT_KUBRIC_EVENT_FRAME_INDICES = np.arange(
    3,
    93,
    3,
    dtype=np.int64,
)[3:-3]


# ============================================================
# Basic utilities
# ============================================================


def decode_hdf5_string(
    value: Any,
) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")

    return str(value)


def import_cv2():
    try:
        import cv2

    except Exception as exc:
        raise ImportError(
            "OpenCV is required. Install it with:\n"
            "  pip install opencv-python"
        ) from exc

    return cv2


def resolve_sample_paths(
    sample_dir: Path,
) -> tuple[Path, Path, Path]:
    """
    Resolve and validate all fixed input paths.
    """

    sample_dir = (
        sample_dir
        .expanduser()
        .resolve()
    )

    if not sample_dir.exists():
        raise FileNotFoundError(
            f"Sample directory does not exist: "
            f"{sample_dir}"
        )

    if not sample_dir.is_dir():
        raise NotADirectoryError(
            f"--sample_dir is not a directory: "
            f"{sample_dir}"
        )

    rgba_h5_path = (
        sample_dir
        / DATA_HDF5_NAME
    )

    event_h5_path = (
        sample_dir
        / EVENT_HDF5_RELATIVE_PATH
    )

    annotations_path = (
        sample_dir
        / ANNOTATIONS_NAME
    )

    required_paths = {
        "RGBA HDF5":
            rgba_h5_path,

        "event representation HDF5":
            event_h5_path,

        "annotations":
            annotations_path,
    }

    missing_items = [
        f"  {name}: {path}"
        for name, path
        in required_paths.items()
        if not path.is_file()
    ]

    if missing_items:
        raise FileNotFoundError(
            "The sample directory is incomplete. "
            "The following required files are missing:\n"
            + "\n".join(
                missing_items
            )
        )

    return (
        rgba_h5_path,
        event_h5_path,
        annotations_path,
    )


def ensure_hwc(
    array: np.ndarray,
    name: str,
) -> np.ndarray:
    array = np.asarray(
        array
    )

    if array.ndim == 2:
        return array[..., None]

    if array.ndim == 3:
        return array

    raise ValueError(
        f"{name} must have shape [H, W] "
        f"or [H, W, C], "
        f"but got {array.shape}"
    )


# ============================================================
# Color palette
# ============================================================


def make_palette(
    number_of_colors: int,
) -> list[
    tuple[int, int, int]
]:
    """
    Generate one distinct RGB color for each displayed trajectory.
    """

    colors: list[
        tuple[int, int, int]
    ] = []

    for color_index in range(
        number_of_colors
    ):
        hue = (
            color_index
            / max(
                number_of_colors,
                1,
            )
            + 0.01
        ) % 1.0

        red, green, blue = (
            colorsys.hsv_to_rgb(
                hue,
                0.85,
                1.0,
            )
        )

        colors.append(
            (
                int(
                    round(
                        red * 255
                    )
                ),
                int(
                    round(
                        green * 255
                    )
                ),
                int(
                    round(
                        blue * 255
                    )
                ),
            )
        )

    return colors


# ============================================================
# RGBA HDF5 reader
# ============================================================


class HDF5RGBAReader:
    """
    Read the RGBA modality from data.hdf5.
    """

    def __init__(
        self,
        hdf5_path: Path,
    ):
        self.hdf5_path = (
            hdf5_path
        )

        self.h5 = h5py.File(
            hdf5_path,
            "r",
        )

        if "raw" not in self.h5:
            self.close()

            raise RuntimeError(
                f"Missing /raw group in "
                f"{hdf5_path}"
            )

        rgba_group: (
            h5py.Group | None
        ) = None

        for (
            encoded_name,
            node,
        ) in self.h5[
            "raw"
        ].items():

            if not isinstance(
                node,
                h5py.Group,
            ):
                continue

            modality = (
                decode_hdf5_string(
                    node.attrs.get(
                        "modality",
                        unquote(
                            encoded_name
                        ),
                    )
                )
            )

            if modality == "rgba":
                rgba_group = node
                break

        if rgba_group is None:
            self.close()

            raise RuntimeError(
                "Could not find the rgba "
                f"modality in {hdf5_path}"
            )

        if "data" not in rgba_group:
            self.close()

            raise RuntimeError(
                "The rgba group does not "
                "contain a data dataset."
            )

        self.data = (
            rgba_group[
                "data"
            ]
        )

        if (
            "frame_indices"
            in rgba_group
        ):
            frame_indices = (
                np.asarray(
                    rgba_group[
                        "frame_indices"
                    ][:],
                    dtype=np.int64,
                )
            )

        else:
            frame_indices = (
                np.arange(
                    self.data.shape[
                        0
                    ],
                    dtype=np.int64,
                )
            )

        if (
            len(frame_indices)
            != self.data.shape[0]
        ):
            self.close()

            raise RuntimeError(
                "RGBA data and "
                "frame_indices have "
                "different lengths."
            )

        self.frame_to_row: (
            dict[int, int]
        ) = {}

        for (
            row_index,
            frame_index_value,
        ) in enumerate(
            frame_indices
        ):
            frame_index = int(
                frame_index_value
            )

            if frame_index < 0:
                continue

            if (
                frame_index
                in self.frame_to_row
            ):
                self.close()

                raise RuntimeError(
                    "Duplicate RGBA frame "
                    f"index: {frame_index}"
                )

            self.frame_to_row[
                frame_index
            ] = row_index

    def close(
        self,
    ) -> None:
        try:
            self.h5.close()

        except Exception:
            pass

    def available_indices(
        self,
    ) -> set[int]:
        return set(
            self.frame_to_row
        )

    def read_frame(
        self,
        frame_index: int,
    ) -> np.ndarray:
        if (
            frame_index
            not in self.frame_to_row
        ):
            raise KeyError(
                f"RGBA frame {frame_index} "
                "is missing from "
                f"{self.hdf5_path}"
            )

        row_index = (
            self.frame_to_row[
                frame_index
            ]
        )

        frame = ensure_hwc(
            np.asarray(
                self.data[
                    row_index
                ]
            ),
            "rgba",
        )

        if frame.shape[-1] == 1:
            frame = np.repeat(
                frame,
                3,
                axis=-1,
            )

        elif frame.shape[-1] >= 3:
            frame = frame[
                ...,
                :3,
            ]

        else:
            raise ValueError(
                "Unsupported RGBA "
                f"frame shape: "
                f"{frame.shape}"
            )

        if (
            frame.dtype
            != np.uint8
        ):
            if np.issubdtype(
                frame.dtype,
                np.floating,
            ):
                maximum = float(
                    np.nanmax(
                        frame
                    )
                )

                if maximum <= 1.0:
                    frame = (
                        np.round(
                            np.clip(
                                frame,
                                0.0,
                                1.0,
                            )
                            * 255.0
                        )
                        .astype(
                            np.uint8
                        )
                    )

                else:
                    frame = (
                        np.clip(
                            frame,
                            0.0,
                            255.0,
                        )
                        .astype(
                            np.uint8
                        )
                    )

            else:
                frame = (
                    np.clip(
                        frame,
                        0,
                        255,
                    )
                    .astype(
                        np.uint8
                    )
                )

        return frame


# ============================================================
# Event representation HDF5 reader
# ============================================================


class EventRepresentationReader:
    """
    Read EventKubric representations.

    Expected dataset:
        representations

    Expected layout:
        [T, C, H, W]
    """

    def __init__(
        self,
        hdf5_path: Path,
    ):
        self.hdf5_path = (
            hdf5_path
        )

        self.h5 = h5py.File(
            hdf5_path,
            "r",
        )

        if (
            "representations"
            not in self.h5
        ):
            available = list(
                self.h5.keys()
            )

            self.close()

            raise RuntimeError(
                "The event HDF5 file "
                "does not contain "
                "'representations'.\n"
                f"File: {hdf5_path}\n"
                f"Available entries: "
                f"{available}"
            )

        self.data = self.h5[
            "representations"
        ]

        if self.data.ndim != 4:
            shape = (
                self.data.shape
            )

            self.close()

            raise ValueError(
                "Event representations "
                "must have shape "
                "[T, C, H, W], "
                f"but got {shape}"
            )

    def close(
        self,
    ) -> None:
        try:
            self.h5.close()

        except Exception:
            pass

    def __len__(
        self,
    ) -> int:
        return int(
            self.data.shape[0]
        )

    def read_representation(
        self,
        local_index: int,
    ) -> np.ndarray:

        if not (
            0
            <= local_index
            < len(self)
        ):
            raise IndexError(
                "Event representation "
                f"index {local_index} "
                "is outside "
                f"[0, {len(self) - 1}]"
            )

        representation = (
            np.asarray(
                self.data[
                    local_index
                ],
                dtype=np.float32,
            )
        )

        if (
            representation.ndim
            != 3
        ):
            raise ValueError(
                "One event representation "
                "must have shape "
                "[C, H, W], got "
                f"{representation.shape}"
            )

        return representation

    def read_attributes(
        self,
    ) -> dict[str, Any]:

        attributes: (
            dict[str, Any]
        ) = {}

        for (
            key,
            value,
        ) in self.h5.attrs.items():

            if isinstance(
                value,
                bytes,
            ):
                value = (
                    value.decode(
                        "utf-8"
                    )
                )

            elif isinstance(
                value,
                np.generic,
            ):
                value = (
                    value.item()
                )

            attributes[
                str(key)
            ] = value

        return attributes


# ============================================================
# Annotation loading
# ============================================================


def load_annotations(
    annotations_path: Path,
) -> dict[
    str,
    np.ndarray,
]:
    """
    Load target_points, occluded and frame_indices.

    Stored query_points are intentionally not used because this
    visualization reconstructs queries using the same strategy as
    the training loader.
    """

    loaded = np.load(
        annotations_path,
        allow_pickle=True,
    )

    if (
        isinstance(
            loaded,
            np.ndarray,
        )
        and loaded.dtype
        == object
    ):
        loaded = (
            loaded.item()
        )

    if not isinstance(
        loaded,
        dict,
    ):
        raise TypeError(
            "annotations.npy must "
            "contain a dictionary."
        )

    required_keys = (
        "target_points",
        "occluded",
    )

    missing_keys = [
        key
        for key
        in required_keys
        if key not in loaded
    ]

    if missing_keys:
        raise KeyError(
            "annotations.npy is "
            "missing keys: "
            + ", ".join(
                missing_keys
            )
        )

    target_points = np.asarray(
        loaded[
            "target_points"
        ],
        dtype=np.float32,
    )

    occluded = np.asarray(
        loaded[
            "occluded"
        ],
        dtype=bool,
    )

    if (
        target_points.ndim
        != 3
        or target_points.shape[
            -1
        ] != 2
    ):
        raise ValueError(
            "target_points must have "
            "shape [N, T, 2], "
            f"got {target_points.shape}"
        )

    if (
        occluded.shape
        != target_points.shape[
            :2
        ]
    ):
        raise ValueError(
            "occluded must have "
            "shape [N, T], "
            f"got {occluded.shape}"
        )

    if (
        "frame_indices"
        in loaded
    ):
        frame_indices = (
            np.asarray(
                loaded[
                    "frame_indices"
                ],
                dtype=np.int64,
            )
        )

        if (
            frame_indices.ndim
            != 1
            or len(
                frame_indices
            )
            != target_points.shape[
                1
            ]
        ):
            raise ValueError(
                "frame_indices must "
                "have shape [T]."
            )

    else:
        frame_indices = (
            np.arange(
                target_points.shape[
                    1
                ],
                dtype=np.int64,
            )
        )

    return {
        "target_points":
            target_points,

        "occluded":
            occluded,

        "frame_indices":
            frame_indices,
    }


# ============================================================
# Temporal alignment
# ============================================================


def build_event_alignment(
    annotation_frame_indices: np.ndarray,
    number_of_annotation_frames: int,
    number_of_event_representations: int,
    event_index_offset: int = 0,
) -> list[
    tuple[int, int, int]
]:
    """
    Build tuples:

        (
            event_representation_index,
            annotation_time_index,
            original_rgba_frame_index,
        )

    Preferred EventKubric mapping:

        event[0]  -> source frame 12
        event[1]  -> source frame 15
        event[2]  -> source frame 18
        ...
        event[23] -> source frame 81
    """

    annotation_frame_indices = (
        np.asarray(
            annotation_frame_indices,
            dtype=np.int64,
        )
    )

    if (
        annotation_frame_indices.shape
        != (
            number_of_annotation_frames,
        )
    ):
        raise ValueError(
            "annotation_frame_indices "
            "must have shape "
            f"[{number_of_annotation_frames}], "
            f"got "
            f"{annotation_frame_indices.shape}"
        )

    source_frame_to_annotation_time: (
        dict[int, int]
    ) = {}

    for (
        annotation_time,
        source_frame_value,
    ) in enumerate(
        annotation_frame_indices
    ):
        source_frame = int(
            source_frame_value
        )

        if (
            source_frame
            in source_frame_to_annotation_time
        ):
            raise ValueError(
                "annotations.npy "
                "contains duplicate "
                "frame_indices: "
                f"{source_frame}"
            )

        source_frame_to_annotation_time[
            source_frame
        ] = annotation_time

    alignment: list[
        tuple[int, int, int]
    ] = []

    # --------------------------------------------------------
    # Preferred EventKubric mapping
    # --------------------------------------------------------

    if (
        number_of_event_representations
        == len(
            EVENT_KUBRIC_EVENT_FRAME_INDICES
        )
    ):
        missing_source_frames = [
            int(
                source_frame
            )
            for source_frame
            in EVENT_KUBRIC_EVENT_FRAME_INDICES
            if int(
                source_frame
            )
            not in source_frame_to_annotation_time
        ]

        if not missing_source_frames:

            for (
                base_event_index,
                source_frame_value,
            ) in enumerate(
                EVENT_KUBRIC_EVENT_FRAME_INDICES
            ):
                event_index = (
                    base_event_index
                    + event_index_offset
                )

                if not (
                    0
                    <= event_index
                    < number_of_event_representations
                ):
                    raise ValueError(
                        "--event_index_offset "
                        "produces an event index "
                        "outside "
                        f"[0, "
                        f"{number_of_event_representations - 1}"
                        f"]: {event_index}"
                    )

                source_frame = int(
                    source_frame_value
                )

                annotation_time = (
                    source_frame_to_annotation_time[
                        source_frame
                    ]
                )

                alignment.append(
                    (
                        event_index,
                        annotation_time,
                        source_frame,
                    )
                )

            return alignment

    # --------------------------------------------------------
    # Generic fallback:
    # one event representation per annotation frame
    # --------------------------------------------------------

    if (
        number_of_event_representations
        == number_of_annotation_frames
    ):
        for (
            annotation_time,
            source_frame_value,
        ) in enumerate(
            annotation_frame_indices
        ):
            event_index = (
                annotation_time
                + event_index_offset
            )

            if not (
                0
                <= event_index
                < number_of_event_representations
            ):
                raise ValueError(
                    "--event_index_offset "
                    "produces an event index "
                    "outside "
                    f"[0, "
                    f"{number_of_event_representations - 1}"
                    f"]: {event_index}"
                )

            alignment.append(
                (
                    event_index,
                    annotation_time,
                    int(
                        source_frame_value
                    ),
                )
            )

        return alignment

    raise ValueError(
        "Unable to align annotations "
        "and event representations.\n"
        f"Annotation frames: "
        f"{number_of_annotation_frames}\n"
        f"Event representations: "
        f"{number_of_event_representations}\n"
        "Expected either:\n"
        "  1. 24 EventKubric representations "
        "aligned to source frames "
        "12,15,...,81, or\n"
        "  2. one event representation "
        "per annotation frame.\n"
        "Annotation frame_indices "
        "begin with: "
        f"{annotation_frame_indices[:10].tolist()}"
    )


# ============================================================
# Training-style trajectory selection
# ============================================================


def choose_track_indices(
    visibility: np.ndarray,
    number_to_select: int,
    seed: int,
    deterministic: bool = True,
) -> np.ndarray:
    """
    Select trajectories following the same logic as the training loader.

    visibility:
        [N, T]

    A trajectory belongs to visible_pts_inds if it is visible at least once
    in the aligned event sequence.

    The returned array always has exactly number_to_select entries.

    Duplicate indices are possible if there are not enough trajectories.
    """

    visibility = np.asarray(
        visibility,
        dtype=bool,
    )

    if visibility.ndim != 2:
        raise ValueError(
            "visibility must have "
            "shape [N, T], "
            f"got {visibility.shape}"
        )

    if number_to_select < 1:
        raise ValueError(
            "number_to_select must "
            "be at least 1."
        )

    number_of_tracks = int(
        visibility.shape[0]
    )

    if number_of_tracks < 1:
        raise RuntimeError(
            "The sequence does not "
            "contain any trajectories."
        )

    # --------------------------------------------------------
    # Equivalent conceptual role to visible_pts_inds:
    # tracks that are visible at least once.
    # --------------------------------------------------------

    visible_pts_inds = (
        np.flatnonzero(
            np.any(
                visibility,
                axis=1,
            )
        )
        .astype(
            np.int64
        )
    )

    all_inds = np.arange(
        number_of_tracks,
        dtype=np.int64,
    )

    visible_mask = np.zeros(
        number_of_tracks,
        dtype=bool,
    )

    visible_mask[
        visible_pts_inds
    ] = True

    invisible_pts_inds = (
        all_inds[
            ~visible_mask
        ]
    )

    generator = (
        np.random.default_rng(
            seed
        )
    )

    # ========================================================
    # Enough visible trajectories
    # ========================================================

    if (
        len(
            visible_pts_inds
        )
        >= number_to_select
    ):

        if deterministic:
            selected = (
                visible_pts_inds[
                    :number_to_select
                ]
            )

        else:
            permutation = (
                generator.permutation(
                    len(
                        visible_pts_inds
                    )
                )
            )

            selected = (
                visible_pts_inds[
                    permutation[
                        :number_to_select
                    ]
                ]
            )

    # ========================================================
    # Not enough visible trajectories
    # ========================================================

    else:
        number_visible = len(
            visible_pts_inds
        )

        number_needed = (
            number_to_select
            - number_visible
        )

        # ----------------------------------------------------
        # Fill using invisible trajectories
        # ----------------------------------------------------

        if (
            len(
                invisible_pts_inds
            )
            > 0
        ):

            if deterministic:

                if (
                    len(
                        invisible_pts_inds
                    )
                    >= number_needed
                ):
                    fill = (
                        invisible_pts_inds[
                            :number_needed
                        ]
                    )

                else:
                    repeat_count = (
                        number_needed
                        + len(
                            invisible_pts_inds
                        )
                        - 1
                    ) // len(
                        invisible_pts_inds
                    )

                    fill = (
                        np.tile(
                            invisible_pts_inds,
                            repeat_count,
                        )[
                            :number_needed
                        ]
                    )

            else:

                if (
                    len(
                        invisible_pts_inds
                    )
                    >= number_needed
                ):
                    permutation = (
                        generator.permutation(
                            len(
                                invisible_pts_inds
                            )
                        )
                    )

                    fill = (
                        invisible_pts_inds[
                            permutation[
                                :number_needed
                            ]
                        ]
                    )

                else:
                    random_positions = (
                        generator.integers(
                            low=0,
                            high=len(
                                invisible_pts_inds
                            ),
                            size=number_needed,
                        )
                    )

                    fill = (
                        invisible_pts_inds[
                            random_positions
                        ]
                    )

        # ----------------------------------------------------
        # No invisible trajectories:
        # repeat visible trajectories
        # ----------------------------------------------------

        elif (
            len(
                visible_pts_inds
            )
            > 0
        ):

            if deterministic:
                repeat_count = (
                    number_needed
                    + len(
                        visible_pts_inds
                    )
                    - 1
                ) // len(
                    visible_pts_inds
                )

                fill = (
                    np.tile(
                        visible_pts_inds,
                        repeat_count,
                    )[
                        :number_needed
                    ]
                )

            else:
                random_positions = (
                    generator.integers(
                        low=0,
                        high=len(
                            visible_pts_inds
                        ),
                        size=number_needed,
                    )
                )

                fill = (
                    visible_pts_inds[
                        random_positions
                    ]
                )

        else:
            raise RuntimeError(
                "The sequence does not "
                "contain any usable "
                "trajectories."
            )

        selected = np.concatenate(
            (
                visible_pts_inds,
                fill,
            ),
            axis=0,
        )

        if not deterministic:
            selected = selected[
                generator.permutation(
                    len(
                        selected
                    )
                )
            ]

    selected = np.asarray(
        selected,
        dtype=np.int64,
    )

    if (
        len(
            selected
        )
        != number_to_select
    ):
        raise RuntimeError(
            "Internal trajectory "
            "selection error: "
            f"expected "
            f"{number_to_select}, "
            f"got {len(selected)}"
        )

    return selected


# ============================================================
# Training-style query construction
# ============================================================


def build_query_times(
    visibility: np.ndarray,
) -> np.ndarray:
    """
    Match:

        _, first_positive_inds =
            torch.max(visibles.int(), dim=0)

    Our visibility layout is [N, T], therefore time is axis=1.

    np.argmax returns 0 for an all-zero sequence, which matches
    torch.max() for an all-zero visibility vector.
    """

    visibility = np.asarray(
        visibility,
        dtype=bool,
    )

    if visibility.ndim != 2:
        raise ValueError(
            "visibility must have "
            "shape [N, T], "
            f"got {visibility.shape}"
        )

    first_positive_indices = (
        np.argmax(
            visibility.astype(
                np.uint8
            ),
            axis=1,
        )
    )

    return (
        first_positive_indices
        .astype(
            np.int64
        )
    )


# ============================================================
# Event visualization
# ============================================================


def event_representation_to_rgb(
    representation: np.ndarray,
    mode: str,
    percentile: float,
) -> np.ndarray:
    """
    Convert [C, H, W] event representation into RGB.
    """

    event_sum = np.sum(
        representation,
        axis=0,
        dtype=np.float32,
    )

    finite_mask = (
        np.isfinite(
            event_sum
        )
    )

    if not np.any(
        finite_mask
    ):
        return np.zeros(
            event_sum.shape
            + (3,),
            dtype=np.uint8,
        )

    # ========================================================
    # Grayscale visualization
    # ========================================================

    if mode == "sum_gray":

        finite_values = (
            event_sum[
                finite_mask
            ]
        )

        lower = float(
            np.percentile(
                finite_values,
                100.0
                - percentile,
            )
        )

        upper = float(
            np.percentile(
                finite_values,
                percentile,
            )
        )

        if upper <= lower:
            lower = float(
                np.min(
                    finite_values
                )
            )

            upper = float(
                np.max(
                    finite_values
                )
            )

        if upper <= lower:
            gray = np.zeros(
                event_sum.shape,
                dtype=np.uint8,
            )

        else:
            gray_float = (
                event_sum
                - lower
            ) / (
                upper
                - lower
            )

            gray_float = np.clip(
                gray_float,
                0.0,
                1.0,
            )

            gray_float[
                ~finite_mask
            ] = 0.0

            gray = (
                np.round(
                    gray_float
                    * 255.0
                )
                .astype(
                    np.uint8
                )
            )

        return np.repeat(
            gray[
                ...,
                None,
            ],
            3,
            axis=-1,
        )

    # ========================================================
    # Signed visualization
    #
    # positive -> red
    # negative -> blue
    # ========================================================

    if mode == "signed":

        magnitude = np.abs(
            event_sum[
                finite_mask
            ]
        )

        scale = float(
            np.percentile(
                magnitude,
                percentile,
            )
        )

        if scale <= 0:
            scale = float(
                np.max(
                    magnitude
                )
            )

        if scale <= 0:
            return np.zeros(
                event_sum.shape
                + (3,),
                dtype=np.uint8,
            )

        positive = np.clip(
            event_sum
            / scale,
            0.0,
            1.0,
        )

        negative = np.clip(
            -event_sum
            / scale,
            0.0,
            1.0,
        )

        event_rgb = np.zeros(
            event_sum.shape
            + (3,),
            dtype=np.uint8,
        )

        event_rgb[
            ...,
            0,
        ] = (
            np.round(
                positive
                * 255.0
            )
            .astype(
                np.uint8
            )
        )

        event_rgb[
            ...,
            2,
        ] = (
            np.round(
                negative
                * 255.0
            )
            .astype(
                np.uint8
            )
        )

        event_rgb[
            ~finite_mask
        ] = 0

        return event_rgb

    raise ValueError(
        "Unsupported event "
        f"visualization mode: "
        f"{mode}"
    )


# ============================================================
# Image drawing helpers
# ============================================================


def resize_rgb(
    cv2,
    image_rgb: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:

    if (
        image_rgb.shape[:2]
        == (
            target_height,
            target_width,
        )
    ):
        return image_rgb

    return cv2.resize(
        image_rgb,
        (
            target_width,
            target_height,
        ),
        interpolation=(
            cv2.INTER_NEAREST
        ),
    )


def draw_text(
    cv2,
    image_bgr: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.55,
) -> None:

    # White outline
    cv2.putText(
        image_bgr,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (
            255,
            255,
            255,
        ),
        3,
        cv2.LINE_AA,
    )

    # Black center
    cv2.putText(
        image_bgr,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (
            0,
            0,
            0,
        ),
        1,
        cv2.LINE_AA,
    )


# ============================================================
# Track visualization
# ============================================================


def draw_tracks(
    cv2,
    image_rgb: np.ndarray,
    panel_name: str,

    current_time_index: int,

    event_frame_index: int,
    annotation_frame_index: int,
    original_frame_index: int,

    trajectories: np.ndarray,
    visibility: np.ndarray,
    query_times: np.ndarray,

    selected_track_indices: np.ndarray,

    colors_rgb: list[
        tuple[int, int, int]
    ],

    point_radius: int,
    cross_size: int,
    trajectory_thickness: int,
) -> np.ndarray:
    """
    Draw query points and historical trajectories.

    trajectories:
        [K, T, 2]

    visibility:
        [K, T]

    query_times:
        [K]

    current_time_index:
        Local event-aligned time:
            0, 1, ..., T-1

    Drawing:
        square -> query point
        line   -> trajectory from query time to current time
        circle -> current visible position
        X      -> current occluded position
    """

    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR,
    )

    height, width = (
        image_bgr.shape[:2]
    )

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    draw_text(
        cv2,
        image_bgr,
        panel_name,
        (
            10,
            24,
        ),
    )

    draw_text(
        cv2,
        image_bgr,
        (
            f"t={current_time_index}  "
            f"event={event_frame_index}  "
            f"annotation={annotation_frame_index}  "
            f"source={original_frame_index}"
        ),
        (
            10,
            48,
        ),
        scale=0.40,
    )

    number_of_selected_tracks = (
        int(
            trajectories.shape[
                0
            ]
        )
    )

    # ========================================================
    # Draw each selected trajectory
    # ========================================================

    for visual_track_index in range(
        number_of_selected_tracks
    ):

        color_rgb = (
            colors_rgb[
                visual_track_index
            ]
        )

        color_bgr = (
            color_rgb[2],
            color_rgb[1],
            color_rgb[0],
        )

        query_time = int(
            query_times[
                visual_track_index
            ]
        )

        # Before query time, this trajectory does not exist
        # from the model-query perspective.
        if (
            current_time_index
            < query_time
        ):
            continue

        trajectory = (
            trajectories[
                visual_track_index
            ]
        )

        # ====================================================
        # Draw historical trajectory:
        #
        # query_time -> current_time_index
        # ====================================================

        previous_point: (
            tuple[int, int]
            | None
        ) = None

        for time_index in range(
            query_time,
            current_time_index
            + 1,
        ):

            x = float(
                trajectory[
                    time_index,
                    0,
                ]
            )

            y = float(
                trajectory[
                    time_index,
                    1,
                ]
            )

            valid_position = (
                np.isfinite(
                    x
                )
                and np.isfinite(
                    y
                )
                and 0
                <= x
                < width
                and 0
                <= y
                < height
            )

            if not valid_position:
                previous_point = (
                    None
                )
                continue

            point = (
                int(
                    round(
                        x
                    )
                ),
                int(
                    round(
                        y
                    )
                ),
            )

            if (
                previous_point
                is not None
            ):
                cv2.line(
                    image_bgr,
                    previous_point,
                    point,
                    color_bgr,
                    trajectory_thickness,
                    cv2.LINE_AA,
                )

            previous_point = point

        # ====================================================
        # Draw query point
        # ====================================================

        query_x = float(
            trajectory[
                query_time,
                0,
            ]
        )

        query_y = float(
            trajectory[
                query_time,
                1,
            ]
        )

        query_is_valid = (
            np.isfinite(
                query_x
            )
            and np.isfinite(
                query_y
            )
            and 0
            <= query_x
            < width
            and 0
            <= query_y
            < height
        )

        if query_is_valid:

            query_x_int = int(
                round(
                    query_x
                )
            )

            query_y_int = int(
                round(
                    query_y
                )
            )

            # Query point:
            # colored square
            cv2.rectangle(
                image_bgr,
                (
                    query_x_int
                    - 5,
                    query_y_int
                    - 5,
                ),
                (
                    query_x_int
                    + 5,
                    query_y_int
                    + 5,
                ),
                color_bgr,
                2,
                cv2.LINE_AA,
            )

        # ====================================================
        # Draw current position
        # ====================================================

        current_x = float(
            trajectory[
                current_time_index,
                0,
            ]
        )

        current_y = float(
            trajectory[
                current_time_index,
                1,
            ]
        )

        current_is_valid = (
            np.isfinite(
                current_x
            )
            and np.isfinite(
                current_y
            )
            and 0
            <= current_x
            < width
            and 0
            <= current_y
            < height
        )

        if not current_is_valid:
            continue

        current_x_int = int(
            round(
                current_x
            )
        )

        current_y_int = int(
            round(
                current_y
            )
        )

        currently_visible = bool(
            visibility[
                visual_track_index,
                current_time_index,
            ]
        )

        # ----------------------------------------------------
        # Occluded point -> X
        # ----------------------------------------------------

        if not currently_visible:

            cv2.line(
                image_bgr,
                (
                    current_x_int
                    - cross_size,
                    current_y_int
                    - cross_size,
                ),
                (
                    current_x_int
                    + cross_size,
                    current_y_int
                    + cross_size,
                ),
                color_bgr,
                1,
                cv2.LINE_AA,
            )

            cv2.line(
                image_bgr,
                (
                    current_x_int
                    - cross_size,
                    current_y_int
                    + cross_size,
                ),
                (
                    current_x_int
                    + cross_size,
                    current_y_int
                    - cross_size,
                ),
                color_bgr,
                1,
                cv2.LINE_AA,
            )

        # ----------------------------------------------------
        # Visible point -> filled circle
        # ----------------------------------------------------

        else:

            cv2.circle(
                image_bgr,
                (
                    current_x_int,
                    current_y_int,
                ),
                point_radius,
                color_bgr,
                thickness=-1,
                lineType=(
                    cv2.LINE_AA
                ),
            )

            # white outer edge
            cv2.circle(
                image_bgr,
                (
                    current_x_int,
                    current_y_int,
                ),
                point_radius
                + 1,
                (
                    255,
                    255,
                    255,
                ),
                thickness=1,
                lineType=(
                    cv2.LINE_AA
                ),
            )

    return cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )


# ============================================================
# Compose RGBA / event visualization
# ============================================================


def compose_frame(
    cv2,

    rgba_rgb: np.ndarray,
    event_rgb: np.ndarray,

    view_mode: str,
    event_alpha: float,

    current_time_index: int,

    event_frame_index: int,
    annotation_frame_index: int,
    original_frame_index: int,

    trajectories: np.ndarray,
    visibility: np.ndarray,
    query_times: np.ndarray,

    selected_track_indices: np.ndarray,

    colors_rgb: list[
        tuple[int, int, int]
    ],

    point_radius: int,
    cross_size: int,
    trajectory_thickness: int,
) -> np.ndarray:

    height, width = (
        rgba_rgb.shape[:2]
    )

    event_rgb = resize_rgb(
        cv2,
        event_rgb,
        width,
        height,
    )

    common_arguments = {
        "cv2":
            cv2,

        "current_time_index":
            current_time_index,

        "event_frame_index":
            event_frame_index,

        "annotation_frame_index":
            annotation_frame_index,

        "original_frame_index":
            original_frame_index,

        "trajectories":
            trajectories,

        "visibility":
            visibility,

        "query_times":
            query_times,

        "selected_track_indices":
            selected_track_indices,

        "colors_rgb":
            colors_rgb,

        "point_radius":
            point_radius,

        "cross_size":
            cross_size,

        "trajectory_thickness":
            trajectory_thickness,
    }

    # ========================================================
    # RGBA only
    # ========================================================

    if view_mode == "rgba":

        return draw_tracks(
            image_rgb=rgba_rgb,
            panel_name="RGBA",
            **common_arguments,
        )

    # ========================================================
    # Event only
    # ========================================================

    if view_mode == "event":

        return draw_tracks(
            image_rgb=event_rgb,
            panel_name="EVENT",
            **common_arguments,
        )

    # ========================================================
    # Overlay
    # ========================================================

    if view_mode == "overlay":

        blended = cv2.addWeighted(
            rgba_rgb,
            1.0
            - event_alpha,

            event_rgb,
            event_alpha,

            0.0,
        )

        return draw_tracks(
            image_rgb=blended,
            panel_name="RGBA + EVENT",
            **common_arguments,
        )

    # ========================================================
    # Side by side
    # ========================================================

    if (
        view_mode
        == "side_by_side"
    ):

        rgba_panel = draw_tracks(
            image_rgb=rgba_rgb,
            panel_name="RGBA",
            **common_arguments,
        )

        event_panel = draw_tracks(
            image_rgb=event_rgb,
            panel_name="EVENT",
            **common_arguments,
        )

        return np.concatenate(
            (
                rgba_panel,
                event_panel,
            ),
            axis=1,
        )

    raise ValueError(
        "Unsupported view mode: "
        f"{view_mode}"
    )


# ============================================================
# Saving
# ============================================================


def save_png(
    rgb_image: np.ndarray,
    output_path: Path,
) -> None:

    try:
        from PIL import Image

    except Exception as exc:
        raise ImportError(
            "Pillow is required "
            "to save PNG files."
        ) from exc

    Image.fromarray(
        rgb_image,
        mode="RGB",
    ).save(
        output_path
    )


def save_gif(
    frame_paths: list[Path],
    output_path: Path,
    fps: int,
) -> None:

    try:
        import imageio.v2 as imageio

    except Exception as exc:
        raise ImportError(
            "imageio is required "
            "when --save_gif is used."
        ) from exc

    frames = [
        imageio.imread(
            path
        )
        for path
        in frame_paths
    ]

    imageio.mimsave(
        output_path,
        frames,
        duration=(
            1.0
            / fps
        ),
        loop=0,
    )


# ============================================================
# Arguments
# ============================================================


def parse_args() -> (
    argparse.Namespace
):

    parser = (
        argparse.ArgumentParser(
            description=(
                "Visualize EventKubric "
                "point trajectories on "
                "RGBA and event data."
            )
        )
    )

    parser.add_argument(
        "--sample_dir",
        type=Path,
        required=True,
        help=(
            "Directory containing "
            "data.hdf5, "
            "annotations.npy, and "
            "event_representations/"
            "event_stack_v1.h5."
        ),
    )

    parser.add_argument(
        "--view_mode",
        choices=(
            "rgba",
            "event",
            "side_by_side",
            "overlay",
        ),
        default=(
            "side_by_side"
        ),
    )

    parser.add_argument(
        "--event_vis_mode",
        choices=(
            "sum_gray",
            "signed",
        ),
        default="sum_gray",
    )

    parser.add_argument(
        "--event_percentile",
        type=float,
        default=99.0,
    )

    parser.add_argument(
        "--event_alpha",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--event_index_offset",
        type=int,
        default=0,
    )

    # --------------------------------------------------------
    # Fixed number of displayed trajectories
    # --------------------------------------------------------

    parser.add_argument(
        "--num_tracks",
        "--max_tracks",
        dest="num_tracks",
        type=int,
        default=64,
        help=(
            "Fixed number of trajectories "
            "to visualize. "
            "Default: 64."
        ),
    )

    # By default the point selection is deterministic,
    # matching deterministic_points=True.
    parser.add_argument(
        "--random_points",
        action="store_true",
        help=(
            "Randomly select trajectories. "
            "Without this flag, "
            "trajectory selection is deterministic."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--point_radius",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--cross_size",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--trajectory_thickness",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--show_opencv",
        action="store_true",
        help=(
            "Show an interactive window. "
            "Space pauses/resumes, n advances one frame "
            "while paused, s saves the displayed frame, "
            "and q/Esc stops."
        ),
    )

    parser.add_argument(
        "--save_gif",
        action="store_true",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=2,
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================


def main() -> int:

    args = parse_args()

    # ========================================================
    # Validation
    # ========================================================

    if not (
        50.0
        < args.event_percentile
        <= 100.0
    ):
        raise ValueError(
            "--event_percentile "
            "must be in (50, 100]."
        )

    if not (
        0.0
        <= args.event_alpha
        <= 1.0
    ):
        raise ValueError(
            "--event_alpha must "
            "be in [0, 1]."
        )

    if args.num_tracks < 1:
        raise ValueError(
            "--num_tracks must "
            "be at least 1."
        )

    if args.point_radius < 1:
        raise ValueError(
            "--point_radius must "
            "be at least 1."
        )

    if args.cross_size < 1:
        raise ValueError(
            "--cross_size must "
            "be at least 1."
        )

    if (
        args.trajectory_thickness
        < 1
    ):
        raise ValueError(
            "--trajectory_thickness "
            "must be at least 1."
        )

    if args.fps < 1:
        raise ValueError(
            "--fps must "
            "be at least 1."
        )

    # ========================================================
    # Resolve sample files
    # ========================================================

    (
        rgba_h5_path,
        event_h5_path,
        annotations_path,
    ) = resolve_sample_paths(
        args.sample_dir
    )

    sample_dir = (
        args.sample_dir
        .expanduser()
        .resolve()
    )

    output_dir = (
        sample_dir
        / DEFAULT_OUTPUT_DIRECTORY_NAME
    )

    frames_dir = (
        output_dir
        / "frames"
    )

    frames_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Load OpenCV
    # ========================================================

    cv2 = import_cv2()

    # ========================================================
    # Load annotations
    # ========================================================

    annotations = (
        load_annotations(
            annotations_path
        )
    )

    target_points = (
        annotations[
            "target_points"
        ]
    )

    occluded = (
        annotations[
            "occluded"
        ]
    )

    annotation_frame_indices = (
        annotations[
            "frame_indices"
        ]
    )

    number_of_tracks = int(
        target_points.shape[
            0
        ]
    )

    number_of_annotation_frames = (
        int(
            target_points.shape[
                1
            ]
        )
    )

    # ========================================================
    # Readers
    # ========================================================

    rgba_reader = (
        HDF5RGBAReader(
            rgba_h5_path
        )
    )

    event_reader = (
        EventRepresentationReader(
            event_h5_path
        )
    )

    rendered_frame_paths: (
        list[Path]
    ) = []

    try:

        # ====================================================
        # Temporal alignment
        # ====================================================

        alignment = (
            build_event_alignment(
                annotation_frame_indices=(
                    annotation_frame_indices
                ),

                number_of_annotation_frames=(
                    number_of_annotation_frames
                ),

                number_of_event_representations=(
                    len(
                        event_reader
                    )
                ),

                event_index_offset=(
                    args.event_index_offset
                ),
            )
        )

        # ====================================================
        # Check corresponding RGBA frames
        # ====================================================

        available_rgba_indices = (
            rgba_reader
            .available_indices()
        )

        missing_rgba_indices = [
            original_frame_index

            for (
                _event_index,
                _annotation_frame_index,
                original_frame_index,
            ) in alignment

            if (
                original_frame_index
                not in available_rgba_indices
            )
        ]

        if missing_rgba_indices:
            raise KeyError(
                "The following aligned "
                "source frames are missing "
                "from data.hdf5 RGBA:\n"
                f"{missing_rgba_indices}"
            )

        # ====================================================
        # Build event-aligned tracking timeline
        #
        # This is crucial.
        #
        # Example:
        #
        # local time:
        #   0  1  2 ... 23
        #
        # source frame:
        #   12 15 18 ... 81
        #
        # Query-time computation will happen in the local
        # event timeline rather than the original 96-frame
        # timeline.
        # ====================================================

        aligned_annotation_times = (
            np.asarray(
                [
                    annotation_frame_index

                    for (
                        _event_frame_index,
                        annotation_frame_index,
                        _original_frame_index,
                    ) in alignment
                ],
                dtype=np.int64,
            )
        )

        aligned_source_frames = (
            np.asarray(
                [
                    original_frame_index

                    for (
                        _event_frame_index,
                        _annotation_frame_index,
                        original_frame_index,
                    ) in alignment
                ],
                dtype=np.int64,
            )
        )

        aligned_target_points = (
            target_points[
                :,
                aligned_annotation_times,
                :,
            ]
        )

        aligned_occluded = (
            occluded[
                :,
                aligned_annotation_times,
            ]
        )

        aligned_visibility = (
            ~aligned_occluded
        )

        number_of_visible_tracks = (
            int(
                np.sum(
                    np.any(
                        aligned_visibility,
                        axis=1,
                    )
                )
            )
        )

        print(
            "\nAligned tracking data:"
        )

        print(
            "  trajectories: "
            f"{aligned_target_points.shape}"
        )

        print(
            "  visibility:   "
            f"{aligned_visibility.shape}"
        )

        print(
            "  visible trajectories: "
            f"{number_of_visible_tracks}"
        )

        # ====================================================
        # Select fixed number of trajectories
        #
        # Matches training-time selection strategy.
        # ====================================================

        selected_track_indices = (
            choose_track_indices(
                visibility=(
                    aligned_visibility
                ),

                number_to_select=(
                    args.num_tracks
                ),

                seed=(
                    args.seed
                ),

                deterministic=(
                    not args.random_points
                ),
            )
        )

        # Advanced indexing intentionally permits duplicate
        # source trajectories, matching the training loader.
        visualized_trajectories = (
            aligned_target_points[
                selected_track_indices
            ]
        )

        visualized_visibility = (
            aligned_visibility[
                selected_track_indices
            ]
        )

        # ====================================================
        # Training-style query construction
        # ====================================================

        query_times = (
            build_query_times(
                visualized_visibility
            )
        )

        # Query coordinates:
        # equivalent to
        #
        # query_coords = trajs[
        #     first_positive_inds,
        #     point_indices,
        #     :2,
        # ]
        #
        # after converting from [T, N, 2] convention to
        # our [N, T, 2] convention.
        # ====================================================

        visual_track_indices = (
            np.arange(
                len(
                    selected_track_indices
                ),
                dtype=np.int64,
            )
        )

        query_coordinates = (
            visualized_trajectories[
                visual_track_indices,
                query_times,
                :,
            ]
        )

        query_source_frames = (
            aligned_source_frames[
                query_times
            ]
        )

        # ====================================================
        # Colors
        # ====================================================

        colors_rgb = (
            make_palette(
                len(
                    selected_track_indices
                )
            )
        )

        # ====================================================
        # Selection summary
        # ====================================================

        print(
            "\nQuery selection:"
        )

        print(
            "  requested tracks: "
            f"{args.num_tracks}"
        )

        print(
            "  selected entries: "
            f"{len(selected_track_indices)}"
        )

        print(
            "  unique source tracks: "
            f"{len(np.unique(selected_track_indices))}"
        )

        print(
            "  deterministic: "
            f"{not args.random_points}"
        )

        print(
            "  local query times: "
            f"{query_times.tolist()}"
        )

        print(
            "  query source frames: "
            f"{query_source_frames.tolist()}"
        )

        # ====================================================
        # Summary JSON
        # ====================================================

        summary = {
            "sample_dir":
                str(
                    sample_dir
                ),

            "rgba_h5":
                str(
                    rgba_h5_path
                ),

            "event_h5":
                str(
                    event_h5_path
                ),

            "annotations":
                str(
                    annotations_path
                ),

            "output_dir":
                str(
                    output_dir
                ),

            "view_mode":
                args.view_mode,

            "event_vis_mode":
                args.event_vis_mode,

            "event_percentile":
                args.event_percentile,

            "event_alpha":
                args.event_alpha,

            "event_index_offset":
                args.event_index_offset,

            "number_of_tracks":
                number_of_tracks,

            "requested_visualized_tracks":
                args.num_tracks,

            "number_of_visualized_tracks":
                int(
                    len(
                        selected_track_indices
                    )
                ),

            "number_of_unique_visualized_tracks":
                int(
                    len(
                        np.unique(
                            selected_track_indices
                        )
                    )
                ),

            "number_of_visible_tracks":
                number_of_visible_tracks,

            "deterministic_points":
                not args.random_points,

            "number_of_annotation_frames":
                number_of_annotation_frames,

            "number_of_event_representations":
                len(
                    event_reader
                ),

            "number_of_rendered_frames":
                int(
                    len(
                        alignment
                    )
                ),

            "annotation_frame_indices":
                annotation_frame_indices.tolist(),

            "aligned_annotation_times":
                aligned_annotation_times.tolist(),

            "aligned_source_frames":
                aligned_source_frames.tolist(),

            "selected_track_indices":
                selected_track_indices.tolist(),

            "query_local_times":
                query_times.tolist(),

            "query_source_frames":
                query_source_frames.tolist(),

            "query_coordinates_xy":
                query_coordinates.tolist(),

            "event_alignment": [
                {
                    "event_index":
                        int(
                            event_index
                        ),

                    "annotation_time_index":
                        int(
                            annotation_frame_index
                        ),

                    "rgba_source_frame_index":
                        int(
                            original_frame_index
                        ),
                }

                for (
                    event_index,
                    annotation_frame_index,
                    original_frame_index,
                ) in alignment
            ],

            "event_h5_attributes":
                event_reader
                .read_attributes(),
        }

        summary_path = (
            output_dir
            / "visualization_summary.json"
        )

        with summary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                summary,
                file,
                indent=2,
                ensure_ascii=False,
            )

        # ====================================================
        # Console summary
        # ====================================================

        print(
            "\nResolved inputs:\n"
            f"  RGBA:        "
            f"{rgba_h5_path}\n"
            f"  Events:      "
            f"{event_h5_path}\n"
            f"  Annotations: "
            f"{annotations_path}\n"
            f"  Output:      "
            f"{output_dir}"
        )

        print(
            "\nTemporal alignment:\n"
            f"  Annotation frames: "
            f"{number_of_annotation_frames}\n"
            f"  Event representations: "
            f"{len(event_reader)}\n"
            f"  Rendered aligned frames: "
            f"{len(alignment)}\n"
            f"  First mapping: "
            f"event[{alignment[0][0]}] -> "
            f"annotation[{alignment[0][1]}] -> "
            f"RGBA[{alignment[0][2]}]\n"
            f"  Last mapping: "
            f"event[{alignment[-1][0]}] -> "
            f"annotation[{alignment[-1][1]}] -> "
            f"RGBA[{alignment[-1][2]}]"
        )

        # ====================================================
        # OpenCV window
        # ====================================================

        if args.show_opencv:

            cv2.namedWindow(
                "EventKubric Track Visualization",
                cv2.WINDOW_NORMAL,
            )

        delay_ms = max(
            1,
            int(
                round(
                    1000.0
                    / args.fps
                )
            ),
        )

        # ====================================================
        # Render every aligned frame
        # ====================================================

        paused = False

        for (
            output_frame_index,
            (
                event_frame_index,
                annotation_frame_index,
                original_frame_index,
            ),
        ) in enumerate(
            alignment
        ):

            # ------------------------------------------------
            # RGBA
            # ------------------------------------------------

            rgba_rgb = (
                rgba_reader
                .read_frame(
                    original_frame_index
                )
            )

            # ------------------------------------------------
            # Event representation
            # ------------------------------------------------

            event_representation = (
                event_reader
                .read_representation(
                    event_frame_index
                )
            )

            event_rgb = (
                event_representation_to_rgb(
                    representation=(
                        event_representation
                    ),

                    mode=(
                        args.event_vis_mode
                    ),

                    percentile=(
                        args.event_percentile
                    ),
                )
            )

            # ------------------------------------------------
            # Draw trajectories
            #
            # output_frame_index is the local event-aligned
            # time index:
            #
            #     0 ... 23
            #
            # and therefore matches query_times.
            # ------------------------------------------------

            rendered_rgb = (
                compose_frame(
                    cv2=(
                        cv2
                    ),

                    rgba_rgb=(
                        rgba_rgb
                    ),

                    event_rgb=(
                        event_rgb
                    ),

                    view_mode=(
                        args.view_mode
                    ),

                    event_alpha=(
                        args.event_alpha
                    ),

                    current_time_index=(
                        output_frame_index
                    ),

                    event_frame_index=(
                        event_frame_index
                    ),

                    annotation_frame_index=(
                        annotation_frame_index
                    ),

                    original_frame_index=(
                        original_frame_index
                    ),

                    trajectories=(
                        visualized_trajectories
                    ),

                    visibility=(
                        visualized_visibility
                    ),

                    query_times=(
                        query_times
                    ),

                    selected_track_indices=(
                        selected_track_indices
                    ),

                    colors_rgb=(
                        colors_rgb
                    ),

                    point_radius=(
                        args.point_radius
                    ),

                    cross_size=(
                        args.cross_size
                    ),

                    trajectory_thickness=(
                        args.trajectory_thickness
                    ),
                )
            )

            # ------------------------------------------------
            # Save PNG
            # ------------------------------------------------

            frame_output_path = (
                frames_dir
                / (
                    f"frame_"
                    f"{output_frame_index:05d}"
                    f"_source_"
                    f"{original_frame_index:05d}"
                    ".png"
                )
            )

            save_png(
                rendered_rgb,
                frame_output_path,
            )

            rendered_frame_paths.append(
                frame_output_path
            )

            # ------------------------------------------------
            # Interactive OpenCV display
            # ------------------------------------------------

            if args.show_opencv:

                display_bgr = (
                    cv2.cvtColor(
                        rendered_rgb,
                        cv2.COLOR_RGB2BGR,
                    )
                )

                cv2.imshow(
                    "EventKubric Track Visualization",
                    display_bgr,
                )

                while True:
                    key = (
                        cv2.waitKey(
                            0 if paused else delay_ms
                        )
                        & 0xFF
                    )

                    if key in (27, ord("q")):
                        print(
                            "Visualization stopped by user."
                        )
                        break

                    if key == ord("s"):
                        snapshot_path = (
                            output_dir
                            / (
                                f"snapshot_frame_"
                                f"{output_frame_index:05d}_source_"
                                f"{original_frame_index:05d}.png"
                            )
                        )
                        save_png(
                            rendered_rgb,
                            snapshot_path,
                        )
                        print(
                            f"Saved current frame to: {snapshot_path}"
                        )
                        continue

                    if key == ord(" "):
                        paused = not paused
                        if not paused:
                            break
                        continue

                    if paused and key == ord("n"):
                        break

                    if not paused:
                        break

                if key in (27, ord("q")):
                    break

        # ====================================================
        # Close display
        # ====================================================

        if args.show_opencv:
            cv2.destroyAllWindows()

        print(
            "\nSaved rendered frames to: "
            f"{frames_dir}"
        )

        # ====================================================
        # GIF
        # ====================================================

        if (
            args.save_gif
            and rendered_frame_paths
        ):

            gif_path = (
                output_dir
                / "visualization.gif"
            )

            save_gif(
                rendered_frame_paths,
                gif_path,
                args.fps,
            )

            print(
                "Saved GIF to: "
                f"{gif_path}"
            )

        print(
            "Saved summary to: "
            f"{summary_path}"
        )

    finally:

        rgba_reader.close()
        event_reader.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
