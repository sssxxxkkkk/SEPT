#!/usr/bin/env python3
# Unified script for preprocessing of events from different event camera datasets
# Supported datasets: EDS, EC, EventKubric, EVIMO2, E2D2, M3ED
# Example usage:
# python scripts/prepare_event_representations.py --config config/event_representations/eds_config.yaml --dataset eds

import argparse
import copy
import os
import sys
import numpy as np
import yaml
from tqdm import tqdm
import h5py
try:
    import hdf5plugin  # Optional codecs for compressed HDF5.
except ImportError:
    pass  # Standard LZF/gzip M3ED files do not need this plugin.
import cv2
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
import pandas as pd
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.representations import EventRepresentationFactory
# These helpers are NumPy/HDF5-only. Avoid importing src.utils.__init__,
# which also loads model visualization dependencies unrelated to preprocessing.
sys.path.append(str(Path(__file__).resolve().parent.parent / 'src' / 'utils'))
from supported_seqs_feature_tracking import SUPPORTED_SEQUENCES_FEATURE_TRACKING
from read_event_from_h5 import *
import traceback
from m3ed_tracking_utils import (
    _m3ed_h5_string,
    _m3ed_invert_rigid,
    _m3ed_project,
    _m3ed_make_output_camera,
    _m3ed_rectify_representation,
    _m3ed_h5_searchsorted,
    _m3ed_event_index_at_timestamp,
)

def propagate_config(config):
    """Add image shape to event representation config based on common settings."""
    height, width = config['common']['height'], config['common']['width']
    config['event_representation']['image_shape'] = (height, width)
    return config

def kalibr_calib2camera_matrix(cam_key, calibration):
    """Convert calibration from Kalibr format to camera matrix."""
    intrinsics = calibration[cam_key]['intrinsics']
    fx, fy, cx, cy = intrinsics
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    return K

def homography_from_calibration(K_0, K_1, H_1_0):
    """Calculate homography from calibration matrices."""
    # Mapping from cam1 to cam0
    return K_0 @ H_1_0 @ np.linalg.inv(K_1)

def homography_from_kalibr(calibration):
    """Calculate homography from Kalibr calibration."""
    T = np.array(calibration['cam1']['T_cn_cnm1'])
    K_0 = kalibr_calib2camera_matrix('cam0', calibration)
    K_1 = kalibr_calib2camera_matrix('cam1', calibration)
    H = np.eye(3)  # Simplified assumption
    return homography_from_calibration(K_0, K_1, H)

def undistort_voxel_representation(ev_repr, camera_matrix, distortion_coeffs):
    """Undistort voxel representation."""
    channels, height, width = ev_repr.shape
    ev_repr = ev_repr.astype(np.float32)
    undistorted_repr = np.zeros_like(ev_repr)

    map1, map2 = cv2.initUndistortRectifyMap(camera_matrix, distortion_coeffs, None, camera_matrix, (width, height), cv2.CV_32FC1)

    for i in range(channels):
        undistorted_repr[i] = cv2.remap(ev_repr[i], map1, map2, cv2.INTER_CUBIC)

    return undistorted_repr

def warp_voxel_representation(ev_repr, homography):
    """Warp voxel representation with homography."""
    channels, height, width = ev_repr.shape
    ev_repr = ev_repr.astype(np.float32)
    warped_repr = np.zeros_like(ev_repr)
    for i in range(channels):
        warped_repr[i] = cv2.warpPerspective(ev_repr[i], homography, (width, height))
    return warped_repr

def calculate_frame_times(num_frames=96, total_time=2.0):
    """Calculate frame times for EventKubric dataset."""
    time_step = total_time / (num_frames - 1)
    frame_times = np.arange(num_frames) * time_step
    return frame_times

def invert_events(events, t_min, t_max):
    """
    Invert the polarity and time of events.
    Handles both [0, 1] and [-1, 1] polarity ranges.
    """
    inverted_events = events.copy()

    # Invert time
    inverted_events[:, 2] = t_max - (inverted_events[:, 2] - t_min)

    # Invert polarity
    polarity = inverted_events[:, 3]
    polarity_min, polarity_max = polarity.min(), polarity.max()

    if np.isclose(polarity_min, 0) and np.isclose(polarity_max, 1):
        # [0, 1] case
        inverted_events[:, 3] = 1 - polarity
    elif np.isclose(polarity_min, -1) and np.isclose(polarity_max, 1):
        # [-1, 1] case
        inverted_events[:, 3] = -polarity
    else:
        raise ValueError(f"Unexpected polarity range: [{polarity_min}, {polarity_max}]. "
                         f"Expected [0, 1] or [-1, 1].")

    return inverted_events[::-1]

# Dataset-specific processing functions

def process_eds_subsequence(subsequence_name, config, args, save_name, camera_matrix, distortion_coeffs, homography, converter):
    """Process a subsequence for the EDS dataset."""
    dataset_path = config['common']['dataset_path']
    repr_name = config['event_representation']['representation_name']
    num_events = config['common']['num_events'] if repr_name == 'event_stack' else None
    t_delta_s = config['common'].get('t_delta') if repr_name == 'voxel_grid' else None

    seq_root = os.path.join(dataset_path, subsequence_name)
    out_path = os.path.join(seq_root, 'events', save_name)
    os.makedirs(out_path, exist_ok=True)

    gt_path = os.path.join('config/misc/eds/gt_tracks', f'{subsequence_name}.gt.txt')
    gt_tracks = np.genfromtxt(gt_path)  # [id, t, x, y]
    timestamps_us = (1e6 * np.unique(gt_tracks[:, 1])).astype(np.int64)

    if args.use_rectified:
        events_path = os.path.join(seq_root, 'events_corrected.h5')
    else:
        events_path = os.path.join(seq_root, 'events.h5')
    with h5py.File(events_path, 'r') as f:
        x = f['x']
        y = f['y']
        t = f['t'][:]
        p = f['p']
        ev_indices = np.searchsorted(t, timestamps_us)
        for time, ev_index in tqdm(zip(timestamps_us, ev_indices), total=len(timestamps_us),
                                  desc=subsequence_name):
            if repr_name == 'event_stack':
                i_start = max(ev_index - num_events, 0)
            elif repr_name == 'voxel_grid':
                t_delta = t_delta_s * 1e6  # Convert to microseconds
                t_start = time - t_delta
                i_start = np.searchsorted(t, t_start)
            else:
                raise ValueError(f'Unknown representation name: {repr_name}')
            
            events = np.stack([y[i_start:ev_index], x[i_start:ev_index],
                              t[i_start:ev_index], p[i_start:ev_index]], axis=1)
            ev_repr = converter(events)

            if not args.use_rectified:
                ev_repr = undistort_voxel_representation(ev_repr, camera_matrix,
                                                       distortion_coeffs)
                ev_repr = warp_voxel_representation(ev_repr, homography)

            np.save(os.path.join(out_path, f'{time}.npy'), ev_repr)
    
    print(f'Done processing {subsequence_name}.')

def process_ec_subsequence(subsequence_name, config, converter):
    """Process a subsequence for the EC dataset."""
    dataset_path = config['common']['dataset_path']
    rep_name = config['event_representation']['representation_name']
    num_events = config['common']['num_events'] if rep_name == 'event_stack' else None
    height, width = config['common']['height'], config['common']['width']
    t_delta_s = config['common'].get('t_delta') if rep_name == 'voxel_grid' else None
    save_name = f'{rep_name}_{config["common"]["save_prefix"]}'

    seq_root = os.path.join(dataset_path, subsequence_name)
    out_path = os.path.join(seq_root, 'events', save_name)
    os.makedirs(out_path, exist_ok=True)

    gt_path = os.path.join('config/misc/ec/gt_tracks', f'{subsequence_name}.gt.txt')
    gt_tracks = np.genfromtxt(gt_path)  # [id, t, x, y]

    timestamps = np.unique(gt_tracks[:, 1])
    timestamps_us = (1e6 * timestamps).astype(np.int64)

    events_txt_path = os.path.join(seq_root, 'events.txt')
    
    print(f"Loading events from {events_txt_path}")
    events_data = np.loadtxt(events_txt_path)

    t = events_data[:, 0]
    x = events_data[:, 1]
    y = events_data[:, 2]
    p = events_data[:, 3]

    intrinsics = np.genfromtxt(os.path.join(seq_root, "calib.txt"))
    camera_matrix = intrinsics[:4]
    distortion_coeffs = intrinsics[4:]
    camera_matrix = np.array(
        [
            [camera_matrix[0], 0, camera_matrix[2]],
            [0, camera_matrix[1], camera_matrix[3]],
            [0, 0, 1],
        ]
    )

    ev_indices = np.searchsorted(t, timestamps)

    for time, ev_index in tqdm(zip(timestamps_us, ev_indices), total=len(timestamps),
                              desc=subsequence_name):
        if rep_name == 'event_stack':
            i_start = max(ev_index - num_events, 0)                        
        elif rep_name == 'voxel_grid':
            t_delta = t_delta_s * 1e6
            t_start = time - t_delta
            i_start = np.searchsorted(t, t_start / 1e6)
        else:
            raise ValueError(f'Unknown representation name: {rep_name}')
        
        events = np.stack([y[i_start:ev_index], x[i_start:ev_index],
                          t[i_start:ev_index], p[i_start:ev_index]], axis=1)
        boundary_mask = (events[:, 0] >= 0) & (events[:, 0] < height) & \
                      (events[:, 1] >= 0) & (events[:, 1] < width)
        events = events[boundary_mask]
        ev_repr = converter(events)

        ev_repr = undistort_voxel_representation(ev_repr, camera_matrix, distortion_coeffs)
        np.save(os.path.join(out_path, f'{time}.npy'), ev_repr)
    
    print(f'Done processing {subsequence_name}.')


def process_event_kubric_example(
    converter,
    dataset_path,
    example_path,
    save_name,
    num_events,
    seq_len,
    rep_name,
    rep_config,
    create_time_inverted,
    debug,
):
    """Process a single example in the EventKubric dataset."""

    example_root = os.path.join(dataset_path, example_path)

    samples_save_dir = os.path.join(
        example_root,
        "event_representations",
    )
    os.makedirs(samples_save_dir, exist_ok=True)

    sample_save_path = os.path.join(
        samples_save_dir,
        f"{save_name}.h5",
    )
    sample_save_path_inverted = os.path.join(
        samples_save_dir,
        f"{save_name}_inverted.h5",
    )

    # ---------------------------------------------------------
    # 1. Check outputs before loading any event data.
    # ---------------------------------------------------------
    original_output_exists = is_valid_representation_h5(
        sample_save_path
    )
    inverted_output_exists = is_valid_representation_h5(
        sample_save_path_inverted
    )

    need_original = not original_output_exists
    need_inverted = (
        create_time_inverted
        and not inverted_output_exists
    )

    # All requested outputs already exist.
    if not need_original and not need_inverted:
        if debug:
            print(
                f"[SKIP] Outputs already exist for {example_path}: "
                f"{sample_save_path}"
            )
        return

    if debug:
        if original_output_exists:
            print(
                f"[FOUND] Original output exists: "
                f"{sample_save_path}"
            )

        if inverted_output_exists:
            print(
                f"[FOUND] Inverted output exists: "
                f"{sample_save_path_inverted}"
            )

    t_min, t_max = 0.0, 2.0
    t_min_ns = int(t_min * 1e9)
    t_max_ns = int(t_max * 1e9)

    timestamp_tolerance_s = 0.1
    min_required_t_max_ns = int(
        (t_max - timestamp_tolerance_s) * 1e9
    )

    # ---------------------------------------------------------
    # 2. Load events.
    #
    # Priority:
    #   events/*.npz
    #   data.hdf5 when events/ does not exist
    # ---------------------------------------------------------
    event_chunks, event_source_info = load_events_with_fallback(
        example_root
    )

    if not event_chunks:
        raise RuntimeError(
            f"No event chunks were loaded for {example_path}"
        )

    # Preserve the original completeness check:
    # inspect the final event chunk.
    last_event_chunk = event_chunks[-1]

    if len(last_event_chunk) == 0:
        last_chunk_name = event_source_info["chunk_names"][-1]

        raise RuntimeError(
            f"Last event chunk is empty: {last_chunk_name}. "
            f"Source: {event_source_info['source_path']}"
        )

    max_event_t_ns = int(
        np.max(last_event_chunk[:, 2])
    )

    if max_event_t_ns < min_required_t_max_ns:
        raise RuntimeError(
            f"Incomplete events in {example_path}. "
            f"Source type: {event_source_info['source_type']}. "
            f"Maximum timestamp: {max_event_t_ns / 1e9:.6f}s. "
            f"Required timestamp: "
            f"{min_required_t_max_ns / 1e9:.6f}s."
        )

    # Only concatenate after deciding that output generation is needed.
    events = np.concatenate(
        event_chunks,
        axis=0,
    )

    if len(events) == 0:
        raise RuntimeError(
            f"All event chunks are empty in {example_path}"
        )

    # np.searchsorted requires non-decreasing timestamps.
    timestamp_deltas = events[1:, 2] - events[:-1, 2]
    backward_mask = timestamp_deltas < 0

    if np.any(backward_mask):
        max_backward_ns = int(
            np.max(-timestamp_deltas[backward_mask])
        )
        num_backward = int(np.count_nonzero(backward_mask))

        # Correct tiny timestamp jitter at chunk boundaries.
        if max_backward_ns <= 1_000:
            print(
                f"[TIMESTAMP FIX] {example_path}: "
                f"{num_backward} regressions, "
                f"maximum rollback={max_backward_ns} ns"
            )
            events[:, 2] = np.maximum.accumulate(
                events[:, 2]
            )
        else:
            raise RuntimeError(
                f"Event timestamps have a large rollback "
                f"in {example_path}: "
                f"maximum rollback={max_backward_ns} ns. "
                f"Source: {event_source_info['source_path']}"
            )

    # Verify that the correction succeeded.
    if np.any(events[1:, 2] < events[:-1, 2]):
        raise RuntimeError(
            f"Failed to correct event timestamps "
            f"in {example_path}. "
            f"Source: {event_source_info['source_path']}"
        )

    if debug:
        print(
            f"[EVENT SOURCE] {example_path}: "
            f"{event_source_info['source_type']} -> "
            f"{event_source_info['source_path']}"
        )
        print(
            f"[EVENT COUNT] {len(events)}"
        )

        debug_dir = os.path.join(
            example_root,
            f"debug_visualizations_{save_name}",
        )
        os.makedirs(debug_dir, exist_ok=True)

    # ---------------------------------------------------------
    # 3. Calculate representation timestamps.
    # ---------------------------------------------------------
    timestamps = calculate_frame_times(
        num_frames=96,
        total_time=t_max,
    )

    frame_indices = np.arange(3, 93, 3)[3:-3]
    timestamps = timestamps[frame_indices]
    timestamps = 1e9 * timestamps

    def process_events(
        events_to_process,
        timestamps_to_use,
        output_path,
        suffix="",
        centered_channels=False,
    ):
        ev_indices = np.searchsorted(
            events_to_process[:, 2],
            timestamps_to_use,
        )

        representations = []

        if rep_name == "event_stack":
            for ev_i, t_mid in zip(
                ev_indices,
                timestamps_to_use,
            ):
                if centered_channels:
                    i_mid = int(ev_i)

                    i_start = max(
                        i_mid - num_events // 2,
                        0,
                    )
                    i_end = min(
                        i_mid + num_events // 2,
                        len(events_to_process),
                    )

                    representation = converter(
                        events_to_process[i_start:i_end],
                        t_mid,
                    )

                else:
                    i_end = int(ev_i)

                    if i_end == 0:
                        representation = np.zeros(
                            (
                                rep_config["num_stacks"],
                            ) + tuple(
                                rep_config["image_shape"]
                            ),
                            dtype=np.float32,
                        )
                    else:
                        i_start = max(
                            i_end - num_events,
                            0,
                        )

                        representation = converter(
                            events_to_process[i_start:i_end],
                            t_mid=None,
                        )

                representations.append(representation)

        else:
            raise NotImplementedError(
                f"Unsupported representation: {rep_name}"
            )

        representations = np.stack(
            representations,
            axis=0,
        )

        # -----------------------------------------------------
        # Write to a temporary file first, then atomically rename.
        # This prevents incomplete output files from being skipped
        # during the next run.
        # -----------------------------------------------------
        temporary_output_path = output_path + ".tmp"

        if os.path.exists(temporary_output_path):
            os.remove(temporary_output_path)

        try:
            with h5py.File(
                temporary_output_path,
                "w",
            ) as h5_file:
                h5_file.create_dataset(
                    "representations",
                    data=representations,
                    compression="gzip",
                )

                # Optional metadata for easier inspection.
                h5_file.attrs["event_source_type"] = (
                    event_source_info["source_type"]
                )
                h5_file.attrs["event_source_path"] = (
                    event_source_info["source_path"]
                )
                h5_file.attrs["representation_name"] = rep_name
                h5_file.attrs["is_time_inverted"] = (
                    suffix == "_inverted"
                )

                h5_file.flush()

            # Confirm that the temporary file is readable.
            if not is_valid_representation_h5(
                temporary_output_path
            ):
                raise RuntimeError(
                    f"Output verification failed: "
                    f"{temporary_output_path}"
                )

            os.replace(
                temporary_output_path,
                output_path,
            )

        except Exception:
            if os.path.exists(temporary_output_path):
                os.remove(temporary_output_path)
            raise

        if debug:
            print(
                f"[SAVED] {output_path}, "
                f"shape={representations.shape}"
            )

            for i in range(representations.shape[0]):
                img = representations[i].sum(axis=0)

                if img.max() > img.min():
                    img = (
                        (img - img.min())
                        / (img.max() - img.min())
                        * 255
                    )
                else:
                    img = np.zeros_like(img)

                img = img.astype(np.uint8)

                img_path = os.path.join(
                    debug_dir,
                    f"rep_{i:03d}{suffix}.png",
                )
                Image.fromarray(img).save(img_path)

        return representations

    centered_channels = rep_config.get(
        "centered_channels",
        False,
    )

    # ---------------------------------------------------------
    # 4. Generate only missing outputs.
    # ---------------------------------------------------------
    if need_original:
        process_events(
            events_to_process=events,
            timestamps_to_use=timestamps,
            output_path=sample_save_path,
            suffix="",
            centered_channels=centered_channels,
        )

    if need_inverted:
        events_inverted = invert_events(
            events,
            t_min_ns,
            t_max_ns,
        )

        timestamps_inverted = (
            t_max_ns - (timestamps - t_min_ns)
        )[::-1]

        process_events(
            events_to_process=events_inverted,
            timestamps_to_use=timestamps_inverted,
            output_path=sample_save_path_inverted,
            suffix="_inverted",
            centered_channels=centered_channels,
        )




def process_evimo_example(converter, sample_path, num_events, save_name, repr_name):
    """Process a single example in the EVIMO2 dataset."""
    sample_name = sample_path.name
    out_path = sample_path / 'event_representations'
    out_path.mkdir(exist_ok=True, parents=True)
    
    # Load events
    xy = np.load(sample_path / 'dataset_events_xy.npy', mmap_mode='r')
    p = np.load(sample_path / 'dataset_events_p.npy', mmap_mode='r')
    t = np.load(sample_path / 'dataset_events_t.npy', mmap_mode='r')
    
    # Load GT timestamps
    gt_path = sample_path / 'dataset_tracks.h5'
    with h5py.File(gt_path, 'r') as f:
        times = f['times'][:]
    
    # Create event representations
    event_indices = np.searchsorted(t, times)
    all_representations = []
    for i, ev_index in tqdm(enumerate(event_indices), desc=sample_name, total=len(times)):
        if repr_name == 'event_stack':
            assert num_events > 0, 'Number of events must be specified for event stack representation'
            i_start = max(ev_index - num_events, 0)
        elif repr_name == 'e2vid':
            i_start = event_indices[i-1] if i > 0 else 0
            i_start = max(i_start, 0)
        else:
            raise ValueError(f'Unknown representation name: {repr_name}')
        
        events = np.stack([xy[i_start:ev_index, 1],
                          xy[i_start:ev_index, 0],
                          t[i_start:ev_index],
                          p[i_start:ev_index]], axis=1)
        ev_repr = converter(events)
        all_representations.append(ev_repr)
    
    all_representations = np.stack(all_representations, axis=0)
    h5_path = out_path / f'{save_name}.h5'
    with h5py.File(h5_path, 'w') as f:
        f.create_dataset('timestamps', data=times)
        f.create_dataset('representations', data=all_representations)
    
    print(f'Done processing sample {sample_path}')

def process_e2d2_example(converter, sequence_path, config, args):
    """Process a single sequence for the E2D2 dataset."""
    sequence_path = Path(sequence_path)
    sequence_name = sequence_path.name
    num_events = config['common']['num_events']
    
    rep_name = config['event_representation']['representation_name']
    save_prefix = config['common']['save_prefix']
    save_name = f"{rep_name}_{save_prefix}"

    ev_repr_dir = sequence_path / 'event_representations' / save_name
    ev_repr_dir.mkdir(parents=True, exist_ok=True)

    h5_path = sequence_path / 'seq.h5'
    if not h5_path.exists():
        print(f"Warning: seq.h5 not found in {sequence_path}, skipping...")
        return

    gt_timestamps_path = sequence_path / 'gt_timestamps.npy'
    if gt_timestamps_path.exists():
        # Use ground truth timestamps if available
        timestamps = np.load(gt_timestamps_path)
        print(f"Loaded {len(timestamps)} timestamps from gt_timestamps.npy")
    else:
        # Generate timestamps based on start_time, duration, and step_time
        raise NotImplementedError("Timestamp generation not implemented yet")

    with h5py.File(h5_path, 'r') as f:
        indices_end = np.searchsorted(f['t'], timestamps) - 1
        indices_start = np.maximum(indices_end - num_events, 0)

        for idx, (i_start, i_end, timestamp) in enumerate(
            tqdm(zip(indices_start, indices_end, timestamps), 
                 desc=f"{sequence_name}: creating event representations",
                 total=len(timestamps))):

            output_path = ev_repr_dir / f"{int(timestamp):020d}.npy"
            if output_path.exists() and not args.force:
                continue
            
            events = np.stack([
                f['y'][i_start:i_end],
                f['x'][i_start:i_end],
                f['t'][i_start:i_end],
                f['p'][i_start:i_end]
            ], axis=-1)
            
            ev_repr = converter(events, t_mid=None)
            np.save(output_path, ev_repr)
    
    print(f"Completed processing {sequence_name}")


# -------------------------------------------------------------------------
# M3ED preprocessing
# -------------------------------------------------------------------------
#
# Design:
#   * Each physical M3ED sequence produces TWO virtual samples:
#       <save_name>_left.h5 and <save_name>_right.h5.
#   * Training queries are Shi-Tomasi corners detected ONLY from event data.
#     Depth is never used to select training queries.
#   * Depth + pose are used only to create rigid-scene validation GT:
#       gt_trajectory, gt_visibility, gt_valid.
#   * All geometry is expressed in the same rectified pinhole image plane.
#   * Poses stored in the output are C_t_T_C_0 (world_to_camera convention).
#
# Expected original sequence:
#   sequence/
#     <sequence>_data.h5
#     <sequence>_depth_gt.h5
#
# Output:
#   sequence/event_representations/
#     <save_name>_left.h5
#     <save_name>_right.h5
#
# Output datasets:
#   representations [T,C,H,W]
#   timestamps      [T]            seconds
#   poses           [T,4,4]        C_t_T_C_0
#   intrinsics      [3,3]          rectified/output K
#   window_starts   [W]
#   query_points    [W,N,3]        local [t=0,x,y]
#   gt_trajectory   [W,S,N,2]      validation only
#   gt_visibility   [W,S,N]        validation only
#   gt_valid        [W,S,N]        validation only



def _m3ed_make_query_birth(num_queries, config):
    birth=list(config["common"].get("m3ed_query_birth",[0]))
    out=np.zeros(num_queries,dtype=np.int64)
    n=len(birth)
    step=max(1,num_queries//n)
    for i,t in enumerate(birth):
        s=i*step
        e=num_queries if i==n-1 else min(num_queries,(i+1)*step)
        out[s:e]=int(t)
    return out


def _m3ed_build_event_stack(
    data_h5,
    timestamp_us,
    camera,
    converter,
    num_events,
):
    event_group = data_h5[camera["group_name"]]
    i_end = _m3ed_event_index_at_timestamp(
        event_group, int(timestamp_us)
    )
    i_start = max(0, i_end - int(num_events))

    if i_end <= i_start:
        raise RuntimeError(
            f"No events available for {camera['side']} at {timestamp_us} us"
        )

    events = np.stack(
        [
            np.asarray(event_group["y"][i_start:i_end]),
            np.asarray(event_group["x"][i_start:i_end]),
            np.asarray(event_group["t"][i_start:i_end]),
            np.asarray(event_group["p"][i_start:i_end]),
        ],
        axis=1,
    )

    raw_representation = converter(events, t_mid=None)
    return _m3ed_rectify_representation(
        raw_representation, camera
    )


def _m3ed_corner_queries(representation, num_queries, config, depth=None):
    """
    Select query points from EVENT DATA ONLY.

    Shi-Tomasi is used because the selected points have a clear feature-tracking
    meaning.  Depth is deliberately not consulted here, so training does not
    leak depth supervision through query selection.
    """
    common = config["common"]
    quality = float(common.get("m3ed_corner_quality", 0.01))
    min_distance = float(common.get("m3ed_corner_min_distance", 8.0))
    block_size = int(common.get("m3ed_corner_block_size", 5))
    border = int(common.get("m3ed_corner_border", 8))
    activity_percentile = float(
        common.get("m3ed_corner_activity_percentile", 50.0)
    )

    activity = np.abs(
        np.asarray(representation, dtype=np.float32)
    ).sum(axis=0)
    finite = np.isfinite(activity)
    if not np.any(finite):
        raise RuntimeError("Non-finite M3ED event representation")

    scale = float(np.percentile(activity[finite], 99.5))
    if scale <= 0:
        scale = float(np.max(activity[finite]))
    gray = np.clip(activity / max(scale, 1e-6) * 255.0, 0, 255).astype(
        np.uint8
    )

    positive = activity[finite & (activity > 0)]
    mask = np.zeros_like(gray, dtype=np.uint8)
    if len(positive):
        threshold = float(
            np.percentile(positive, activity_percentile)
        )
        mask[activity >= threshold] = 255
    else:
        mask[:] = 255

    if border > 0:
        mask[:border] = 0
        mask[-border:] = 0
        mask[:, :border] = 0
        mask[:, -border:] = 0

    max_candidates = max(int(num_queries) * 4, int(num_queries))
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_candidates,
        qualityLevel=max(quality, 1e-6),
        minDistance=max(min_distance, 1.0),
        mask=mask,
        blockSize=max(block_size, 2),
        useHarrisDetector=False,
    )

    selected = []
    if corners is not None:
        for xy in corners.reshape(-1, 2):
            selected.append(np.asarray(xy, dtype=np.float32))
            if len(selected) >= num_queries:
                break

    # Deterministic fallback: add high Shi-Tomasi response locations while
    # respecting the same event-only mask.
    if len(selected) < num_queries:
        response = cv2.cornerMinEigenVal(
            gray,
            blockSize=max(block_size, 2),
            ksize=3,
        )
        response = np.where(mask > 0, response, -np.inf)
        flat_order = np.argsort(response.reshape(-1))[::-1]
        H, W = gray.shape

        for flat in flat_order:
            if len(selected) >= num_queries:
                break
            score = response.reshape(-1)[flat]
            if not np.isfinite(score):
                break
            y, x = divmod(int(flat), W)
            candidate = np.array([x, y], dtype=np.float32)
            if selected:
                distances = np.linalg.norm(
                    np.stack(selected, axis=0) - candidate[None],
                    axis=1,
                )
                if float(np.min(distances)) < max(
                    2.0, 0.5 * min_distance
                ):
                    continue
            selected.append(candidate)

    if not selected:
        # Last-resort event-only grid.  This should be rare and is preferable
        # to failing an entire long sequence.
        H, W = gray.shape
        step = max(8, int(round(np.sqrt(H * W / max(num_queries, 1)))))
        for y in range(step // 2, H, step):
            for x in range(step // 2, W, step):
                if mask[y, x] > 0:
                    selected.append(
                        np.array([x, y], dtype=np.float32)
                    )
                    if len(selected) >= num_queries:
                        break
            if len(selected) >= num_queries:
                break

    if not selected:
        raise RuntimeError("Unable to obtain any event-based query point")

    selected = np.stack(selected, axis=0)
    if depth is not None and config["common"].get("m3ed_corner_depth_filter", True):
        z = _m3ed_sample_nearest_depth(depth, selected, 2)
        selected = selected[np.isfinite(z)]
    if len(selected) < num_queries:
        repeats = (num_queries + len(selected) - 1) // len(selected)
        selected = np.tile(selected, (repeats, 1))
    selected = selected[:num_queries]

    query_t = np.zeros((num_queries, 1), dtype=np.float32)
    return np.concatenate([query_t, selected], axis=1), gray


def _m3ed_undistort_left_depth_points(
    depth_raw,
    left_camera,
    min_depth,
    max_depth,
    raw_depth_stride,
):
    valid = (
        np.isfinite(depth_raw)
        & (depth_raw > float(min_depth))
        & (depth_raw < float(max_depth))
    )
    y_raw, x_raw = np.nonzero(valid)

    if raw_depth_stride > 1 and len(x_raw):
        keep = (
            (x_raw % raw_depth_stride == 0)
            & (y_raw % raw_depth_stride == 0)
        )
        x_raw = x_raw[keep]
        y_raw = y_raw[keep]

    if len(x_raw) == 0:
        return np.empty((0, 3), dtype=np.float64)

    uv_raw = np.column_stack(
        [x_raw.astype(np.float64), y_raw.astype(np.float64)]
    ).reshape(-1, 1, 2)

    model = left_camera["distortion_model"]
    if "equidistant" in model or "fisheye" in model:
        normalized = cv2.fisheye.undistortPoints(
            uv_raw,
            left_camera["K_raw"],
            left_camera["D"].reshape(-1, 1),
        )
    else:
        normalized = cv2.undistortPoints(
            uv_raw,
            left_camera["K_raw"],
            left_camera["D"],
        )

    normalized = normalized.reshape(-1, 2)
    rays = np.column_stack(
        [
            normalized[:, 0],
            normalized[:, 1],
            np.ones(len(normalized), dtype=np.float64),
        ]
    )
    depth_values = depth_raw[y_raw, x_raw].astype(np.float64)
    return rays * depth_values[:, None]


def _m3ed_depth_zbuffer_for_side(
    depth_raw,
    left_camera,
    side_camera,
    config,
):
    common = config["common"]
    xyz_left = _m3ed_undistort_left_depth_points(
        depth_raw,
        left_camera,
        min_depth=float(common.get("m3ed_min_depth", 0.1)),
        max_depth=float(common.get("m3ed_max_depth", 200.0)),
        raw_depth_stride=int(
            common.get("m3ed_gt_raw_depth_stride", 1)
        ),
    )

    H = side_camera["target_height"]
    W = side_camera["target_width"]
    zbuffer = np.full((H, W), np.inf, dtype=np.float32)

    if len(xyz_left) == 0:
        return zbuffer

    T_side_left = side_camera["T_from_left"]
    xyz_side = (
        (T_side_left[:3, :3] @ xyz_left.T).T
        + T_side_left[:3, 3]
    )
    uv = _m3ed_project(xyz_side, side_camera["K_out"])

    u = np.rint(uv[:, 0]).astype(np.int64)
    v = np.rint(uv[:, 1]).astype(np.int64)
    good = (
        np.isfinite(uv).all(axis=1)
        & np.isfinite(xyz_side).all(axis=1)
        & (xyz_side[:, 2] > 1e-5)
        & (u >= 0)
        & (u < W)
        & (v >= 0)
        & (v < H)
    )
    if np.any(good):
        flat = v[good] * W + u[good]
        np.minimum.at(
            zbuffer.reshape(-1),
            flat,
            xyz_side[good, 2].astype(np.float32),
        )

    return zbuffer


def _m3ed_sample_nearest_depth(zbuffer, xy, radius):
    H, W = zbuffer.shape
    result = np.full(len(xy), np.nan, dtype=np.float64)

    for index, point in enumerate(np.asarray(xy, dtype=np.float64)):
        if not np.isfinite(point).all():
            continue
        x0 = int(round(point[0]))
        y0 = int(round(point[1]))
        if x0 < 0 or x0 >= W or y0 < 0 or y0 >= H:
            continue

        r = int(max(radius, 0))
        xa, xb = max(0, x0 - r), min(W, x0 + r + 1)
        ya, yb = max(0, y0 - r), min(H, y0 + r + 1)
        patch = zbuffer[ya:yb, xa:xb]
        yy, xx = np.nonzero(np.isfinite(patch))
        if len(xx) == 0:
            continue

        xx_full = xx + xa
        yy_full = yy + ya
        dist2 = (xx_full - point[0]) ** 2 + (yy_full - point[1]) ** 2
        j = int(np.argmin(dist2))
        result[index] = float(zbuffer[yy_full[j], xx_full[j]])

    return result


def _m3ed_side_poses(left_poses, side_camera):
    # depth_gt stores C_t_T_C_0 for the LEFT event camera.
    # For fixed T_left_side = C_left <- C_side:
    #
    #   C_side_t_T_C_side_0
    #       = T_side_left @ C_left_t_T_C_left_0 @ T_left_side
    #
    if side_camera["side"] == "left":
        return np.asarray(left_poses, dtype=np.float64)

    T_left_side = side_camera["T_to_left"]
    T_side_left = side_camera["T_from_left"]
    return np.stack(
        [
            T_side_left
            @ np.asarray(pose, dtype=np.float64)
            @ T_left_side
            for pose in left_poses
        ],
        axis=0,
    )


def _m3ed_generate_window_gt(
    query_points,
    window_start,
    sequence_length,
    poses,
    depth_dataset,
    depth_frame_ids,
    left_camera,
    side_camera,
    config,
    depth_cache,
    query_birth=None,
):
    """
    Generate rigid-scene validation GT.

    Important: this is never consumed by the weakly-supervised training loss.
    It assumes scene points are static. Independently moving objects require an
    additional dynamic-object mask to become true correspondence GT.
    """
    common = config["common"]
    depth_radius = int(common.get("m3ed_gt_depth_radius", 2))
    abs_tol = float(
        common.get("m3ed_occlusion_tolerance_m", 0.30)
    )
    rel_tol = float(
        common.get("m3ed_occlusion_relative_tolerance", 0.05)
    )

    qxy = np.asarray(query_points[:, 1:3], dtype=np.float64)
    N = len(qxy)

    source_index = int(window_start)
    source_z = _m3ed_sample_nearest_depth(
        depth_cache(source_index), qxy, depth_radius
    )
    source_ok = np.isfinite(source_z) & (source_z > 1e-5)

    K_inv = np.linalg.inv(side_camera["K_out"])
    rays = (
        K_inv
        @ np.column_stack(
            [qxy, np.ones(N, dtype=np.float64)]
        ).T
    ).T
    xyz_source = rays * source_z[:, None]

    trajectory = np.zeros(
        (sequence_length, N, 2), dtype=np.float32
    )
    visibility = np.zeros(
        (sequence_length, N), dtype=np.uint8
    )
    valid = np.zeros(
        (sequence_length, N), dtype=np.uint8
    )

    pose_source_inv = _m3ed_invert_rigid(poses[source_index])
    H = side_camera["target_height"]
    W = side_camera["target_width"]

    for local_t in range(sequence_length):
        target_index = source_index + local_t
        relative = (
            np.asarray(poses[target_index], dtype=np.float64)
            @ pose_source_inv
        )

        xyz_target = (
            (relative[:3, :3] @ xyz_source.T).T
            + relative[:3, 3]
        )
        uv_target = _m3ed_project(
            xyz_target, side_camera["K_out"]
        )

        in_bounds = (
            source_ok
            & np.isfinite(xyz_target).all(axis=1)
            & np.isfinite(uv_target).all(axis=1)
            & (xyz_target[:, 2] > 1e-5)
            & (uv_target[:, 0] >= 0)
            & (uv_target[:, 0] < W)
            & (uv_target[:, 1] >= 0)
            & (uv_target[:, 1] < H)
        )

        target_z = _m3ed_sample_nearest_depth(
            depth_cache(target_index),
            uv_target,
            depth_radius,
        )
        has_target_depth = np.isfinite(target_z)
        tolerance = np.maximum(
            abs_tol,
            rel_tol * np.maximum(target_z, 0.0),
        )

        occluded = (
            in_bounds
            & has_target_depth
            & (target_z + tolerance < xyz_target[:, 2])
        )
        depth_consistent = (
            in_bounds
            & has_target_depth
            & (
                np.abs(target_z - xyz_target[:, 2])
                <= tolerance
            )
        )

        # Valid if target depth supports either the same surface or a nearer
        # occluder. If target depth is missing/inconsistent, do not score it.
        frame_valid = depth_consistent | occluded
        frame_visible = depth_consistent
        if query_birth is not None:
            active = local_t >= query_birth
            frame_valid &= active
            frame_visible &= active

        trajectory[local_t, frame_valid] = (
            uv_target[frame_valid].astype(np.float32)
        )
        valid[local_t, frame_valid] = 1
        visibility[local_t, frame_visible] = 1

    # Make the source observation exact whenever source depth exists.
    trajectory[0, source_ok] = qxy[source_ok].astype(np.float32)
    valid[0, source_ok] = 1
    visibility[0, source_ok] = 1

    return trajectory, visibility, valid


def _m3ed_is_valid_train_output(path):
    """Training H5 contains no depth-derived trajectory/visibility labels."""
    if not os.path.exists(path):
        return False
    try:
        with h5py.File(path, "r") as f:
            required = (
                "representations",
                "timestamps",
                "poses",
                "intrinsics",
                "window_starts",
                "query_points",
            )
            if any(key not in f for key in required):
                return False
            # A reviewer-friendly hard guard: depth-derived GT must not be
            # present in the file consumed by the training Dataset.
            forbidden = (
                "gt_trajectory",
                "gt_visibility",
                "gt_valid",
                "trajectory",
                "visibility",
                "valid",
            )
            if any(key in f for key in forbidden):
                return False
            T = int(f["representations"].shape[0])
            return (
                T > 0
                and f["timestamps"].shape[0] == T
                and f["poses"].shape[0] == T
                and f["query_points"].shape[0]
                == f["window_starts"].shape[0]
            )
    except Exception:
        return False


def _m3ed_is_valid_gt_output(path):
    """Validation-only rigid-scene pseudo-GT stored separately from training."""
    if not os.path.exists(path):
        return False
    try:
        with h5py.File(path, "r") as f:
            required = (
                "window_starts",
                "query_points",
                "gt_trajectory",
                "gt_visibility",
                "gt_valid",
            )
            if any(key not in f for key in required):
                return False
            W = int(f["window_starts"].shape[0])
            return (
                W > 0
                and f["query_points"].shape[0] == W
                and f["gt_trajectory"].shape[0] == W
                and f["gt_visibility"].shape[0] == W
                and f["gt_valid"].shape[0] == W
            )
    except Exception:
        return False


def process_m3ed_sequence(sequence_path, config, args):
    sequence_path = Path(sequence_path)
    sequence_name = sequence_path.name
    common = config["common"]
    rep_name = config["event_representation"]["representation_name"]

    if rep_name != "event_stack":
        raise NotImplementedError(
            "The M3ED ETAP path currently supports event_stack only."
        )

    # Do not mix another recording's files into an incomplete directory.
    data_path = sequence_path / f"{sequence_name}_data.h5"
    depth_path = sequence_path / f"{sequence_name}_depth_gt.h5"
    if not data_path.is_file() or not depth_path.is_file():
        print(f"[M3ED SKIP] {sequence_name}: missing matching data/depth files")
        return
    save_name = (
        f"{rep_name}_{common.get('save_prefix', 'default')}"
    )
    force_rebuild = bool(common.get("m3ed_force_rebuild", True))
    output_dir = sequence_path / "event_representations"
    output_dir.mkdir(parents=True, exist_ok=True)
    # Retain previous files until validated atomic replacements are ready.

    sides = common.get("m3ed_camera_sides", ["left", "right"])
    if isinstance(sides, str):
        sides = [
            item.strip()
            for item in sides.split(",")
            if item.strip()
        ]
    for side in sides:
        if side not in ("left", "right"):
            raise ValueError(
                f"Unsupported M3ED camera side: {side}"
            )

    with h5py.File(data_path, "r") as data_h5, h5py.File(
        depth_path, "r"
    ) as depth_h5:
        required_depth = (
            "/depth/prophesee/left",
            "/Cn_T_C0",
            "/ts",
        )
        missing = [
            key for key in required_depth if key not in depth_h5
        ]
        if missing:
            raise KeyError(
                f"{depth_path}: missing {missing}"
            )

        left_camera = _m3ed_make_output_camera(
            data_h5, "left", config
        )

        depth_dataset = depth_h5["/depth/prophesee/left"]
        pose_dataset = depth_h5["/Cn_T_C0"]
        timestamp_dataset = depth_h5["/ts"]

        frame_count = int(depth_dataset.shape[0])
        if (
            pose_dataset.shape[0] != frame_count
            or timestamp_dataset.shape[0] != frame_count
        ):
            raise ValueError(
                f"{sequence_name}: depth/pose/timestamp length mismatch"
            )

        raw_depth_height, raw_depth_width = depth_dataset.shape[-2:]
        if (
            raw_depth_height != left_camera["raw_height"]
            or raw_depth_width != left_camera["raw_width"]
        ):
            raise ValueError(
                f"{sequence_name}: depth resolution "
                f"{raw_depth_width}x{raw_depth_height} != left event "
                f"{left_camera['raw_width']}x{left_camera['raw_height']}"
            )

        frame_stride = int(common.get("m3ed_frame_stride", 1))
        if frame_stride < 1:
            raise ValueError("m3ed_frame_stride must be >= 1")

        frame_ids = np.arange(
            0, frame_count, frame_stride, dtype=np.int64
        )
        timestamps_us = np.asarray(
            timestamp_dataset[frame_ids], dtype=np.int64
        )
        left_poses = np.asarray(
            pose_dataset[frame_ids], dtype=np.float64
        )

        if np.any(np.diff(timestamps_us) <= 0):
            raise ValueError(
                f"{sequence_name}: M3ED timestamps are not increasing"
            )

        sequence_length = int(
            common.get("sequence_length", 24)
        )
        window_stride = int(
            common.get("m3ed_window_stride", 4)
        )
        num_queries = int(
            common.get("m3ed_num_queries", 256)
        )
        num_events = int(common["num_events"])

        if sequence_length < 2:
            raise ValueError("sequence_length must be >= 2")
        if window_stride < 1:
            raise ValueError("m3ed_window_stride must be >= 1")
        if num_queries < 1:
            raise ValueError("m3ed_num_queries must be >= 1")
        if len(frame_ids) < sequence_length:
            print(
                f"[M3ED SKIP] {sequence_name}: only {len(frame_ids)} "
                f"frames after stride, need {sequence_length}"
            )
            return

        window_starts = np.arange(
            0,
            len(frame_ids) - sequence_length + 1,
            window_stride,
            dtype=np.int64,
        )

        cameras = {}
        for side in sides:
            cameras[side] = (
                left_camera
                if side == "left"
                else _m3ed_make_output_camera(
                    data_h5, side, config
                )
            )

        for side in sides:
            camera = cameras[side]
            output_path = (
                output_dir / f"{save_name}_{side}.h5"
            )
            gt_output_path = (
                output_dir / f"{save_name}_{side}_gt.h5"
            )

            if (
                not (args.force or force_rebuild)
                and _m3ed_is_valid_train_output(output_path)
                and _m3ed_is_valid_gt_output(gt_output_path)
            ):
                print(
                    f"[M3ED SKIP] valid train+GT outputs exist: "
                    f"{output_path.name}, {gt_output_path.name}"
                )
                continue

            if camera["group_name"] not in data_h5:
                print(
                    f"[M3ED SKIP] {sequence_name}/{side}: "
                    f"event group missing"
                )
                continue

            rep_config = copy.deepcopy(
                config["event_representation"]
            )
            # Build the representation in the RAW event plane first, then
            # rectify/remap every channel into the output pinhole plane.
            rep_config["image_shape"] = (
                camera["raw_height"],
                camera["raw_width"],
            )
            converter = EventRepresentationFactory.create(rep_config)

            side_poses = _m3ed_side_poses(
                left_poses, camera
            )

            temporary_path = Path(str(output_path) + ".tmp")
            temporary_gt_path = Path(str(gt_output_path) + ".tmp")
            for temporary in (temporary_path, temporary_gt_path):
                if temporary.exists():
                    temporary.unlink()

            print(
                f"[M3ED] {sequence_name}/{side}: "
                f"frames={len(frame_ids)}, windows={len(window_starts)}, "
                f"raw={camera['raw_width']}x{camera['raw_height']}, "
                f"output={camera['target_width']}x{camera['target_height']}, "
                f"resize={camera['resize_mode']}"
            )

            try:
                with h5py.File(temporary_path, "w") as out, h5py.File(
                    temporary_gt_path, "w"
                ) as gt_out:
                    rep_ds = None

                    for rep_index, timestamp_us in enumerate(
                        tqdm(
                            timestamps_us,
                            desc=f"{sequence_name}/{side}: event stacks",
                        )
                    ):
                        representation = _m3ed_build_event_stack(
                            data_h5,
                            timestamp_us,
                            camera,
                            converter,
                            num_events,
                        )
                        if rep_ds is None:
                            C, H, W = representation.shape
                            rep_ds = out.create_dataset(
                                "representations",
                                shape=(len(frame_ids), C, H, W),
                                dtype=np.float32,
                                chunks=(1, C, H, W),
                                compression="gzip",
                                compression_opts=4,
                            )
                        rep_ds[rep_index] = representation

                    out.create_dataset(
                        "timestamps",
                        data=timestamps_us.astype(np.float64) * 1e-6,
                    )
                    out.create_dataset(
                        "poses",
                        data=side_poses.astype(np.float32),
                    )
                    out.create_dataset(
                        "intrinsics",
                        data=camera["K_out"].astype(np.float32),
                    )
                    out.create_dataset(
                        "window_starts",
                        data=window_starts,
                    )

                    W_count = len(window_starts)
                    S = sequence_length
                    N = num_queries
                    query_ds = out.create_dataset(
                        "query_points",
                        shape=(W_count, N, 3),
                        dtype=np.float32,
                        compression="gzip",
                    )

                    # Validation-only file. It is physically separate from the
                    # H5 that the weakly supervised training Dataset opens.
                    gt_out.create_dataset(
                        "window_starts",
                        data=window_starts,
                    )
                    gt_out.create_dataset(
                        "depth_frame_ids",
                        data=frame_ids,
                    )
                    gt_query_ds = gt_out.create_dataset(
                        "query_points",
                        shape=(W_count, N, 3),
                        dtype=np.float32,
                        compression="gzip",
                    )
                    trajectory_ds = gt_out.create_dataset(
                        "gt_trajectory",
                        shape=(W_count, S, N, 2),
                        dtype=np.float32,
                        compression="gzip",
                    )
                    visibility_ds = gt_out.create_dataset(
                        "gt_visibility",
                        shape=(W_count, S, N),
                        dtype=np.uint8,
                        compression="gzip",
                    )
                    valid_ds = gt_out.create_dataset(
                        "gt_valid",
                        shape=(W_count, S, N),
                        dtype=np.uint8,
                        compression="gzip",
                    )

                    # Small overlap-aware cache. Adjacent windows share most
                    # target frames, so this avoids repeated depth reprojection.
                    depth_cache_dict = {}
                    cache_limit = max(2 * S, 32)

                    def depth_cache(rep_index):
                        rep_index = int(rep_index)
                        if rep_index not in depth_cache_dict:
                            depth_raw = np.asarray(
                                depth_dataset[
                                    int(frame_ids[rep_index])
                                ],
                                dtype=np.float32,
                            )
                            depth_cache_dict[rep_index] = (
                                _m3ed_depth_zbuffer_for_side(
                                    depth_raw,
                                    left_camera,
                                    camera,
                                    config,
                                )
                            )
                            if len(depth_cache_dict) > cache_limit:
                                first_key = next(iter(depth_cache_dict))
                                if first_key != rep_index:
                                    depth_cache_dict.pop(first_key)
                        return depth_cache_dict[rep_index]

                    debug_dir = (
                        sequence_path
                        / f"debug_m3ed_{save_name}_{side}"
                    )
                    if args.debug:
                        debug_dir.mkdir(
                            parents=True, exist_ok=True
                        )

                    for window_index, start in enumerate(
                        tqdm(
                            window_starts,
                            desc=f"{sequence_name}/{side}: queries+GT",
                        )
                    ):
                        source_representation = np.asarray(
                            out["representations"][int(start)],
                            dtype=np.float32,
                        )
                        queries, corner_image = _m3ed_corner_queries(
                            source_representation,
                            num_queries,
                            config,
                        )
                        query_birth = _m3ed_make_query_birth(
                            num_queries, config
                        )
                        query_ds[window_index] = queries
                        gt_query_ds[window_index] = queries

                        trajectory, visibility, valid = (
                            _m3ed_generate_window_gt(
                                query_points=queries,
                                query_birth=query_birth,
                                window_start=int(start),
                                sequence_length=S,
                                poses=side_poses,
                                depth_dataset=depth_dataset,
                                depth_frame_ids=frame_ids,
                                left_camera=left_camera,
                                side_camera=camera,
                                config=config,
                                depth_cache=depth_cache,
                            )
                        )
                        trajectory_ds[window_index] = trajectory
                        visibility_ds[window_index] = visibility
                        valid_ds[window_index] = valid

                        if args.debug and window_index < 8:
                            vis = cv2.cvtColor(
                                corner_image,
                                cv2.COLOR_GRAY2BGR,
                            )
                            for xy in queries[:, 1:3]:
                                cv2.circle(
                                    vis,
                                    tuple(
                                        np.rint(xy).astype(np.int32)
                                    ),
                                    2,
                                    (0, 255, 0),
                                    -1,
                                    cv2.LINE_AA,
                                )
                            cv2.imwrite(
                                str(
                                    debug_dir
                                    / f"window_{window_index:04d}.png"
                                ),
                                vis,
                            )

                    # Training-file metadata.
                    out.attrs["dataset"] = "m3ed"
                    out.attrs["source_sequence"] = sequence_name
                    out.attrs["camera_side"] = side
                    out.attrs["pose_convention"] = "world_to_camera"
                    out.attrs["pose_definition"] = "C_t_T_C_0"
                    out.attrs["query_detector"] = (
                        "Shi-Tomasi on event representation; depth-free"
                    )
                    out.attrs["contains_depth_derived_gt"] = False
                    out.attrs["sequence_length"] = S
                    out.attrs["window_stride"] = window_stride
                    out.attrs["num_queries"] = N
                    out.attrs["num_events"] = num_events
                    out.attrs["raw_resolution"] = np.array(
                        [
                            camera["raw_height"],
                            camera["raw_width"],
                        ],
                        dtype=np.int32,
                    )
                    out.attrs["output_resolution"] = np.array(
                        [
                            camera["target_height"],
                            camera["target_width"],
                        ],
                        dtype=np.int32,
                    )
                    out.attrs["resize_mode"] = camera["resize_mode"]

                    # Validation-only GT metadata.
                    gt_out.attrs["dataset"] = "m3ed"
                    gt_out.attrs["source_sequence"] = sequence_name
                    gt_out.attrs["camera_side"] = side
                    gt_out.attrs["gt_role"] = "validation_only"
                    gt_out.attrs["gt_source"] = (
                        "rigid-scene pseudo-GT from M3ED depth + camera pose"
                    )
                    gt_out.attrs["training_must_not_open_this_file"] = True
                    gt_out.attrs["sequence_length"] = S
                    gt_out.attrs["window_stride"] = window_stride
                    gt_out.attrs["num_queries"] = N

                    out.flush()
                    gt_out.flush()

                if not _m3ed_is_valid_train_output(temporary_path):
                    raise RuntimeError(
                        f"M3ED training output validation failed: "
                        f"{temporary_path}"
                    )
                if not _m3ed_is_valid_gt_output(temporary_gt_path):
                    raise RuntimeError(
                        f"M3ED validation-GT output validation failed: "
                        f"{temporary_gt_path}"
                    )

                os.replace(temporary_path, output_path)
                os.replace(temporary_gt_path, gt_output_path)
                print(
                    f"[M3ED SAVED] train={output_path} | "
                    f"validation_gt={gt_output_path}"
                )
            except Exception:
                for temporary in (
                    temporary_path,
                    temporary_gt_path,
                ):
                    if temporary.exists():
                        temporary.unlink()
                raise


def process_m3ed_dataset(config, args):
    # Static-scene testing shares reviewed depth/pose tracks and their exact
    # query times, including samples marked invisible outside the image.
    if config["common"].get("m3ed_task") == "static_tracking":
        # Share the reviewed window, rectification and recorded model history.
        # The annotation UI uses short exposure images at those query times.
        from create_m3ed_track_gt import prepare_tracking_representations
        report = prepare_tracking_representations(config, args)
        if not report or not any(row["status"] in ("prepared", "exists") for row in report):
            raise RuntimeError("No reviewed static-scene tracking samples; annotate and finalize first")
        return
    if config["common"].get("m3ed_task") == "dynamic_tracking":
        raise ValueError("Use m3ed_task: static_tracking for world-static scene point tracking")

    root = Path(config["common"]["dataset_path"])
    if not root.exists():
        raise FileNotFoundError(root)

    configured = config["common"].get("sequences")
    if configured:
        sequences = [root / str(name) for name in configured]
    else:
        sequences = sorted(
            path for path in root.iterdir() if path.is_dir()
        )

    sequences = [
        path
        for path in sequences
        if any(path.glob("*_data.h5"))
    ]
    if not sequences:
        raise RuntimeError(f"No M3ED sequences found under {root}")

    print(f"[M3ED] processing {len(sequences)} physical sequences")

    # Long M3ED HDF5 streams are I/O heavy. Parallel mode is supported, but
    # using a small worker count (e.g. 1-2) is strongly recommended.
    if args.parallel:
        with ProcessPoolExecutor(
            max_workers=args.num_workers
        ) as executor:
            futures = {
                executor.submit(
                    process_m3ed_sequence,
                    sequence,
                    config,
                    args,
                ): sequence
                for sequence in sequences
            }
            for future in tqdm(
                as_completed(futures), total=len(futures)
            ):
                sequence = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    print(
                        f"\n[M3ED ERROR] {sequence.name}: {exc}"
                    )
                    traceback.print_exc()
    else:
        for sequence in sequences:
            try:
                process_m3ed_sequence(
                    sequence, config, args
                )
            except Exception as exc:
                print(
                    f"\n[M3ED ERROR] {sequence.name}: {exc}"
                )
                traceback.print_exc()



def process_eds_dataset(config, args):
    """Process the entire EDS dataset."""
    rep_config = config['event_representation']
    rep_name = rep_config['representation_name']
    save_name = f'{rep_name}_{config["common"]["save_prefix"]}'
    converter = EventRepresentationFactory.create(rep_config)

    if not args.use_rectified:
        calib_path = 'config/misc/eds/calib.yaml'

        with open(calib_path, "r") as f:
            calib_data = yaml.safe_load(f)
            homography = homography_from_kalibr(calib_data)
            camera_matrix = kalibr_calib2camera_matrix('cam1', calib_data)
            distortion_coeffs = np.array(calib_data['cam1']['distortion_coeffs'])
    else:
        calib_data = camera_matrix = distortion_coeffs = homography = None

    if args.parallel:
        with mp.Pool(processes=args.num_workers) as pool:
            subsequence_args = [
                (subsequence_name, config, args, save_name, camera_matrix, distortion_coeffs, homography, converter)
                for subsequence_name in SUPPORTED_SEQUENCES_FEATURE_TRACKING['eds']
            ]

            pool.starmap(process_eds_subsequence, subsequence_args)
    else:
        for subsequence_name in SUPPORTED_SEQUENCES_FEATURE_TRACKING['eds']:
            process_eds_subsequence(subsequence_name, config, args, save_name, camera_matrix, 
                                  distortion_coeffs, homography, converter)

def process_ec_dataset(config, args):
    """Process the entire EC dataset."""
    rep_config = config['event_representation']
    converter = EventRepresentationFactory.create(rep_config)

    if args.parallel:
        with mp.Pool(processes=args.num_workers) as pool:
            subsequence_args = [
                (subsequence_name, config, converter)
                for subsequence_name in SUPPORTED_SEQUENCES_FEATURE_TRACKING['ec']
            ]

            pool.starmap(process_ec_subsequence, subsequence_args)
    else:
        for subsequence_name in SUPPORTED_SEQUENCES_FEATURE_TRACKING['ec']:
            process_ec_subsequence(subsequence_name, config, converter)

def process_event_kubric_dataset(config, args):
    """Process the EventKubric dataset."""
    rep_config = config['event_representation']
    rep_name = rep_config['representation_name']
    save_name = f'{rep_name}_{config["common"]["save_prefix"]}'
    create_time_inverted = config['common']['create_time_inverted']
    
    assert ('cready' in save_name) == create_time_inverted

    converter = EventRepresentationFactory.create(rep_config)
    dataset_path = config['common']['dataset_path']
    num_events = config['common']['num_events']
    seq_len = config['common']['sequence_length']

    print(f"Dataset path: {dataset_path}")
    print(f"Save name: {save_name}")
    print(f"Number of events: {num_events}")
    print(f"Sequence length: {seq_len}")
    print(f"Time inversion: {create_time_inverted}")

    dataset = sorted(os.listdir(dataset_path))

    process_func = partial(
        process_event_kubric_example,
        converter,
        dataset_path,
        save_name=save_name,
        num_events=num_events,
        seq_len=seq_len,
        rep_name=rep_name,
        rep_config=rep_config,
        create_time_inverted=create_time_inverted,
        debug=args.debug,
    )

    if args.parallel:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            future_to_example = {
                executor.submit(process_func, example_path): example_path
                for example_path in dataset
            }

            for future in tqdm(as_completed(future_to_example), total=len(future_to_example)):
                example_path = future_to_example[future]

                try:
                    future.result()
                except Exception as e:
                    print(f"\nError processing file {example_path}: {e}")
                    traceback.print_exc()

    else:
        for example_path in tqdm(dataset):
            try:
                process_func(example_path)
            except Exception as e:
                print(f"\nError processing file {example_path}: {e}")
                traceback.print_exc()


def process_evimo_dataset(config, args):
    """Process the EVIMO2 dataset."""
    num_events = config['common'].get('num_events', -1)
    repr_name = config['event_representation']['representation_name']
    save_name = f'{repr_name}_{config["common"]["save_prefix"]}'
    
    sample_paths = list(pd.read_csv(config['common']['sample_config'])['name'])
    sample_paths = [Path(config['common']['data_path']) / sample_path for sample_path in sample_paths]
    
    rep_config = config['event_representation']
    converter = EventRepresentationFactory.create(rep_config)
    
    if args.parallel:
        with mp.Pool(processes=args.num_workers) as pool:
            pool.starmap(process_evimo_example, 
                        [(converter, sample_path, num_events, save_name, repr_name) 
                        for sample_path in sample_paths])
    else:
        for sample_path in sample_paths:
            process_evimo_example(converter, sample_path, num_events, save_name, repr_name)

def process_e2d2_dataset(config, args):
    """Process the E2D2 dataset sequences."""    
    rep_config = config['event_representation']
    converter = EventRepresentationFactory.create(rep_config)
    data_root = Path(config['common']['data_root'])
    
    if 'sequences' in config['common'] and config['common']['sequences']:
        sequences = [data_root / seq for seq in config['common']['sequences']]
    else:
        sequences = [d for d in data_root.iterdir() if d.is_dir()]
    
    if not sequences:
        print(f"No sequences found in {data_root}")
        return
    
    print(f"Processing {len(sequences)} sequences for E2D2 dataset")

    if args.parallel:
        with mp.Pool(processes=args.num_workers) as pool:
            pool.starmap(process_e2d2_example, 
                        [(converter, sequence_path, config, args) 
                        for sequence_path in sequences])
    else:
        for sequence_path in sequences:
            process_e2d2_example(converter, sequence_path, config, args)

def main():
    """Main function to parse arguments and process datasets."""
    parser = argparse.ArgumentParser(description='Unified script for preprocessing event camera data')
    parser.add_argument('--config', type=str, required=True, 
                      help='Path to the config file')
    parser.add_argument('--dataset', type=str, required=True, 
                      choices=['eds', 'ec', 'event_kubric', 'evimo2', 'e2d2', 'm3ed'],
                      help='Which dataset to process')
    parser.add_argument('--use_rectified', action='store_true', 
                      help='Use rectified events (EDS dataset only)')
    parser.add_argument('--parallel', action='store_true',
                      help='Use parallel processing')
    parser.add_argument('--num_workers', type=int, default=32,
                      help='Number of worker processes for parallel processing')
    parser.add_argument('--debug', action='store_true',
                      help='Save debug visualizations (EventKubric dataset only)')
    parser.add_argument('--force', action='store_true',
                      help='Force recomputation of existing files')
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if 'common' not in config:
        config['common'] = {}
    if 'save_prefix' not in config['common']:
        config['common']['save_prefix'] = 'default'

    if 'event_representation' in config:
        config = propagate_config(config)

    if args.dataset == 'eds':
        process_eds_dataset(config, args)
    elif args.dataset == 'ec':
        process_ec_dataset(config, args)
    elif args.dataset == 'event_kubric':
        process_event_kubric_dataset(config, args)
    elif args.dataset == 'evimo2':
        process_evimo_dataset(config, args)
    elif args.dataset == 'e2d2':
        process_e2d2_dataset(config, args)
    elif args.dataset == 'm3ed':
        process_m3ed_dataset(config, args)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print('Processing completed successfully.')

if __name__ == "__main__":
    main()
