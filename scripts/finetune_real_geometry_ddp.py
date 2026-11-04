#!/usr/bin/env python3
"""
Weakly supervised SEPT fine-tuning on preprocessed M3ED.

TRAINING SIGNALS
----------------
The training loop NEVER reads depth-derived gt_trajectory/gt_visibility/gt_valid.
It uses only:
  * event representations,
  * event-only Shi-Tomasi query points,
  * calibrated camera intrinsics,
  * camera poses,
  * epipolar / pure-rotation geometry,
  * query-anchor consistency,
  * optional model-internal regularizers.

VALIDATION SIGNALS
------------------
Depth + pose rigid-scene pseudo ground truth generated during preprocessing is
loaded only by the validation Dataset and is used only under torch.no_grad().

Each physical M3ED sequence contributes two virtual TRAIN samples:
  <preprocessed_name>_left.h5
  <preprocessed_name>_right.h5
and two physically separate validation-only files:
  <preprocessed_name>_left_gt.h5
  <preprocessed_name>_right_gt.h5

Train/validation splitting is performed by PHYSICAL SEQUENCE, so left/right
views from the same recording can never leak across splits.
"""

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

from src.model.etap.sept_model import SEPT


@dataclasses.dataclass
class RealGeometrySample:
    voxels: torch.Tensor
    query_points: torch.Tensor
    poses: torch.Tensor
    timestamps: torch.Tensor
    intrinsics: torch.Tensor
    seq_name: object
    trajectory: Optional[torch.Tensor] = None
    visibility: Optional[torch.Tensor] = None
    valid: Optional[torch.Tensor] = None


def _normalize_event_representation(representation: torch.Tensor) -> torch.Tensor:
    mask = representation != 0
    count = mask.sum(dim=(0, 2, 3), keepdim=True).clamp_min(1)
    mean = (representation * mask).sum(
        dim=(0, 2, 3), keepdim=True
    ) / count
    var = (
        ((representation - mean).square() * mask).sum(
            dim=(0, 2, 3), keepdim=True
        )
        / count
    )
    std = torch.sqrt(var + 1e-8)
    return torch.where(
        mask,
        (representation - mean) / std,
        representation,
    )


def discover_physical_sequences(
    data_root: str,
    preprocessed_name: str,
    camera_sides: Sequence[str],
) -> List[str]:
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(root)

    names = []
    for sequence_path in sorted(
        p for p in root.iterdir() if p.is_dir()
    ):
        rep_dir = sequence_path / "event_representations"
        if any(
            (rep_dir / f"{preprocessed_name}_{side}.h5").exists()
            for side in camera_sides
        ):
            names.append(sequence_path.name)
    return names


def split_physical_sequences(
    names: Sequence[str],
    val_fraction: float,
    seed: int,
    explicit_val: Optional[Sequence[str]] = None,
):
    names = sorted(set(str(x) for x in names))
    if not names:
        raise RuntimeError("No preprocessed M3ED sequence was found")

    if explicit_val:
        val_set = set(str(x) for x in explicit_val)
        missing = sorted(val_set - set(names))
        if missing:
            raise ValueError(
                f"--val_sequences contains unknown sequences: {missing}"
            )
        train = [x for x in names if x not in val_set]
        val = [x for x in names if x in val_set]
    elif val_fraction <= 0 or len(names) < 2:
        train, val = names, []
    else:
        if not 0.0 < val_fraction < 1.0:
            raise ValueError(
                "--val_fraction must be in [0,1)"
            )
        shuffled = names.copy()
        random.Random(seed).shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_fraction)))
        n_val = min(n_val, len(shuffled) - 1)
        val_set = set(shuffled[:n_val])
        train = [x for x in names if x not in val_set]
        val = [x for x in names if x in val_set]

    if not train:
        raise RuntimeError("Training split is empty")
    return train, val


class M3EDWeakGeometryDataset(torch.utils.data.Dataset):
    """
    Dataset over preprocessed M3ED virtual left/right camera samples.

    When load_gt=False, gt_trajectory/gt_visibility/gt_valid are NEVER read.
    This provides a clean code-level separation between weak-supervision
    training and depth-derived validation.
    """

    def __init__(
        self,
        data_root: str,
        preprocessed_name: str,
        seq_len: int,
        traj_per_sample: int,
        camera_sides: Sequence[str],
        physical_sequences: Sequence[str],
        load_gt: bool,
        random_query_subset: bool,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.traj_per_sample = int(traj_per_sample)
        self.load_gt = bool(load_gt)
        self.random_query_subset = bool(random_query_subset)
        self.records = []
        self.samples = []

        root = Path(data_root)
        for sequence_name in physical_sequences:
            sequence_path = root / sequence_name
            for side in camera_sides:
                path = (
                    sequence_path
                    / "event_representations"
                    / f"{preprocessed_name}_{side}.h5"
                )
                if not path.exists():
                    continue

                with h5py.File(path, "r") as f:
                    required = (
                        "representations",
                        "timestamps",
                        "poses",
                        "intrinsics",
                        "window_starts",
                        "query_points",
                    )
                    missing = [key for key in required if key not in f]
                    if missing:
                        raise KeyError(
                            f"{path}: missing required datasets {missing}"
                        )

                    # Hard isolation: training H5 must not contain any
                    # depth-derived trajectory/visibility arrays.
                    forbidden = (
                        "gt_trajectory",
                        "gt_visibility",
                        "gt_valid",
                        "trajectory",
                        "visibility",
                        "valid",
                    )
                    leaked = [key for key in forbidden if key in f]
                    if leaked:
                        raise RuntimeError(
                            f"{path}: depth-derived GT leaked into training H5: "
                            f"{leaked}"
                        )

                    T, C, H, W = f["representations"].shape
                    timestamps_shape = f["timestamps"].shape
                    poses_shape = f["poses"].shape
                    query_shape = f["query_points"].shape
                    starts = np.asarray(
                        f["window_starts"][:], dtype=np.int64
                    )
                    K = np.asarray(
                        f["intrinsics"][:], dtype=np.float32
                    )
                    pose_convention = str(
                        f.attrs.get(
                            "pose_convention", "world_to_camera"
                        )
                    )
                    stored_seq_len = int(
                        f.attrs.get("sequence_length", self.seq_len)
                    )

                if timestamps_shape != (T,):
                    raise ValueError(
                        f"{path}: timestamps shape {timestamps_shape} != {(T,)}"
                    )
                if poses_shape != (T, 4, 4):
                    raise ValueError(
                        f"{path}: poses must be [T,4,4], got {poses_shape}"
                    )
                if K.shape != (3, 3):
                    raise ValueError(
                        f"{path}: intrinsics must be [3,3]"
                    )
                if query_shape[0] != len(starts) or query_shape[-1] != 3:
                    raise ValueError(
                        f"{path}: invalid query/window shape"
                    )
                if pose_convention != "world_to_camera":
                    raise ValueError(
                        f"{path}: expected world_to_camera poses, "
                        f"got {pose_convention!r}"
                    )
                if stored_seq_len != self.seq_len:
                    raise ValueError(
                        f"{path}: preprocessed sequence_length="
                        f"{stored_seq_len}, requested seq_len={self.seq_len}"
                    )
                if np.any(starts < 0) or np.any(
                    starts + self.seq_len > T
                ):
                    raise ValueError(
                        f"{path}: window_starts exceed representations"
                    )

                gt_path = path.with_name(
                    f"{preprocessed_name}_{side}_gt.h5"
                )
                if self.load_gt:
                    if not gt_path.exists():
                        raise FileNotFoundError(
                            f"Validation GT file not found: {gt_path}"
                        )
                    with h5py.File(gt_path, "r") as gt_f:
                        gt_required = (
                            "window_starts",
                            "query_points",
                            "gt_trajectory",
                            "gt_visibility",
                            "gt_valid",
                        )
                        gt_missing = [
                            key for key in gt_required if key not in gt_f
                        ]
                        if gt_missing:
                            raise KeyError(
                                f"{gt_path}: validation GT missing {gt_missing}"
                            )
                        gt_starts = np.asarray(
                            gt_f["window_starts"][:], dtype=np.int64
                        )
                        if not np.array_equal(gt_starts, starts):
                            raise ValueError(
                                f"{gt_path}: GT window_starts do not match "
                                f"training H5"
                            )
                        if gt_f["query_points"].shape != query_shape:
                            raise ValueError(
                                f"{gt_path}: GT query shape does not match "
                                f"training H5"
                            )

                record_index = len(self.records)
                self.records.append(
                    {
                        "path": path,
                        "gt_path": gt_path,
                        "base_name": str(sequence_name),
                        "side": side,
                        "channels": int(C),
                        "height": int(H),
                        "width": int(W),
                        "num_queries": int(query_shape[1]),
                        "window_starts": starts,
                    }
                )
                self.samples.extend(
                    (record_index, window_index)
                    for window_index in range(len(starts))
                )

        if not self.records:
            raise RuntimeError(
                "No left/right M3ED virtual sample matched the requested split"
            )
        if not self.samples:
            raise RuntimeError("No M3ED windows are available")

        channels = {r["channels"] for r in self.records}
        resolutions = {
            (r["height"], r["width"]) for r in self.records
        }
        if len(channels) != 1:
            raise ValueError(
                f"All M3ED virtual samples need the same channels, got {channels}"
            )
        if len(resolutions) != 1:
            raise ValueError(
                "All M3ED virtual samples need the same output resolution; "
                f"got {resolutions}"
            )

        self.num_channels = channels.pop()
        self.resolution = resolutions.pop()

    def __len__(self):
        return len(self.samples)

    def _query_indices(self, total: int):
        if total < 1:
            raise RuntimeError("Preprocessed window contains no query")
        n = self.traj_per_sample
        if total >= n:
            if self.random_query_subset:
                return torch.randperm(total)[:n].numpy()
            return np.arange(n, dtype=np.int64)

        base = np.arange(total, dtype=np.int64)
        repeats = (n + total - 1) // total
        return np.tile(base, repeats)[:n]

    def __getitem__(self, index):
        record_index, window_index = self.samples[index]
        record = self.records[record_index]
        start = int(record["window_starts"][window_index])
        end = start + self.seq_len

        with h5py.File(record["path"], "r") as f:
            representation = np.asarray(
                f["representations"][start:end],
                dtype=np.float32,
            )
            timestamps = np.asarray(
                f["timestamps"][start:end],
                dtype=np.float64,
            )
            poses = np.asarray(
                f["poses"][start:end],
                dtype=np.float32,
            )
            intrinsics = np.asarray(
                f["intrinsics"][:],
                dtype=np.float32,
            )
            all_queries = np.asarray(
                f["query_points"][window_index],
                dtype=np.float32,
            )

            selected = self._query_indices(len(all_queries))
            queries = all_queries[selected]

            trajectory = visibility = valid = None

        if self.load_gt:
            # Validation-only branch. Training never opens the *_gt.h5 file.
            with h5py.File(record["gt_path"], "r") as gt_f:
                gt_queries = np.asarray(
                    gt_f["query_points"][window_index],
                    dtype=np.float32,
                )
                # The validation labels must correspond exactly to the same
                # event-only query coordinates stored in the training H5.
                if not np.allclose(
                    gt_queries, all_queries, rtol=0.0, atol=1e-5
                ):
                    raise RuntimeError(
                        f"{record['gt_path']}: query points do not match "
                        f"{record['path']}"
                    )
                trajectory = np.asarray(
                    gt_f["gt_trajectory"][window_index],
                    dtype=np.float32,
                )[:, selected]
                visibility = np.asarray(
                    gt_f["gt_visibility"][window_index],
                    dtype=np.uint8,
                )[:, selected]
                valid = np.asarray(
                    gt_f["gt_valid"][window_index],
                    dtype=np.uint8,
                )[:, selected]

        voxels = torch.from_numpy(representation)
        voxels = _normalize_event_representation(voxels)

        timestamps = timestamps - timestamps[0]
        sample_name = (
            f"{record['base_name']}::{record['side']}::"
            f"window{window_index:06d}"
        )

        return RealGeometrySample(
            voxels=voxels,
            query_points=torch.from_numpy(queries),
            poses=torch.from_numpy(poses),
            timestamps=torch.from_numpy(timestamps),
            intrinsics=torch.from_numpy(intrinsics),
            seq_name=sample_name,
            trajectory=(
                torch.from_numpy(trajectory)
                if trajectory is not None
                else None
            ),
            visibility=(
                torch.from_numpy(visibility.astype(np.bool_))
                if visibility is not None
                else None
            ),
            valid=(
                torch.from_numpy(valid.astype(np.bool_))
                if valid is not None
                else None
            ),
        )


def collate_real(batch: List[RealGeometrySample]) -> RealGeometrySample:
    def maybe_stack(name):
        values = [getattr(item, name) for item in batch]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise RuntimeError(
                f"Mixed None/non-None values for {name}"
            )
        return torch.stack(values, dim=0)

    return RealGeometrySample(
        voxels=torch.stack([b.voxels for b in batch], dim=0),
        query_points=torch.stack(
            [b.query_points for b in batch], dim=0
        ),
        poses=torch.stack([b.poses for b in batch], dim=0),
        timestamps=torch.stack(
            [b.timestamps for b in batch], dim=0
        ),
        intrinsics=torch.stack(
            [b.intrinsics for b in batch], dim=0
        ),
        seq_name=[b.seq_name for b in batch],
        trajectory=maybe_stack("trajectory"),
        visibility=maybe_stack("visibility"),
        valid=maybe_stack("valid"),
    )


def move_to_device(sample, device):
    for field in dataclasses.fields(sample):
        value = getattr(sample, field.name)
        if torch.is_tensor(value):
            setattr(
                sample,
                field.name,
                value.to(device, non_blocking=True),
            )
    return sample


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL distributed training requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")

    device = torch.device(
        f"cuda:{local_rank}"
        if torch.cuda.is_available()
        else "cpu"
    )
    rank = dist.get_rank() if distributed else 0
    return distributed, rank, local_rank, world_size, device


def cleanup_distributed(distributed):
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def reduce_sum(value, distributed):
    value = value.detach().clone()
    if distributed:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def reduce_mean(value, distributed):
    value = reduce_sum(value, distributed)
    if distributed:
        value /= dist.get_world_size()
    return value


def _invert_rigid(transform):
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3:4]
    inverse = torch.zeros_like(transform)
    inverse[..., :3, :3] = rotation.transpose(-1, -2)
    inverse[..., :3, 3:4] = (
        -rotation.transpose(-1, -2) @ translation
    )
    inverse[..., 3, 3] = 1.0
    return inverse


def _skew(vector):
    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [zero, -z, y, z, zero, -x, -y, x, zero],
        dim=-1,
    ).reshape(vector.shape[:-1] + (3, 3))


def compute_epipolar_loss(
    output,
    queries,
    poses,
    intrinsics,
    min_baseline=1e-4,
    min_rotation=1e-4,
    charbonnier=1e-3,
    max_distance=10.0,
    image_size=None,
):
    """
    Weak geometric supervision for M3ED C_t_T_C_0 poses.

    Epipolar translation cases supply one scalar correspondence constraint.
    Near-pure-rotation cases use the depth-independent rotational warp.
    """
    coords = output["coords_predicted"].float()
    queries = queries.float()
    poses = poses.float()
    intrinsics = intrinsics.float()

    B, T, N, _ = coords.shape
    query_frames = queries[..., 0].long().clamp(0, T - 1)
    source_xy = queries[..., 1:]
    batch_indices = torch.arange(
        B, device=coords.device
    )[:, None]
    source_pose = poses[batch_indices, query_frames]

    if intrinsics.ndim == 3:
        source_K = intrinsics[:, None].expand(
            -1, N, -1, -1
        )
    elif intrinsics.ndim == 4:
        source_K = intrinsics[
            batch_indices, query_frames
        ]
    else:
        raise ValueError(
            "intrinsics must be [B,3,3] or [B,T,3,3]"
        )

    total = coords.sum() * 0.0
    valid_count = coords.new_zeros(())
    rotation_total = coords.sum() * 0.0
    rotation_count = coords.new_zeros(())

    ones = torch.ones(
        (B, N, 1),
        device=coords.device,
        dtype=coords.dtype,
    )
    x_source = torch.cat([source_xy, ones], dim=-1)

    for target_index in range(T):
        target_pose = poses[:, target_index, None].expand(
            -1, N, -1, -1
        )

        # Poses are C_t_T_C_0: target camera <- source camera.
        relative = target_pose @ _invert_rigid(source_pose)
        rotation = relative[..., :3, :3]
        translation = relative[..., :3, 3]
        baseline = torch.linalg.vector_norm(
            translation, dim=-1
        )

        if intrinsics.ndim == 3:
            target_K = intrinsics[:, None].expand(
                -1, N, -1, -1
            )
        else:
            target_K = intrinsics[
                :, target_index, None
            ].expand(-1, N, -1, -1)

        x_target = torch.cat(
            [coords[:, target_index], ones], dim=-1
        )

        # -------------------------------------------------------------
        # Translation / general motion: Sampson epipolar distance.
        # -------------------------------------------------------------
        essential = _skew(translation) @ rotation
        fundamental = (
            torch.linalg.inv(target_K).transpose(-1, -2)
            @ essential
            @ torch.linalg.inv(source_K)
        )
        Fx = (
            fundamental @ x_source.unsqueeze(-1)
        ).squeeze(-1)
        Ftx = (
            fundamental.transpose(-1, -2)
            @ x_target.unsqueeze(-1)
        ).squeeze(-1)
        residual = (x_target * Fx).sum(dim=-1)
        denom = (
            Fx[..., 0].square()
            + Fx[..., 1].square()
            + Ftx[..., 0].square()
            + Ftx[..., 1].square()
        ).clamp_min(1e-8)
        sampson_squared = residual.square() / denom
        distance = (
            torch.sqrt(sampson_squared + charbonnier**2)
            - charbonnier
        )
        if max_distance > 0:
            distance = max_distance * torch.log1p(
                distance / max_distance
            )

        valid_epi = (
            (query_frames != target_index)
            & (baseline >= min_baseline)
        )

        if image_size is not None:
            height, width = image_size
            xy_detached = coords[:, target_index].detach()
            valid_epi = (
                valid_epi
                & (xy_detached[..., 0] >= 0)
                & (xy_detached[..., 0] < width)
                & (xy_detached[..., 1] >= 0)
                & (xy_detached[..., 1] < height)
            )

        total = total + (
            distance * valid_epi.to(distance.dtype)
        ).sum()
        valid_count = valid_count + valid_epi.sum()

        # -------------------------------------------------------------
        # Near-pure rotation: exact depth-independent image warp.
        # -------------------------------------------------------------
        source_ray = (
            torch.linalg.inv(source_K)
            @ x_source.unsqueeze(-1)
        ).squeeze(-1)
        rotated_ray = (
            rotation @ source_ray.unsqueeze(-1)
        ).squeeze(-1)
        projected = (
            target_K @ rotated_ray.unsqueeze(-1)
        ).squeeze(-1)
        projected_xy = (
            projected[..., :2]
            / projected[..., 2:3].clamp_min(1e-8)
        )

        rot_error = (
            torch.sqrt(
                (
                    x_target[..., :2] - projected_xy
                ).square().sum(dim=-1)
                + charbonnier**2
            )
            - charbonnier
        )
        trace = rotation.diagonal(
            dim1=-2, dim2=-1
        ).sum(dim=-1)
        rot_angle = torch.acos(
            ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
        )

        valid_rot = (
            (query_frames != target_index)
            & (baseline < min_baseline)
            & (rot_angle >= min_rotation)
            & (projected[..., 2] > 1e-6)
        )
        if image_size is not None:
            height, width = image_size
            xy_detached = coords[:, target_index].detach()
            valid_rot = (
                valid_rot
                & (xy_detached[..., 0] >= 0)
                & (xy_detached[..., 0] < width)
                & (xy_detached[..., 1] >= 0)
                & (xy_detached[..., 1] < height)
            )

        rotation_total = rotation_total + (
            rot_error * valid_rot.to(rot_error.dtype)
        ).sum()
        rotation_count = rotation_count + valid_rot.sum()

    return {
        "loss": total / valid_count.clamp_min(1.0),
        "valid_pairs": valid_count.detach(),
        "rotation_loss": (
            rotation_total / rotation_count.clamp_min(1.0)
        ),
        "rotation_pairs": rotation_count.detach(),
    }


def compute_query_anchor_loss(
    output, queries, charbonnier=1e-3
):
    """
    This is not external supervision: the query coordinate is observed input.
    It only prevents the predicted track from drifting at its own query frame.
    """
    coords = output["coords_predicted"].float()
    queries = queries.float()
    B, T, N, _ = coords.shape
    query_frames = queries[..., 0].long().clamp(0, T - 1)
    batch_indices = torch.arange(
        B, device=coords.device
    )[:, None]
    track_indices = torch.arange(
        N, device=coords.device
    )[None]
    predicted_source = coords[
        batch_indices, query_frames, track_indices
    ]
    return (
        torch.sqrt(
            (
                predicted_source - queries[..., 1:]
            ).square().sum(dim=-1)
            + charbonnier**2
        )
        - charbonnier
    ).mean()


def get_scalar(output, key, reference):
    value = output.get(key)
    if value is None:
        return reference.new_zeros(())
    if not torch.is_tensor(value):
        value = reference.new_tensor(value)
    return value.float().mean().reshape(())


@torch.no_grad()
def validate(model, loader, device, args, distributed):
    model.eval()

    visible_epe_sum = torch.tensor(0.0, device=device)
    visible_count = torch.tensor(0.0, device=device)
    occluded_epe_sum = torch.tensor(0.0, device=device)
    occluded_count = torch.tensor(0.0, device=device)
    pck3_sum = torch.tensor(0.0, device=device)
    pck5_sum = torch.tensor(0.0, device=device)
    vis_correct = torch.tensor(0.0, device=device)
    vis_count = torch.tensor(0.0, device=device)

    side_stats = {
        side: {
            "epe_sum": torch.tensor(0.0, device=device),
            "count": torch.tensor(0.0, device=device),
            "pck3": torch.tensor(0.0, device=device),
            "pck5": torch.tensor(0.0, device=device),
        }
        for side in ("left", "right")
    }

    for sample in loader:
        sample = move_to_device(sample, device)
        if (
            sample.trajectory is None
            or sample.visibility is None
            or sample.valid is None
        ):
            raise RuntimeError(
                "Validation loader was created without validation GT"
            )

        output = model(
            sample.voxels,
            sample.query_points,
            iters=args.iters,
            is_train=False,
        )
        coords = output["coords_predicted"].float()
        pred_vis = output["vis_predicted"].float()

        gt = sample.trajectory.float()
        valid = sample.valid.bool()
        visible = sample.visibility.bool() & valid
        occluded = (~sample.visibility.bool()) & valid

        epe = torch.linalg.vector_norm(
            coords - gt, dim=-1
        )

        visible_epe_sum += (
            epe * visible.float()
        ).sum()
        visible_count += visible.float().sum()
        occluded_epe_sum += (
            epe * occluded.float()
        ).sum()
        occluded_count += occluded.float().sum()

        pck3_sum += (
            (epe < 3.0) & visible
        ).float().sum()
        pck5_sum += (
            (epe < 5.0) & visible
        ).float().sum()

        vis_correct += (
            ((pred_vis > 0.5) == sample.visibility.bool())
            & valid
        ).float().sum()
        vis_count += valid.float().sum()

        # Report camera-wise tracking metrics as well.  The two views are
        # distinct virtual samples, but never split across physical sequences.
        for batch_index, sample_name in enumerate(sample.seq_name):
            side = (
                "left"
                if "::left::" in str(sample_name)
                else "right"
                if "::right::" in str(sample_name)
                else None
            )
            if side is None:
                continue
            side_visible = visible[batch_index]
            side_epe = epe[batch_index]
            side_stats[side]["epe_sum"] += (
                side_epe * side_visible.float()
            ).sum()
            side_stats[side]["count"] += side_visible.float().sum()
            side_stats[side]["pck3"] += (
                (side_epe < 3.0) & side_visible
            ).float().sum()
            side_stats[side]["pck5"] += (
                (side_epe < 5.0) & side_visible
            ).float().sum()

    values = [
        visible_epe_sum,
        visible_count,
        occluded_epe_sum,
        occluded_count,
        pck3_sum,
        pck5_sum,
        vis_correct,
        vis_count,
    ]
    values = [
        reduce_sum(v, distributed) for v in values
    ]
    (
        visible_epe_sum,
        visible_count,
        occluded_epe_sum,
        occluded_count,
        pck3_sum,
        pck5_sum,
        vis_correct,
        vis_count,
    ) = values

    for side in side_stats:
        for key in side_stats[side]:
            side_stats[side][key] = reduce_sum(
                side_stats[side][key], distributed
            )

    model.train()
    result = {
        "epe_visible": float(
            (
                visible_epe_sum
                / visible_count.clamp_min(1)
            ).item()
        ),
        "epe_occluded": float(
            (
                occluded_epe_sum
                / occluded_count.clamp_min(1)
            ).item()
        ),
        "pck3": float(
            (
                pck3_sum / visible_count.clamp_min(1)
            ).item()
        ),
        "pck5": float(
            (
                pck5_sum / visible_count.clamp_min(1)
            ).item()
        ),
        "vis_acc": float(
            (
                vis_correct / vis_count.clamp_min(1)
            ).item()
        ),
        "visible_points": int(visible_count.item()),
        "occluded_points": int(occluded_count.item()),
    }

    for side in ("left", "right"):
        count = side_stats[side]["count"].clamp_min(1)
        result[f"epe_{side}"] = float(
            (side_stats[side]["epe_sum"] / count).item()
        )
        result[f"pck3_{side}"] = float(
            (side_stats[side]["pck3"] / count).item()
        )
        result[f"pck5_{side}"] = float(
            (side_stats[side]["pck5"] / count).item()
        )
        result[f"count_{side}"] = int(
            side_stats[side]["count"].item()
        )

    return result


def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    step,
    args,
    rank,
    best_epe=float("inf"),
    split_manifest=None,
):
    if not is_main_process(rank):
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = model.module if isinstance(model, DDP) else model
    torch.save(
        {
            "model_name": "SEPT",
            "step": int(step),
            "model": m.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": (
                scaler.state_dict()
                if scaler is not None
                else None
            ),
            "args": vars(args),
            "best_epe": float(best_epe),
            "split_manifest": split_manifest,
            "supervision": "epipolar_pose_only",
            "depth_used_for_training": False,
        },
        path,
    )
    print(
        f"[rank 0] saved checkpoint: {path}",
        flush=True,
    )


def load_resume(
    path,
    model,
    optimizer,
    scaler,
    map_location="cpu",
):
    checkpoint = torch.load(path, map_location=map_location)
    m = model.module if isinstance(model, DDP) else model
    m.load_state_dict(checkpoint["model"], strict=True)

    if checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])

    return (
        int(checkpoint.get("step", 0)),
        float(checkpoint.get("best_epe", float("inf"))),
    )


def load_pretrained(path, model, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state = checkpoint["model"]
    elif (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    normalized = {}
    for key, value in state.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        normalized[new_key] = value

    current = model.state_dict()
    compatible = {}
    shape_mismatch = []
    for key, value in normalized.items():
        if key in current:
            if current[key].shape == value.shape:
                compatible[key] = value
            else:
                shape_mismatch.append(
                    (
                        key,
                        tuple(value.shape),
                        tuple(current[key].shape),
                    )
                )

    if not compatible:
        raise RuntimeError(
            f"No compatible model parameter found in {path}"
        )

    incompatible = model.load_state_dict(
        compatible, strict=False
    )
    loaded_ratio = len(compatible) / max(len(current), 1)

    print(
        f"Initialized from {path}: loaded={len(compatible)}/"
        f"{len(current)} ({100*loaded_ratio:.1f}%), "
        f"missing={len(incompatible.missing_keys)}, "
        f"shape_mismatch={len(shape_mismatch)}",
        flush=True,
    )
    for key, src, dst in shape_mismatch[:20]:
        print(
            f"  shape mismatch: {key}: checkpoint={src}, current={dst}",
            flush=True,
        )

    critical_prefixes = (
        "fnet.",
        "updateformer.",
        "track_feat_updater.",
    )
    for prefix in critical_prefixes:
        expected = [
            key for key in current if key.startswith(prefix)
        ]
        loaded = [
            key for key in compatible if key.startswith(prefix)
        ]
        if expected and len(loaded) != len(expected):
            print(
                f"WARNING: only {len(loaded)}/{len(expected)} "
                f"parameters loaded for critical module {prefix}",
                flush=True,
            )


def cosine_lr(
    step,
    max_steps,
    base_lr,
    min_lr,
    warmup_steps,
):
    if warmup_steps > 0 and step < warmup_steps:
        alpha = (step + 1) / float(warmup_steps)
        return base_lr * alpha
    denom = max(max_steps - warmup_steps, 1)
    progress = min(
        max((step - warmup_steps) / denom, 0.0),
        1.0,
    )
    return min_lr + 0.5 * (
        base_lr - min_lr
    ) * (1.0 + math.cos(math.pi * progress))


def parse_csv(value):
    if value is None or str(value).strip() == "":
        return []
    return [
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    ]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--real_root", required=True)
    p.add_argument(
        "--preprocessed_name",
        default="event_stack_v1",
        help=(
            "Base preprocessing name. Files are expected as "
            "<name>_left.h5 and <name>_right.h5."
        ),
    )
    p.add_argument(
        "--camera_sides",
        default="left,right",
        help="Comma-separated subset of left,right.",
    )
    p.add_argument(
        "--val_sequences",
        default="",
        help=(
            "Optional comma-separated PHYSICAL sequence names. "
            "Both left/right views stay in the same split."
        ),
    )
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--split_seed", type=int, default=0)

    p.add_argument(
        "--output_dir",
        default="outputs/sept_m3ed_weak_geometry",
    )
    p.add_argument("--pretrained", default=None)
    p.add_argument("--resume", default=None)

    p.add_argument("--seq_len", type=int, default=24)
    p.add_argument("--traj_per_sample", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)

    p.add_argument("--window_len", type=int, default=8)
    p.add_argument(
        "--stride",
        type=int,
        default=4,
        help="SEPT feature-map downsampling factor.",
    )
    p.add_argument("--iters", type=int, default=4)

    p.add_argument(
        "--use-event-weighting",
        "--use_event_weighting",
        dest="use_event_weighting",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument("--event_weight_hidden", type=int, default=8)
    p.add_argument(
        "--event_weight_downsample", type=int, default=4
    )
    p.add_argument(
        "--event_weight_strength", type=float, default=1.0
    )
    p.add_argument(
        "--event-weight-normalize",
        "--event_weight_normalize",
        dest="event_weight_normalize",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--event_weight_reg_weight",
        type=float,
        default=1e-3,
    )

    p.add_argument(
        "--use-marginalized-prior",
        "--use_marginalized_prior",
        dest="use_marginalized_prior",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument("--marginal_obs_weight", type=float, default=1.0)
    p.add_argument(
        "--marginal_smooth_weight", type=float, default=1.0
    )
    p.add_argument(
        "--marginal_update_weight", type=float, default=0.25
    )
    p.add_argument(
        "--marginal_confidence_floor", type=float, default=0.10
    )
    p.add_argument(
        "--marginal-detach-state",
        "--marginal_detach_state",
        dest="marginal_detach_state",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--marginal-velocity-init",
        "--marginal_velocity_init",
        dest="marginal_velocity_init",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--marginal_velocity_clip", type=float, default=4.0
    )
    p.add_argument(
        "--marginal-feature-memory",
        "--marginal_feature_memory",
        dest="marginal_feature_memory",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument(
        "--marginal_prior_reg_weight",
        type=float,
        default=0.0,
    )

    p.add_argument(
        "--epipolar_loss_weight", type=float, default=1.0
    )
    p.add_argument(
        "--rotation_loss_weight", type=float, default=1.0
    )
    p.add_argument(
        "--query_anchor_weight", type=float, default=1.0
    )
    p.add_argument(
        "--epipolar_min_baseline", type=float, default=1e-4
    )
    p.add_argument(
        "--rotation_min_angle", type=float, default=1e-4
    )
    p.add_argument(
        "--epipolar_charbonnier", type=float, default=1e-3
    )
    p.add_argument(
        "--epipolar_max_distance", type=float, default=10.0
    )

    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_steps", type=int, default=20000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument(
        "--amp",
        choices=["none", "fp16", "bf16"],
        default="bf16",
    )
    p.add_argument("--clip_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)

    return p.parse_args()


def validate_args(args):
    if args.resume and args.pretrained:
        raise ValueError(
            "Use --resume or --pretrained, not both"
        )
    if not args.resume and not args.pretrained:
        raise ValueError(
            "Fine-tuning requires --pretrained, or --resume"
        )
    if args.seq_len < 2:
        raise ValueError("--seq_len must be >= 2")
    if args.window_len < 2:
        raise ValueError("--window_len must be >= 2")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.traj_per_sample < 1:
        raise ValueError("--traj_per_sample must be >= 1")
    if not 0 <= args.val_fraction < 1:
        raise ValueError("--val_fraction must be in [0,1)")
    if args.lr <= 0 or args.min_lr < 0 or args.min_lr > args.lr:
        raise ValueError("Invalid learning rates")
    if args.max_steps < 1:
        raise ValueError("--max_steps must be >= 1")


def make_loader(
    dataset,
    batch_size,
    sampler,
    workers,
    shuffle,
    drop_last,
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(shuffle and sampler is None),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        collate_fn=collate_real,
        persistent_workers=workers > 0,
    )


def main():
    args = parse_args()
    validate_args(args)

    camera_sides = parse_csv(args.camera_sides)
    if not camera_sides:
        raise ValueError("--camera_sides is empty")
    if any(side not in ("left", "right") for side in camera_sides):
        raise ValueError(
            "--camera_sides may contain only left,right"
        )

    distributed, rank, local_rank, world_size, device = (
        init_distributed()
    )
    try:
        seed = args.seed + rank
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        physical = discover_physical_sequences(
            args.real_root,
            args.preprocessed_name,
            camera_sides,
        )
        train_names, val_names = split_physical_sequences(
            physical,
            args.val_fraction,
            args.split_seed,
            explicit_val=parse_csv(args.val_sequences),
        )

        split_manifest = {
            "physical_train": train_names,
            "physical_val": val_names,
            "camera_sides": camera_sides,
            "important": (
                "left/right views of each physical sequence are kept "
                "in the same split"
            ),
        }

        train_ds = M3EDWeakGeometryDataset(
            data_root=args.real_root,
            preprocessed_name=args.preprocessed_name,
            seq_len=args.seq_len,
            traj_per_sample=args.traj_per_sample,
            camera_sides=camera_sides,
            physical_sequences=train_names,
            load_gt=False,  # CRITICAL: no depth-derived data in training.
            random_query_subset=True,
        )

        val_ds = (
            M3EDWeakGeometryDataset(
                data_root=args.real_root,
                preprocessed_name=args.preprocessed_name,
                seq_len=args.seq_len,
                traj_per_sample=args.traj_per_sample,
                camera_sides=camera_sides,
                physical_sequences=val_names,
                load_gt=True,  # Validation-only depth-derived pseudo GT.
                random_query_subset=False,
            )
            if val_names
            else None
        )

        H, W = train_ds.resolution
        if H % args.stride != 0 or W % args.stride != 0:
            raise ValueError(
                f"Preprocessed resolution {H}x{W} must be divisible "
                f"by SEPT stride={args.stride}"
            )

        if val_ds is not None:
            if (
                val_ds.resolution != train_ds.resolution
                or val_ds.num_channels != train_ds.num_channels
            ):
                raise ValueError(
                    "Train/val representation shapes differ"
                )

        train_sampler = (
            DistributedSampler(
                train_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=True,
            )
            if distributed
            else None
        )
        val_sampler = (
            DistributedSampler(
                val_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
            if distributed and val_ds is not None
            else None
        )

        train_loader = make_loader(
            train_ds,
            args.batch_size,
            train_sampler,
            args.num_workers,
            shuffle=True,
            drop_last=True,
        )
        val_loader = (
            make_loader(
                val_ds,
                args.batch_size,
                val_sampler,
                max(0, args.num_workers // 2),
                shuffle=False,
                drop_last=False,
            )
            if val_ds is not None
            else None
        )

        model = SEPT(
            window_len=args.window_len,
            stride=args.stride,
            model_resolution=(H, W),
            num_in_channels=train_ds.num_channels,
            cache_features=False,
            use_event_weighting=args.use_event_weighting,
            event_weight_hidden=args.event_weight_hidden,
            event_weight_downsample=args.event_weight_downsample,
            event_weight_strength=args.event_weight_strength,
            event_weight_normalize=args.event_weight_normalize,
            use_marginalized_prior=args.use_marginalized_prior,
            marginal_obs_weight=args.marginal_obs_weight,
            marginal_smooth_weight=args.marginal_smooth_weight,
            marginal_update_weight=args.marginal_update_weight,
            marginal_confidence_floor=args.marginal_confidence_floor,
            marginal_detach_state=args.marginal_detach_state,
            marginal_velocity_init=args.marginal_velocity_init,
            marginal_velocity_clip=args.marginal_velocity_clip,
            marginal_feature_memory=args.marginal_feature_memory,
        ).to(device)

        if args.pretrained:
            load_pretrained(
                args.pretrained, model, map_location=device
            ) 

            # ============================================================
            # Freeze visibility prediction head.
            # All other modules are fine-tuned on real event data.
            # ============================================================

            for param in model.vis_predictor.parameters():
                param.requires_grad = False

            if is_main_process(rank):
                print("========== Fine-tuning configuration ==========")

                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(
                    p.numel() for p in model.parameters()
                    if p.requires_grad
                )
                frozen_params = sum(
                    p.numel() for p in model.parameters()
                    if not p.requires_grad
                )

                print(f"Total params:     {total_params:,}")
                print(f"Trainable params: {trainable_params:,}")
                print(f"Frozen params:    {frozen_params:,}")

                print("Frozen visibility parameters:")
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        print(f"  {name}: {tuple(param.shape)}")

        if distributed:
            # Visibility is not directly supervised by the weak geometry loss.
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
            )

        optimizer = torch.optim.AdamW(
            [
                p for p in model.parameters()
                if p.requires_grad
            ],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        amp_enabled = (
            args.amp != "none" and device.type == "cuda"
        )
        amp_dtype = (
            torch.float16
            if args.amp == "fp16"
            else torch.bfloat16
        )
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(
                args.amp == "fp16"
                and device.type == "cuda"
            ),
        )

        global_step = 0
        best_epe = float("inf")
        if args.resume:
            global_step, best_epe = load_resume(
                args.resume,
                model,
                optimizer,
                scaler,
                map_location=device,
            )

        if is_main_process(rank):
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            with (
                output_dir / "split_manifest.json"
            ).open("w", encoding="utf-8") as f:
                json.dump(
                    split_manifest,
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            pixel_ratio = (
                H * W / float(512 * 512)
            )
            print(
                "========== M3ED weak-geometry SEPT fine-tuning =========="
            )
            print(
                f"physical train={len(train_names)} "
                f"val={len(val_names)} | "
                f"virtual train records={len(train_ds.records)} | "
                f"train windows={len(train_ds)}"
            )
            print(
                f"resolution={H}x{W}, channels={train_ds.num_channels}, "
                f"pixel area vs 512x512={pixel_ratio:.3f}x"
            )
            print(
                "TRAIN DEPTH ACCESS: DISABLED by Dataset(load_gt=False)"
            )
            print(
                "TRAIN SIGNAL: epipolar + pure-rotation + query-anchor "
                "+ optional model-internal regularizers"
            )

        model.train()
        iterator = iter(train_loader)
        epoch = 0
        start_time = time.time()

        while global_step < args.max_steps:
            try:
                sample = next(iterator)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                iterator = iter(train_loader)
                sample = next(iterator)

            sample = move_to_device(sample, device)
            if (
                sample.trajectory is not None
                or sample.visibility is not None
                or sample.valid is not None
            ):
                raise RuntimeError(
                    "Depth-derived GT unexpectedly entered the training batch"
                )

            current_lr = cosine_lr(
                global_step,
                args.max_steps,
                args.lr,
                args.min_lr,
                args.warmup_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=amp_enabled,
                dtype=amp_dtype,
            ):
                output = model(
                    sample.voxels,
                    sample.query_points,
                    iters=args.iters,
                    is_train=False,
                )

            # Keep calibrated epipolar geometry in float32.
            with torch.amp.autocast(
                device_type=device.type,
                enabled=False,
            ):
                geometry = compute_epipolar_loss(
                    output=output,
                    queries=sample.query_points,
                    poses=sample.poses,
                    intrinsics=sample.intrinsics,
                    min_baseline=args.epipolar_min_baseline,
                    min_rotation=args.rotation_min_angle,
                    charbonnier=args.epipolar_charbonnier,
                    max_distance=args.epipolar_max_distance,
                    image_size=(H, W),
                )
                anchor = compute_query_anchor_loss(
                    output,
                    sample.query_points,
                    charbonnier=args.epipolar_charbonnier,
                )

            event_reg = get_scalar(
                output, "event_weight_reg", sample.voxels
            )
            marginal_reg = get_scalar(
                output, "marginal_prior_reg", sample.voxels
            )

            loss = (
                args.epipolar_loss_weight * geometry["loss"]
                + args.rotation_loss_weight
                * geometry["rotation_loss"]
                + args.query_anchor_weight * anchor
                + args.event_weight_reg_weight * event_reg
                + args.marginal_prior_reg_weight
                * marginal_reg
            )

            if not torch.isfinite(loss):
                if is_main_process(rank):
                    print(
                        f"[NON-FINITE] step={global_step} "
                        f"loss={loss.detach().float().item()}"
                    )
                optimizer.zero_grad(set_to_none=True)
                continue

            if (
                args.amp == "fp16"
                and device.type == "cuda"
            ):
                scaler.scale(loss).backward()
                if args.clip_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.clip_grad_norm,
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.clip_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.clip_grad_norm,
                    )
                optimizer.step()

            global_step += 1

            if global_step % args.log_every == 0:
                stats = {
                    "loss": reduce_mean(
                        loss.detach().float(), distributed
                    ),
                    "epi": reduce_mean(
                        geometry["loss"].float(), distributed
                    ),
                    "pairs": reduce_mean(
                        geometry["valid_pairs"].float(),
                        distributed,
                    ),
                    "rot": reduce_mean(
                        geometry["rotation_loss"].float(),
                        distributed,
                    ),
                    "rot_pairs": reduce_mean(
                        geometry["rotation_pairs"].float(),
                        distributed,
                    ),
                    "anchor": reduce_mean(
                        anchor.detach().float(), distributed
                    ),
                    "event_reg": reduce_mean(
                        event_reg.detach().float(), distributed
                    ),
                    "marginal_reg": reduce_mean(
                        marginal_reg.detach().float(),
                        distributed,
                    ),
                }
                if is_main_process(rank):
                    print(
                        f"[TRAIN] step {global_step:07d} | "
                        f"loss {stats['loss'].item():.5f} | "
                        f"epi {stats['epi'].item():.5f} "
                        f"({stats['pairs'].item():.0f}) | "
                        f"rot {stats['rot'].item():.5f} "
                        f"({stats['rot_pairs'].item():.0f}) | "
                        f"anchor {stats['anchor'].item():.5f} | "
                        f"ew {stats['event_reg'].item():.5f} | "
                        f"mprior {stats['marginal_reg'].item():.5f} | "
                        f"lr {current_lr:.3e} | "
                        f"time {(time.time()-start_time)/60:.1f} min"
                    )

            if global_step % args.save_every == 0:
                save_checkpoint(
                    Path(args.output_dir)
                    / f"checkpoint_{global_step:07d}.pt",
                    model,
                    optimizer,
                    scaler,
                    global_step,
                    args,
                    rank,
                    best_epe,
                    split_manifest,
                )

            if (
                val_loader is not None
                and global_step % args.val_every == 0
            ):
                metrics = validate(
                    model,
                    val_loader,
                    device,
                    args,
                    distributed,
                )
                current_epe = metrics["epe_visible"]
                is_best = current_epe < best_epe
                if is_best:
                    best_epe = current_epe
                    save_checkpoint(
                        Path(args.output_dir)
                        / "checkpoint_best.pt",
                        model,
                        optimizer,
                        scaler,
                        global_step,
                        args,
                        rank,
                        best_epe,
                        split_manifest,
                    )

                if is_main_process(rank):
                    print(
                        f"[VAL] step {global_step:07d} | "
                        f"EPE-vis {metrics['epe_visible']:.4f} | "
                        f"EPE-occ {metrics['epe_occluded']:.4f} | "
                        f"PCK3 {metrics['pck3']:.4f} | "
                        f"PCK5 {metrics['pck5']:.4f} | "
                        f"vis-acc {metrics['vis_acc']:.4f} | "
                        f"L/R EPE {metrics['epe_left']:.4f}/"
                        f"{metrics['epe_right']:.4f} | "
                        f"valid vis/occ "
                        f"{metrics['visible_points']}/"
                        f"{metrics['occluded_points']} | "
                        f"best {best_epe:.4f}"
                        + (" | NEW BEST" if is_best else "")
                    )

        save_checkpoint(
            Path(args.output_dir) / "checkpoint_last.pt",
            model,
            optimizer,
            scaler,
            global_step,
            args,
            rank,
            best_epe,
            split_manifest,
        )
        if distributed:
            dist.barrier()
    finally:
        cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
