#!/usr/bin/env python3

import sys
import os
import math

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

import argparse
import dataclasses
import json
import random
import time
import traceback

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from src.model.etap.model import Etap
from src.data.modules.event_kubric import EventKubricDataset
from src.data.utils import EtapData


SPLIT_RATIOS = {
    "train": 0.80,
    "test": 0.05,
    "val": 0.15,
}


# ============================================================================
# Logging
# ============================================================================


class TeeStream:
    """Write stdout/stderr to both terminal and log file."""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()


def setup_logging(output_dir: str, rank: int, append: bool = True):
    """Rank 0 writes to terminal and output_dir/train.log."""
    if rank != 0:
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "train.log"
    log_file = open(log_path, "a" if append else "w", buffering=1, encoding="utf-8")

    sys.stdout = TeeStream(sys.__stdout__, log_file)
    sys.stderr = TeeStream(sys.__stderr__, log_file)

    print(
        f"\n{'=' * 80}\n"
        f"Training session started\n"
        f"time: {datetime.now().isoformat(timespec='seconds')}\n"
        f"log file: {log_path}\n"
        f"{'=' * 80}",
        flush=True,
    )

    return log_file


# ============================================================================
# Dataset
# ============================================================================


def discover_valid_samples(
    data_root: str,
    traj_per_sample: int,
    preprocessed_name: str,
) -> List[str]:
    """Scan valid sequence directories."""

    data_root_path = Path(data_root)

    if not data_root_path.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root_path}")

    if not data_root_path.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {data_root_path}")

    sample_paths = sorted(path for path in data_root_path.iterdir() if path.is_dir())

    valid_samples: List[str] = []
    total_candidates = len(sample_paths)

    print(
        f"[rank 0] scanning {total_candidates} candidate directories...",
        flush=True,
    )

    for sample_index, sample_path in enumerate(sample_paths, start=1):
        gt_path = sample_path / "annotations.npy"
        event_representation_path = (
            sample_path / "event_representations" / f"{preprocessed_name}.h5"
        )

        if not gt_path.exists():
            print(f"failed! {gt_path}", flush=True)
            continue

        if not event_representation_path.exists():
            print(f"failed! {event_representation_path}", flush=True)
            continue

        try:
            gt_data = np.load(str(gt_path), allow_pickle=True).item()
        except Exception as exc:
            print(
                f"[rank 0] skip {sample_path.name}: "
                f"failed to read annotations.npy: {exc}",
                flush=True,
            )
            continue

        if "occluded" not in gt_data:
            print(
                f"[rank 0] skip {sample_path.name}: "
                "missing 'occluded' in annotations.npy",
                flush=True,
            )
            continue

        visibility = gt_data["occluded"]

        # Keep original dataset validity condition.
        if len(visibility) > traj_per_sample:
            valid_samples.append(sample_path.name)

        if sample_index % 200 == 0 or sample_index == total_candidates:
            print(
                f"[rank 0] scan progress: "
                f"{sample_index}/{total_candidates}, "
                f"valid={len(valid_samples)}",
                flush=True,
            )

    print(
        f"[rank 0] found {len(valid_samples)} valid samples",
        flush=True,
    )

    return valid_samples


class RandomEventKubricDataset(EventKubricDataset):
    """
    Randomly sample trajectories for training.

    If a sequence contains fewer candidate tracks than traj_per_sample,
    additional tracks are sampled with replacement so all samples have
    identical tensor shapes.
    """

    def __init__(
        self,
        data_root,
        seq_len=24,
        traj_per_sample=256,
        preprocessed_name="event_stack_v1",
        deterministic_points=False,
        sample_names: Optional[Sequence[str]] = None,
    ):
        if sample_names is None:
            super().__init__(
                data_root=data_root,
                seq_len=seq_len,
                traj_per_sample=traj_per_sample,
                sample_vis_1st_frame=False,
                preprocessed_name=preprocessed_name,
            )
        else:
            torch.utils.data.Dataset.__init__(self)

            self.data_root = data_root
            self.traj_per_sample = traj_per_sample
            self.sample_vis_1st_frame = False
            self.seq_len = seq_len

            self.pad_bounds = [0, 25]
            self.resize_lim = [0.75, 1.25]
            self.resize_delta = 0.05
            self.max_crop_offset = 15
            self.preprocessed_name = preprocessed_name

            # ETAP EventKubric setup -> 24 timesteps.
            self.indices = np.arange(3, 93, 3)[3:-3]
            self.samples = [str(name) for name in sample_names]

        self.deterministic_points = deterministic_points

    def __getitem__(self, index):
        seq_name = self.samples[index]
        seq_path = Path(self.data_root) / seq_name

        traj_2d, visibility, visible_pts_inds = self.load_ground_truth(
            seq_path,
            seq_name,
        )

        visible_pts_inds = torch.unique(visible_pts_inds)
        num_candidates = len(visible_pts_inds)

        if num_candidates == 0:
            raise RuntimeError(f"No valid trajectories in {seq_name}")

        # ------------------------------------------------------------
        # Select trajectories.
        # ------------------------------------------------------------

        if num_candidates >= self.traj_per_sample:
            if self.deterministic_points:
                point_inds = torch.arange(self.traj_per_sample)
            else:
                point_inds = torch.randperm(num_candidates)[: self.traj_per_sample]

        else:
            extra_count = self.traj_per_sample - num_candidates

            if self.deterministic_points:
                point_inds = torch.arange(self.traj_per_sample) % num_candidates
            else:
                base_inds = torch.randperm(num_candidates)
                extra_inds = torch.randint(
                    low=0,
                    high=num_candidates,
                    size=(extra_count,),
                )
                point_inds = torch.cat([base_inds, extra_inds], dim=0)

        visible_inds_sampled = visible_pts_inds[point_inds]

        trajs = traj_2d[:, visible_inds_sampled].float()
        visibles = visibility[:, visible_inds_sampled]
        valids = torch.ones(
            (self.seq_len, self.traj_per_sample),
            dtype=torch.float32,
        )

        # ------------------------------------------------------------
        # Event representation.
        # ------------------------------------------------------------

        ev_repr = self.load_preprocessed_representations(seq_path)
        ev_repr = self.normalize_representation(ev_repr)

        # ------------------------------------------------------------
        # Query points.
        # Query time = first visible frame.
        # ------------------------------------------------------------

        _, first_positive_inds = torch.max(visibles, dim=0)

        num_points = visibles.shape[1]
        query_coords = torch.zeros((num_points, 2), dtype=trajs.dtype)

        for p in range(num_points):
            first_frame = first_positive_inds[p].item()
            query_coords[p] = trajs[first_frame, p, :2]

        queries = torch.cat(
            [first_positive_inds.unsqueeze(1), query_coords],
            dim=1,
        )

        return EtapData(
            voxels=ev_repr,
            rgbs=None,
            trajectory=trajs,
            visibility=visibles,
            valid=valids,
            query_points=queries,
            seq_name=seq_name,
        )


def collate_etap(batch: List[EtapData]) -> EtapData:
    return EtapData(
        voxels=torch.stack([b.voxels for b in batch], dim=0),
        rgbs=None,
        trajectory=torch.stack([b.trajectory for b in batch], dim=0),
        visibility=torch.stack([b.visibility for b in batch], dim=0),
        valid=torch.stack([b.valid for b in batch], dim=0),
        query_points=torch.stack([b.query_points for b in batch], dim=0),
        seq_name=[b.seq_name for b in batch],
    )


def move_to_device(sample: EtapData, device: torch.device) -> EtapData:
    for field in dataclasses.fields(sample):
        value = getattr(sample, field.name)

        if torch.is_tensor(value):
            setattr(
                sample,
                field.name,
                value.to(device, non_blocking=True),
            )

    return sample


# ============================================================================
# Distributed helpers
# ============================================================================


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    if distributed:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    device = torch.device(
        f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    )

    rank = dist.get_rank() if distributed else 0

    return distributed, rank, local_rank, world_size, device


def cleanup_distributed(distributed: bool):
    if distributed:
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def reduce_mean(value: torch.Tensor, distributed: bool):
    if not distributed:
        return value

    value = value.detach().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    value /= dist.get_world_size()

    return value


def reduce_sum(value: torch.Tensor, distributed: bool):
    if not distributed:
        return value

    value = value.detach().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)

    return value


# ============================================================================
# Learning-rate schedule
# ============================================================================


def get_scheduled_lr(
    step: int,
    base_lr: float,
    min_lr: float,
    max_steps: int,
    warmup_steps: int,
    warmup_start_lr: float,
    schedule_start_step: int = 0,
) -> float:
    """
    Stateless learning-rate schedule:

        warmup_start_lr -> base_lr -> cosine decay -> min_lr

    schedule_start_step can be used when starting a new LR schedule
    from an existing checkpoint.
    """

    if step < schedule_start_step:
        return base_lr

    relative_step = step - schedule_start_step
    total_steps = max(max_steps - schedule_start_step, 1)

    warmup_steps = max(int(warmup_steps), 0)
    warmup_steps = min(warmup_steps, total_steps)

    # Linear warmup.
    if warmup_steps > 0 and relative_step < warmup_steps:
        if warmup_steps == 1:
            return base_lr

        progress = relative_step / float(warmup_steps - 1)

        return warmup_start_lr + progress * (base_lr - warmup_start_lr)

    # Cosine decay.
    decay_steps = max(total_steps - warmup_steps, 1)
    decay_step = relative_step - warmup_steps
    decay_step = min(max(decay_step, 0), decay_steps - 1)

    if decay_steps == 1:
        progress = 1.0
    else:
        progress = decay_step / float(decay_steps - 1)

    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))

    return float(
        min_lr + (base_lr - min_lr) * cosine_factor
    )


# ============================================================================
# Loss
# ============================================================================


def safe_masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    mask = mask.to(values.dtype)

    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)

    denom = mask.sum().clamp(min=1.0)

    return (values * mask).sum() / denom


def compute_losses(
    output,
    trajectory,
    visibility,
    valid,
    window_len=8,
    ltp_loss_weight=0.1,
    occluded_track_weight=0.2,
):
    """
    ETAP stage-1 loss:

        L = 0.1 * Ltp + Lvis

    Coordinate loss:
        visible point   -> weight 1.0
        occluded point  -> weight occluded_track_weight

    Only valid positions after query time participate.
    """

    stride = window_len // 2

    (
        all_coords_predictions,
        all_vis_predictions,
        query_mask,
    ) = output["train_data"]

    trajectory = trajectory.float()
    visibility = visibility.bool()
    valid = valid.bool()
    query_mask = query_mask.bool()

    ltp_total = trajectory.new_tensor(0.0)
    lvis_total = trajectory.new_tensor(0.0)

    ltp_count = 0
    lvis_count = 0

    for win_idx, coords_iters in enumerate(all_coords_predictions):
        start = win_idx * stride
        win_t = coords_iters[0].shape[1]
        end = start + win_t

        gt_xy = trajectory[:, start:end]
        gt_vis = visibility[:, start:end]
        gt_valid = valid[:, start:end]
        gt_query_mask = query_mask[:, start:end]

        # Both visible and occluded coordinates are supervised.
        track_support = gt_query_mask & gt_valid

        num_iters = len(coords_iters)

        for iteration_index, coords_pred in enumerate(coords_iters):
            iter_weight = 0.8 ** (num_iters - 1 - iteration_index)

            # [B, T, N]
            l1 = (coords_pred.float() - gt_xy).abs().mean(dim=-1)

            point_weights = torch.where(
                gt_vis,
                torch.ones_like(l1),
                torch.full_like(l1, float(occluded_track_weight)),
            )

            point_weights = point_weights * track_support.to(l1.dtype)

            # Denominator is the number of supported positions so that
            # occluded points really contribute only 0.2x.
            denom = track_support.to(l1.dtype).sum().clamp(min=1.0)

            weighted_ltp = (l1 * point_weights).sum() / denom

            ltp_total += iter_weight * weighted_ltp
            ltp_count += 1

        # Visibility loss.
        vis_pred = (
            all_vis_predictions[win_idx]
            .float()
            .clamp(1e-4, 1.0 - 1e-4)
        )

        vis_mask = gt_query_mask & gt_valid

        bce = F.binary_cross_entropy(
            vis_pred,
            gt_vis.float(),
            reduction="none",
        )

        lvis_total += safe_masked_mean(bce, vis_mask)
        lvis_count += 1

    ltp = ltp_total / max(ltp_count, 1)
    lvis = lvis_total / max(lvis_count, 1)

    loss = ltp_loss_weight * ltp + lvis

    return {
        "loss": loss,
        "ltp": ltp.detach(),
        "lvis": lvis.detach(),
    }


# ============================================================================
# Validation
# ============================================================================


@torch.no_grad()
def validate(model, loader, device, args, distributed):
    model.eval()

    epe_sum = torch.tensor(0.0, device=device)
    epe_count = torch.tensor(0.0, device=device)

    vis_correct = torch.tensor(0.0, device=device)
    vis_count = torch.tensor(0.0, device=device)

    for sample in loader:
        sample = move_to_device(sample, device)

        output = model(
            sample.voxels,
            sample.query_points,
            iters=args.iters,
            is_train=False,
        )

        coords = output["coords_predicted"]
        vis = output["vis_predicted"]

        gt_xy = sample.trajectory.float()
        gt_vis = sample.visibility.bool()
        valid = sample.valid.bool()

        _, T, _, _ = gt_xy.shape

        query_frames = sample.query_points[..., 0].long()

        frame_ids = torch.arange(
            T,
            device=device,
        )[None, :, None]

        query_mask = frame_ids >= query_frames[:, None, :]
        eval_mask = valid & query_mask

        # Coordinate EPE evaluated only where GT is visible.
        track_mask = gt_vis & eval_mask

        epe = torch.linalg.norm(
            coords.float() - gt_xy,
            dim=-1,
        )

        epe_sum += (epe * track_mask.float()).sum()
        epe_count += track_mask.float().sum()

        vis_pred_bool = vis > 0.5

        vis_correct += (
            (vis_pred_bool == gt_vis) & eval_mask
        ).float().sum()

        vis_count += eval_mask.float().sum()

    epe_sum = reduce_sum(epe_sum, distributed)
    epe_count = reduce_sum(epe_count, distributed)

    vis_correct = reduce_sum(vis_correct, distributed)
    vis_count = reduce_sum(vis_count, distributed)

    epe_mean = epe_sum / epe_count.clamp(min=1.0)
    vis_acc_mean = vis_correct / vis_count.clamp(min=1.0)

    model.train()

    return {
        "epe": epe_mean.item(),
        "vis_acc": vis_acc_mean.item(),
    }


# ============================================================================
# Checkpoint
# ============================================================================


def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    step,
    args,
    rank,
):
    if not is_main_process(rank):
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model_to_save = model.module if isinstance(model, DDP) else model

    ckpt = {
        "model_name": "ETAP",
        "step": step,
        "model": model_to_save.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "args": vars(args),
    }

    torch.save(ckpt, path)

    print(
        f"[rank 0] saved checkpoint: {path}",
        flush=True,
    )


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scaler=None,
    map_location="cpu",
):
    ckpt = torch.load(
        path,
        map_location=map_location,
    )

    model_to_load = model.module if isinstance(model, DDP) else model

    model_to_load.load_state_dict(
        ckpt["model"],
        strict=True,
    )

    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    return int(ckpt.get("step", 0))


# ============================================================================
# Split manifest
# ============================================================================


def validate_split_manifest(
    manifest: Dict,
    split_path: Path,
) -> Dict[str, List[str]]:
    if "splits" not in manifest:
        raise RuntimeError(
            f"Invalid split file {split_path}: missing the 'splits' field."
        )

    stored_splits = manifest["splits"]

    required_names = {"train", "test", "val"}
    missing_names = required_names - set(stored_splits.keys())

    if missing_names:
        raise RuntimeError(
            f"Invalid split file {split_path}: "
            f"missing split names {sorted(missing_names)}."
        )

    splits = {
        name: [str(sample_name) for sample_name in stored_splits[name]]
        for name in ("train", "test", "val")
    }

    assigned_samples = splits["train"] + splits["test"] + splits["val"]

    if len(assigned_samples) != len(set(assigned_samples)):
        raise RuntimeError(
            f"Duplicate sequence names were found in {split_path}."
        )

    if not splits["train"]:
        raise RuntimeError(
            f"Training split is empty in {split_path}."
        )

    return splits


def create_split_file_if_needed(
    data_root: str,
    split_path: Path,
    split_seed: int,
    traj_per_sample: int,
    preprocessed_name: str,
):
    if split_path.exists():
        return

    all_samples = discover_valid_samples(
        data_root=data_root,
        traj_per_sample=traj_per_sample,
        preprocessed_name=preprocessed_name,
    )

    if not all_samples:
        raise RuntimeError(
            f"No valid data sequences were found under {data_root}."
        )

    if len(all_samples) != len(set(all_samples)):
        raise RuntimeError(
            "Duplicate sequence names were discovered."
        )

    shuffled_samples = sorted(all_samples)

    split_rng = random.Random(split_seed)
    split_rng.shuffle(shuffled_samples)

    num_samples = len(shuffled_samples)

    num_train = int(num_samples * SPLIT_RATIOS["train"])
    num_test = int(num_samples * SPLIT_RATIOS["test"])
    num_val = num_samples - num_train - num_test

    if num_train <= 0:
        raise RuntimeError(
            f"The dataset contains only {num_samples} valid samples."
        )

    train_end = num_train
    test_end = num_train + num_test

    splits = {
        "train": shuffled_samples[:train_end],
        "test": shuffled_samples[train_end:test_end],
        "val": shuffled_samples[test_end:],
    }

    manifest = {
        "version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(Path(data_root).resolve()),
        "preprocessed_name": preprocessed_name,
        "traj_per_sample_at_scan": traj_per_sample,
        "split_seed": split_seed,
        "ratios": SPLIT_RATIOS,
        "num_samples": num_samples,
        "counts": {
            "train": len(splits["train"]),
            "test": len(splits["test"]),
            "val": len(splits["val"]),
        },
        "splits": splits,
    }

    split_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = split_path.with_name(
        f".{split_path.name}.tmp.{os.getpid()}"
    )

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                manifest,
                file,
                indent=2,
                ensure_ascii=False,
            )

        os.replace(
            temporary_path,
            split_path,
        )

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(
        f"[rank 0] created dataset split file: {split_path}",
        flush=True,
    )

    print(
        "[rank 0] split counts | "
        f"train={num_train} | "
        f"test={num_test} | "
        f"val={num_val}",
        flush=True,
    )


def load_or_create_data_split(
    data_root: str,
    split_file: Optional[str],
    split_seed: int,
    traj_per_sample: int,
    preprocessed_name: str,
    rank: int,
    distributed: bool,
) -> Tuple[Dict[str, List[str]], Path]:
    split_path = (
        Path(data_root) / "etap_split_80_05_15.json"
        if split_file is None
        else Path(split_file)
    )

    if distributed:
        creation_error = None

        if is_main_process(rank):
            try:
                create_split_file_if_needed(
                    data_root=data_root,
                    split_path=split_path,
                    split_seed=split_seed,
                    traj_per_sample=traj_per_sample,
                    preprocessed_name=preprocessed_name,
                )
            except Exception:
                creation_error = traceback.format_exc()

        error_container = [creation_error]

        dist.broadcast_object_list(
            error_container,
            src=0,
        )

        if error_container[0] is not None:
            raise RuntimeError(
                "Rank 0 failed while creating the dataset split:\n"
                f"{error_container[0]}"
            )

    else:
        create_split_file_if_needed(
            data_root=data_root,
            split_path=split_path,
            split_seed=split_seed,
            traj_per_sample=traj_per_sample,
            preprocessed_name=preprocessed_name,
        )

    if not split_path.exists():
        raise FileNotFoundError(
            f"Dataset split file was not found: {split_path}"
        )

    with split_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    splits = validate_split_manifest(
        manifest=manifest,
        split_path=split_path,
    )

    return splits, split_path


# ============================================================================
# CLI
# ============================================================================


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_root", type=str, required=True)
    parser.add_argument("--val_root", type=str, default=None)
    parser.add_argument("--preprocessed_name", type=str, default="event_stack_v1")

    parser.add_argument("--split_file", type=str, default=None)
    parser.add_argument("--split_seed", type=int, default=None)

    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/etap_eventkubric_4090",
    )

    parser.add_argument("--resume", type=str, default=None)

    # Dataset.
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seq_len", type=int, default=24)
    parser.add_argument("--traj_per_sample", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)

    # ETAP.
    parser.add_argument("--window_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--iters", type=int, default=4)

    # Optimizer / LR.
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Peak/base learning rate.",
    )

    parser.add_argument(
        "--min_lr",
        type=float,
        default=5e-5,
        help="Minimum learning rate after cosine decay.",
    )

    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--warmup_start_lr", type=float, default=5e-5)

    parser.add_argument(
        "--lr_schedule_start_step",
        type=int,
        default=0,
        help=(
            "Global step where LR schedule begins. "
            "Use 0 from scratch; use checkpoint step when starting "
            "a new schedule from an old checkpoint."
        ),
    )

    parser.add_argument("--weight_decay", type=float, default=1e-4)

    # Loss.
    parser.add_argument(
        "--occluded_track_weight",
        type=float,
        default=0.2,
        help="Coordinate-loss weight for occluded points.",
    )

    # Training.
    parser.add_argument("--max_steps", type=int, default=100000)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--save_every", type=int, default=5000)
    parser.add_argument("--val_every", type=int, default=1000)

    parser.add_argument(
        "--amp",
        choices=["none", "fp16", "bf16"],
        default="bf16",
    )

    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--loss_alert_threshold",
        type=float,
        default=20.0,
        help="Alert when global mean Ltp exceeds this value after step 10000.",
    )

    return parser.parse_args()


# ============================================================================
# Main
# ============================================================================


@record
def main():
    args = parse_args()

    # ------------------------------------------------------------------------
    # Argument checks.
    # ------------------------------------------------------------------------

    if args.min_lr < 0:
        raise ValueError("--min_lr must be >= 0")

    if args.min_lr > args.lr:
        raise ValueError("--min_lr must not be greater than --lr")

    if args.warmup_steps < 0:
        raise ValueError("--warmup_steps must be >= 0")

    if args.occluded_track_weight < 0:
        raise ValueError("--occluded_track_weight must be >= 0")

    if args.seq_len != 24:
        print(
            "Warning: current EventKubric indices are configured for 24 frames.",
            flush=True,
        )

    distributed, rank, local_rank, world_size, device = init_distributed()

    log_file = setup_logging(
        output_dir=args.output_dir,
        rank=rank,
        append=True,
    )

    # ------------------------------------------------------------------------
    # Random seed.
    # ------------------------------------------------------------------------

    seed = args.seed + rank

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # ------------------------------------------------------------------------
    # CUDA.
    # ------------------------------------------------------------------------

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    # ------------------------------------------------------------------------
    # Print config.
    # ------------------------------------------------------------------------

    if is_main_process(rank):
        print("========== Arguments ==========", flush=True)

        for key, value in sorted(vars(args).items()):
            print(f"{key}: {value}", flush=True)

        print("===============================", flush=True)
        print("========== ETAP training ==========", flush=True)
        print(f"world_size: {world_size}", flush=True)
        print(f"device: {device}", flush=True)
        print(f"per-GPU batch size: {args.batch_size}", flush=True)
        print(f"global batch size: {args.batch_size * world_size}", flush=True)
        print(f"data_root: {args.train_root}", flush=True)
        print(f"requested split file: {args.split_file}", flush=True)
        print(f"preprocessed_name: {args.preprocessed_name}", flush=True)
        print(f"AMP: {args.amp}", flush=True)
        print(f"base LR: {args.lr:.3e}", flush=True)
        print(f"min LR: {args.min_lr:.3e}", flush=True)
        print(f"warmup steps: {args.warmup_steps}", flush=True)
        print(
            f"LR schedule start step: {args.lr_schedule_start_step}",
            flush=True,
        )
        print(
            f"occluded track weight: {args.occluded_track_weight}",
            flush=True,
        )

        if args.val_root is not None:
            print(
                "Warning: --val_root is deprecated and ignored.",
                flush=True,
            )

    # ------------------------------------------------------------------------
    # Data split.
    # ------------------------------------------------------------------------

    split_seed = args.seed if args.split_seed is None else args.split_seed

    split_samples, split_path = load_or_create_data_split(
        data_root=args.train_root,
        split_file=args.split_file,
        split_seed=split_seed,
        traj_per_sample=args.traj_per_sample,
        preprocessed_name=args.preprocessed_name,
        rank=rank,
        distributed=distributed,
    )

    args.split_file = str(split_path)
    args.split_seed = split_seed

    # ------------------------------------------------------------------------
    # Datasets.
    # ------------------------------------------------------------------------

    train_dataset = RandomEventKubricDataset(
        data_root=args.train_root,
        seq_len=args.seq_len,
        traj_per_sample=args.traj_per_sample,
        preprocessed_name=args.preprocessed_name,
        deterministic_points=False,
        sample_names=split_samples["train"],
    )

    train_sample_to_index = {
        str(seq_name): dataset_index
        for dataset_index, seq_name in enumerate(train_dataset.samples)
    }

    val_dataset = None

    if split_samples["val"]:
        val_dataset = RandomEventKubricDataset(
            data_root=args.train_root,
            seq_len=args.seq_len,
            traj_per_sample=args.traj_per_sample,
            preprocessed_name=args.preprocessed_name,
            deterministic_points=True,
            sample_names=split_samples["val"],
        )

    test_dataset = None

    if split_samples["test"]:
        test_dataset = RandomEventKubricDataset(
            data_root=args.train_root,
            seq_len=args.seq_len,
            traj_per_sample=args.traj_per_sample,
            preprocessed_name=args.preprocessed_name,
            deterministic_points=True,
            sample_names=split_samples["test"],
        )

    if len(train_dataset) == 0:
        raise RuntimeError("The training split is empty.")

    first_sample = train_dataset[0]
    num_in_channels = int(first_sample.voxels.shape[1])
    del first_sample

    if is_main_process(rank):
        print(f"dataset split file: {split_path}", flush=True)
        print(f"split seed: {split_seed}", flush=True)
        print(
            f"num_in_channels inferred from event representation: "
            f"{num_in_channels}",
            flush=True,
        )
        print(f"number of train samples: {len(train_dataset)}", flush=True)
        print(
            f"number of test samples: "
            f"{len(test_dataset) if test_dataset is not None else 0}",
            flush=True,
        )
        print(
            f"number of val samples: "
            f"{len(val_dataset) if val_dataset is not None else 0}",
            flush=True,
        )

    # ------------------------------------------------------------------------
    # Samplers.
    # ------------------------------------------------------------------------

    train_sampler = (
        DistributedSampler(
            train_dataset,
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
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        if distributed and val_dataset is not None
        else None
    )

    test_sampler = (
        DistributedSampler(
            test_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        if distributed and test_dataset is not None
        else None
    )

    # ------------------------------------------------------------------------
    # DataLoaders.
    # ------------------------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_etap,
        persistent_workers=args.num_workers > 0,
    )

    val_loader = None

    if val_dataset is not None:
        val_num_workers = max(1, args.num_workers // 2)

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            sampler=val_sampler,
            shuffle=False,
            num_workers=val_num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_etap,
            persistent_workers=val_num_workers > 0,
        )

    test_loader = None

    if test_dataset is not None:
        test_num_workers = max(1, args.num_workers // 2)

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            sampler=test_sampler,
            shuffle=False,
            num_workers=test_num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_etap,
            persistent_workers=test_num_workers > 0,
        )

    # ------------------------------------------------------------------------
    # Model.
    # ------------------------------------------------------------------------

    model = Etap(
        window_len=args.window_len,
        stride=args.stride,
        model_resolution=(args.resolution, args.resolution),
        num_in_channels=num_in_channels,
        cache_features=False,
    ).to(device)

    if distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
        )

    # ------------------------------------------------------------------------
    # Optimizer.
    # ------------------------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ------------------------------------------------------------------------
    # AMP.
    # ------------------------------------------------------------------------

    amp_enabled = args.amp != "none" and device.type == "cuda"

    amp_dtype = (
        torch.float16
        if args.amp == "fp16"
        else torch.bfloat16
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.amp == "fp16" and device.type == "cuda",
    )

    if args.amp != "none" and device.type != "cuda" and is_main_process(rank):
        print(
            "AMP was requested but CUDA is unavailable; AMP will be disabled.",
            flush=True,
        )

    # ------------------------------------------------------------------------
    # Resume.
    # ------------------------------------------------------------------------

    global_step = 0

    if args.resume is not None:
        global_step = load_checkpoint(
            args.resume,
            model,
            optimizer=optimizer,
            scaler=scaler,
            map_location=device,
        )

        resume_lr = get_scheduled_lr(
            step=global_step,
            base_lr=args.lr,
            min_lr=args.min_lr,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            warmup_start_lr=args.warmup_start_lr,
            schedule_start_step=args.lr_schedule_start_step,
        )

        # Override optimizer LR loaded from checkpoint.
        for param_group in optimizer.param_groups:
            param_group["lr"] = resume_lr

        if is_main_process(rank):
            print(
                f"resumed from {args.resume}, "
                f"step={global_step}, "
                f"scheduled_lr={resume_lr:.3e}",
                flush=True,
            )

    # ------------------------------------------------------------------------
    # Training.
    # ------------------------------------------------------------------------

    model.train()

    start_time = time.time()
    epoch = 0

    while global_step < args.max_steps:
        if torch.cuda.is_available() and global_step % 1000 == 0:
            torch.cuda.empty_cache()

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        for batch_index, sample in enumerate(train_loader):
            if global_step >= args.max_steps:
                break

            # ------------------------------------------------------------
            # LR schedule.
            # ------------------------------------------------------------

            current_lr = get_scheduled_lr(
                step=global_step,
                base_lr=args.lr,
                min_lr=args.min_lr,
                max_steps=args.max_steps,
                warmup_steps=args.warmup_steps,
                warmup_start_lr=args.warmup_start_lr,
                schedule_start_step=args.lr_schedule_start_step,
            )

            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            # ------------------------------------------------------------
            # Data / forward.
            # ------------------------------------------------------------

            sample = move_to_device(sample, device)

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
                    is_train=True,
                )

            losses = compute_losses(
                output=output,
                trajectory=sample.trajectory,
                visibility=sample.visibility,
                valid=sample.valid,
                window_len=args.window_len,
                ltp_loss_weight=0.1,
                occluded_track_weight=args.occluded_track_weight,
            )

            loss = losses["loss"]

            # ------------------------------------------------------------
            # Non-finite check before backward.
            # ------------------------------------------------------------

            is_finite = torch.isfinite(loss)

            if distributed:
                finite_flag = is_finite.to(dtype=torch.int32)

                dist.all_reduce(
                    finite_flag,
                    op=dist.ReduceOp.MIN,
                )

                all_finite = bool(finite_flag.item())
            else:
                all_finite = bool(is_finite.item())

            if not all_finite:
                if is_main_process(rank):
                    print(
                        f"[NON-FINITE LOSS] "
                        f"step={global_step} "
                        f"loss={loss.detach().float().item()}",
                        flush=True,
                    )

                optimizer.zero_grad(set_to_none=True)
                continue

            # ------------------------------------------------------------
            # Backward.
            # ------------------------------------------------------------

            if args.amp == "fp16" and device.type == "cuda":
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

            # ------------------------------------------------------------
            # Distributed statistics.
            # ------------------------------------------------------------

            loss_mean = reduce_mean(
                loss.detach().float(),
                distributed,
            )

            ltp_mean = reduce_mean(
                losses["ltp"].float(),
                distributed,
            )

            loss_mean_value = float(loss_mean.item())
            ltp_mean_value = float(ltp_mean.item())

            periodic_log = global_step % args.log_every == 0

            loss_alert = (
                not np.isfinite(ltp_mean_value)
                or (
                    ltp_mean_value > args.loss_alert_threshold
                    and global_step > 10000
                )
            )

            # ------------------------------------------------------------
            # Log.
            # ------------------------------------------------------------

            if periodic_log or loss_alert:
                lvis_mean = reduce_mean(
                    losses["lvis"].float(),
                    distributed,
                )

                if is_main_process(rank):
                    elapsed = time.time() - start_time
                    log_label = "LOSS ALERT" if loss_alert else "TRAIN"

                    print(
                        f"[{log_label}] "
                        f"step {global_step:07d} | "
                        f"epoch {epoch:04d} | "
                        f"loss {loss_mean_value:.5f} | "
                        f"ltp {ltp_mean.item():.5f} | "
                        f"lvis {lvis_mean.item():.5f} | "
                        f"lr {current_lr:.3e} | "
                        f"time {elapsed / 60:.1f} min",
                        flush=True,
                    )

            # ------------------------------------------------------------
            # Loss alert sample information.
            # ------------------------------------------------------------

            if loss_alert:
                if isinstance(sample.seq_name, (list, tuple)):
                    current_seq_names = [
                        str(seq_name)
                        for seq_name in sample.seq_name
                    ]
                else:
                    current_seq_names = [str(sample.seq_name)]

                local_sample_info = {
                    "rank": rank,
                    "local_rank": local_rank,
                    "epoch": epoch,
                    "batch_index": batch_index,
                    "global_step": global_step,
                    "local_loss": float(loss.detach().float().item()),
                    "local_ltp": float(losses["ltp"].float().item()),
                    "local_lvis": float(losses["lvis"].float().item()),
                    "lr": float(current_lr),
                    "samples": [],
                }

                for seq_name in current_seq_names:
                    dataset_index = train_sample_to_index.get(seq_name, -1)
                    sample_path = str(Path(args.train_root) / seq_name)

                    local_sample_info["samples"].append(
                        {
                            "dataset_index": dataset_index,
                            "seq_name": seq_name,
                            "path": sample_path,
                        }
                    )

                if distributed:
                    gathered_sample_info = [None for _ in range(world_size)]

                    dist.all_gather_object(
                        gathered_sample_info,
                        local_sample_info,
                    )
                else:
                    gathered_sample_info = [local_sample_info]

                if is_main_process(rank):
                    print(
                        "[LOSS ALERT] Current samples:",
                        flush=True,
                    )

                    for rank_info in gathered_sample_info:
                        print(
                            f"  rank={rank_info['rank']} | "
                            f"local_rank={rank_info['local_rank']} | "
                            f"epoch={rank_info['epoch']} | "
                            f"batch_index={rank_info['batch_index']} | "
                            f"local_loss={rank_info['local_loss']:.5f} | "
                            f"ltp={rank_info['local_ltp']:.5f} | "
                            f"lvis={rank_info['local_lvis']:.5f} | "
                            f"lr={rank_info['lr']:.3e}",
                            flush=True,
                        )

                        for sample_info in rank_info["samples"]:
                            print(
                                f"    dataset_index="
                                f"{sample_info['dataset_index']} | "
                                f"seq_name={sample_info['seq_name']} | "
                                f"path={sample_info['path']}",
                                flush=True,
                            )

            # ------------------------------------------------------------
            # Checkpoint.
            # ------------------------------------------------------------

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
                )

            # ------------------------------------------------------------
            # Validation.
            # ------------------------------------------------------------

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

                if is_main_process(rank):
                    print(
                        f"[val] "
                        f"step {global_step:07d} | "
                        f"EPE {metrics['epe']:.4f} | "
                        f"visibility acc {metrics['vis_acc']:.4f} | "
                        f"lr {current_lr:.3e}",
                        flush=True,
                    )

        epoch += 1

    # ------------------------------------------------------------------------
    # Final checkpoint.
    # ------------------------------------------------------------------------

    save_checkpoint(
        Path(args.output_dir) / "checkpoint_final.pt",
        model,
        optimizer,
        scaler,
        global_step,
        args,
        rank,
    )

    # ------------------------------------------------------------------------
    # Test.
    # ------------------------------------------------------------------------

    if test_loader is not None:
        test_metrics = validate(
            model,
            test_loader,
            device,
            args,
            distributed,
        )

        if is_main_process(rank):
            print(
                f"[test] "
                f"final step {global_step:07d} | "
                f"EPE {test_metrics['epe']:.4f} | "
                f"visibility acc {test_metrics['vis_acc']:.4f}",
                flush=True,
            )

    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
