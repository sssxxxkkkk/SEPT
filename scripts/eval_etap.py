#!/usr/bin/env python3
"""
Single-device evaluation for a trained ETAP model on a persistent
EventKubric train/test/validation split.

The data-reading logic matches the training script:

1. If the split JSON does not exist, scan valid sequences once and create it.
2. Otherwise, read sequence names directly from the existing split JSON.
3. Initialize EventKubricDataset from sample_names without rerunning its
   expensive full-directory validation scan.
4. Use deterministic trajectory selection for reproducible evaluation.

Example
-------
python scripts/eval_etap.py \
    --checkpoint outputs/etap_eventkubric_4090/checkpoint_final.pt \
    --data_root /data/EventKubric \
    --split_file /data/EventKubric/etap_split_80_05_15.json \
    --eval_split val \
    --per_sequence
"""

import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

import argparse
import dataclasses
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.model.etap.model import Etap
from src.data.modules.event_kubric import EventKubricDataset
from src.data.utils import EtapData


SPLIT_RATIOS = {
    "train": 0.80,
    "test": 0.05,
    "val": 0.15,
}


def discover_valid_samples(
    data_root: str,
    traj_per_sample: int,
    preprocessed_name: str,
) -> List[str]:
    """
    Scan and validate all candidate sequence directories.

    This expensive scan is performed only when the persistent split JSON does
    not yet exist.
    """
    data_root_path = Path(data_root)

    if not data_root_path.exists():
        raise FileNotFoundError(
            f"Data root does not exist: {data_root_path}"
        )

    if not data_root_path.is_dir():
        raise NotADirectoryError(
            f"Data root is not a directory: {data_root_path}"
        )

    sample_paths = sorted(
        path
        for path in data_root_path.iterdir()
        if path.is_dir()
    )

    valid_samples: List[str] = []
    total_candidates = len(sample_paths)

    print(
        f"Scanning {total_candidates} candidate directories...",
        flush=True,
    )

    for sample_index, sample_path in enumerate(sample_paths, start=1):
        gt_path = sample_path / "annotations.npy"
        event_representation_path = (
            sample_path
            / "event_representations"
            / f"{preprocessed_name}.h5"
        )

        if not gt_path.exists():
            print(f"Missing: {gt_path}", flush=True)
            continue

        if not event_representation_path.exists():
            print(
                f"Missing: {event_representation_path}",
                flush=True,
            )
            continue

        try:
            gt_data = np.load(
                str(gt_path),
                allow_pickle=True,
            ).item()
        except Exception as exc:
            print(
                f"Skip {sample_path.name}: "
                f"failed to read annotations.npy: {exc}",
                flush=True,
            )
            continue

        if "occluded" not in gt_data:
            print(
                f"Skip {sample_path.name}: "
                "missing 'occluded' in annotations.npy",
                flush=True,
            )
            continue

        visibility = gt_data["occluded"]

        # Keep the same validity condition as the training script.
        if len(visibility) > traj_per_sample:
            valid_samples.append(sample_path.name)

        if sample_index % 200 == 0 or sample_index == total_candidates:
            print(
                f"Scan progress: {sample_index}/{total_candidates}, "
                f"valid={len(valid_samples)}",
                flush=True,
            )

    print(
        f"Found {len(valid_samples)} valid samples",
        flush=True,
    )

    return valid_samples


class RandomEventKubricDataset(EventKubricDataset):
    """
    EventKubric dataset using the same trajectory sampling logic as training.

    sample_names restricts the dataset to one persistent split and avoids
    rerunning the parent class's expensive directory scan.
    """

    def __init__(
        self,
        data_root,
        seq_len=24,
        traj_per_sample=256,
        preprocessed_name="event_stack_v1",
        deterministic_points=True,
        sample_names: Optional[Sequence[str]] = None,
    ):
        if sample_names is None:
            super().__init__(
                data_root=data_root,
                seq_len=seq_len,
                traj_per_sample=traj_per_sample,
                sample_vis_1st_frame=True,
                preprocessed_name=preprocessed_name,
            )
        else:
            torch.utils.data.Dataset.__init__(self)

            self.data_root = data_root
            self.traj_per_sample = traj_per_sample
            self.sample_vis_1st_frame = True
            self.seq_len = seq_len

            self.pad_bounds = [0, 25]
            self.resize_lim = [0.75, 1.25]
            self.resize_delta = 0.05
            self.max_crop_offset = 15
            self.preprocessed_name = preprocessed_name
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

        num_total_pts = traj_2d.shape[1]
        all_inds = torch.arange(
            num_total_pts,
            device=visible_pts_inds.device,
        )
        invisible_pts_inds = all_inds[
            ~torch.isin(all_inds, visible_pts_inds)
        ]

        if len(visible_pts_inds) >= self.traj_per_sample:
            if self.deterministic_points:
                selected = visible_pts_inds[: self.traj_per_sample]
            else:
                perm = torch.randperm(
                    len(visible_pts_inds),
                    device=visible_pts_inds.device,
                )[: self.traj_per_sample]
                selected = visible_pts_inds[perm]
        else:
            num_visible = len(visible_pts_inds)
            num_needed = self.traj_per_sample - num_visible

            if len(invisible_pts_inds) > 0:
                if self.deterministic_points:
                    if len(invisible_pts_inds) >= num_needed:
                        fill = invisible_pts_inds[:num_needed]
                    else:
                        repeat_count = (
                            num_needed + len(invisible_pts_inds) - 1
                        ) // len(invisible_pts_inds)
                        fill = invisible_pts_inds.repeat(repeat_count)[
                            :num_needed
                        ]
                else:
                    if len(invisible_pts_inds) >= num_needed:
                        fill_perm = torch.randperm(
                            len(invisible_pts_inds),
                            device=invisible_pts_inds.device,
                        )[:num_needed]
                        fill = invisible_pts_inds[fill_perm]
                    else:
                        random_positions = torch.randint(
                            low=0,
                            high=len(invisible_pts_inds),
                            size=(num_needed,),
                            device=invisible_pts_inds.device,
                        )
                        fill = invisible_pts_inds[random_positions]
            elif len(visible_pts_inds) > 0:
                if self.deterministic_points:
                    repeat_count = (
                        num_needed + len(visible_pts_inds) - 1
                    ) // len(visible_pts_inds)
                    fill = visible_pts_inds.repeat(repeat_count)[:num_needed]
                else:
                    random_positions = torch.randint(
                        low=0,
                        high=len(visible_pts_inds),
                        size=(num_needed,),
                        device=visible_pts_inds.device,
                    )
                    fill = visible_pts_inds[random_positions]
            else:
                raise RuntimeError(
                    f"Sequence {seq_name} does not contain any trajectories."
                )

            selected = torch.cat([visible_pts_inds, fill])

            if not self.deterministic_points:
                selected = selected[
                    torch.randperm(
                        len(selected),
                        device=selected.device,
                    )
                ]

        trajs = traj_2d[:, selected].float()
        visibles = visibility[:, selected].bool()
        valids = torch.ones_like(visibles).float()

        ev_repr = self.load_preprocessed_representations(seq_path)
        ev_repr = self.normalize_representation(ev_repr)

        # Match the training-time query construction.
        _, first_positive_inds = torch.max(visibles.int(), dim=0)

        num_points = visibles.shape[1]
        point_indices = torch.arange(
            num_points,
            device=trajs.device,
        )
        query_coords = trajs[
            first_positive_inds,
            point_indices,
            :2,
        ]

        queries = torch.cat(
            [
                first_positive_inds.unsqueeze(1).float(),
                query_coords,
            ],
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
        voxels=torch.stack([item.voxels for item in batch], dim=0),
        rgbs=None,
        trajectory=torch.stack(
            [item.trajectory for item in batch],
            dim=0,
        ),
        visibility=torch.stack(
            [item.visibility for item in batch],
            dim=0,
        ),
        valid=torch.stack(
            [item.valid for item in batch],
            dim=0,
        ),
        query_points=torch.stack(
            [item.query_points for item in batch],
            dim=0,
        ),
        seq_name=[item.seq_name for item in batch],
    )


def move_to_device(
    sample: EtapData,
    device: torch.device,
) -> EtapData:
    for field in dataclasses.fields(sample):
        value = getattr(sample, field.name)
        if torch.is_tensor(value):
            setattr(
                sample,
                field.name,
                value.to(device, non_blocking=True),
            )

    return sample


def validate_split_manifest(
    manifest: Dict,
    split_path: Path,
) -> Dict[str, List[str]]:
    """
    Check the split JSON without reopening every annotations.npy file.
    """
    if "splits" not in manifest:
        raise RuntimeError(
            f"Invalid split file {split_path}: "
            "missing the 'splits' field."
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
        name: [
            str(sample_name)
            for sample_name in stored_splits[name]
        ]
        for name in ("train", "test", "val")
    }

    assigned_samples = (
        splits["train"]
        + splits["test"]
        + splits["val"]
    )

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
    """
    Create the persistent split JSON if it does not already exist.
    """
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
            "Duplicate sequence names were discovered. "
            "Persistent splitting requires unique names."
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
            f"The dataset contains only {num_samples} valid samples, "
            "so the training split would be empty."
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
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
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

    split_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = split_path.with_name(
        f".{split_path.name}.tmp.{os.getpid()}"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                manifest,
                file,
                indent=2,
                ensure_ascii=False,
            )

        os.replace(temporary_path, split_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(
        f"Created dataset split file: {split_path}",
        flush=True,
    )
    print(
        "Split counts | "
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
) -> Tuple[Dict[str, List[str]], Path]:
    """
    Load an existing persistent split or create it on the current process.
    """
    if split_file is None:
        split_path = (
            Path(data_root)
            / "etap_split_80_05_15.json"
        )
    else:
        split_path = Path(split_file)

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

    with split_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    splits = validate_split_manifest(
        manifest=manifest,
        split_path=split_path,
    )

    return splits, split_path


def load_weights_into_model(
    checkpoint_path: str,
    model: torch.nn.Module,
    device: torch.device,
):
    """
    Load a raw state_dict or a nested training checkpoint.

    A leading 'module.' prefix is removed for compatibility with DDP-trained
    checkpoints.
    """
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

    if (
        isinstance(checkpoint, dict)
        and "model" in checkpoint
        and isinstance(checkpoint["model"], dict)
    ):
        state_dict = checkpoint["model"]
    elif (
        isinstance(checkpoint, dict)
        and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        )
    ):
        state_dict = checkpoint
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError(
            "Checkpoint does not contain a valid state_dict."
        )

    normalized_state_dict = {
        (
            key[7:]
            if key.startswith("module.")
            else key
        ): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(
        normalized_state_dict,
        strict=True,
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint


@torch.inference_mode()
def validate(
    model,
    loader,
    device,
    args,
):
    """
    Compute:
      - EPE over visible and valid points.
      - Visibility accuracy over valid points.
    """
    model.eval()

    epe_sum = torch.tensor(0.0, device=device)
    epe_count = torch.tensor(0.0, device=device)
    vis_correct = torch.tensor(0.0, device=device)
    vis_count = torch.tensor(0.0, device=device)

    per_sequence_records: List[Dict] = []

    amp_enabled = (
        args.amp != "none"
        and device.type == "cuda"
    )
    amp_dtype = (
        torch.float16
        if args.amp == "fp16"
        else torch.bfloat16
    )

    for sample in loader:
        sequence_names = sample.seq_name
        sample = move_to_device(sample, device)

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

        coords = output["coords_predicted"]
        vis = output["vis_predicted"]

        gt_xy = sample.trajectory.float()
        gt_vis = sample.visibility.bool()
        valid = sample.valid.bool()

        track_mask = gt_vis & valid
        epe = torch.linalg.norm(
            coords.float() - gt_xy,
            dim=-1,
        )

        epe_sum += (
            epe * track_mask.float()
        ).sum()
        epe_count += track_mask.float().sum()

        vis_pred_bool = vis > 0.5
        vis_correct += (
            (vis_pred_bool == gt_vis) & valid
        ).float().sum()
        vis_count += valid.float().sum()

        if args.per_sequence:
            epe_per_sample = (
                epe * track_mask.float()
            ).flatten(1).sum(dim=1)
            epe_count_per_sample = (
                track_mask.float()
            ).flatten(1).sum(dim=1)
            vis_correct_per_sample = (
                (vis_pred_bool == gt_vis) & valid
            ).float().flatten(1).sum(dim=1)
            vis_count_per_sample = (
                valid.float()
            ).flatten(1).sum(dim=1)

            batch_size = epe_per_sample.shape[0]

            for batch_index in range(batch_size):
                sequence_epe_sum = epe_per_sample[
                    batch_index
                ].item()
                sequence_epe_count = epe_count_per_sample[
                    batch_index
                ].item()
                sequence_vis_correct = vis_correct_per_sample[
                    batch_index
                ].item()
                sequence_vis_count = vis_count_per_sample[
                    batch_index
                ].item()

                per_sequence_records.append(
                    {
                        "seq_name": sequence_names[batch_index],
                        "epe": (
                            sequence_epe_sum
                            / max(sequence_epe_count, 1.0)
                        ),
                        "vis_acc": (
                            sequence_vis_correct
                            / max(sequence_vis_count, 1.0)
                        ),
                        "num_track_points": int(
                            sequence_epe_count
                        ),
                        "num_vis_points": int(
                            sequence_vis_count
                        ),
                    }
                )

    metrics = {
        "epe": (
            epe_sum
            / epe_count.clamp(min=1.0)
        ).item(),
        "vis_acc": (
            vis_correct
            / vis_count.clamp(min=1.0)
        ).item(),
        "num_track_points": int(epe_count.item()),
        "num_vis_points": int(vis_count.item()),
    }

    if args.per_sequence:
        per_sequence_records.sort(
            key=lambda record: record["seq_name"]
        )
        metrics["per_sequence"] = per_sequence_records

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-device ETAP evaluation."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a trained checkpoint (.pt or .pth).",
    )
    parser.add_argument(
        "--data_root",
        "--train_root",
        "--val_root",
        dest="data_root",
        type=str,
        required=True,
        help=(
            "Root containing all EventKubric sequences. "
            "--train_root and --val_root are accepted as aliases."
        ),
    )
    parser.add_argument(
        "--split_file",
        type=str,
        default=None,
        help=(
            "Persistent split JSON. Default: "
            "<data_root>/etap_split_80_05_15.json"
        ),
    )
    parser.add_argument(
        "--split_seed",
        type=int,
        default=0,
        help=(
            "Used only if the split JSON does not exist. "
            "It should match the training split seed."
        ),
    )
    parser.add_argument(
        "--eval_split",
        choices=["train", "test", "val"],
        default="val",
    )
    parser.add_argument(
        "--preprocessed_name",
        type=str,
        default="event_stack_v1",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/etap_eval",
    )

    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=24,
    )
    parser.add_argument(
        "--traj_per_sample",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--window_len",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--amp",
        choices=["none", "fp16", "bf16"],
        default="bf16",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help=(
            "Inference device, for example cuda:0, cuda:1, or cpu. "
            "If CUDA is unavailable, CPU is used automatically."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--per_sequence",
        action="store_true",
        help="Save per-sequence metrics.",
    )

    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    requested_device = torch.device(device_name)

    if requested_device.type == "cuda":
        if not torch.cuda.is_available():
            print(
                "CUDA was requested but is unavailable; using CPU.",
                flush=True,
            )
            return torch.device("cpu")

        device_index = (
            0
            if requested_device.index is None
            else requested_device.index
        )
        torch.cuda.set_device(device_index)

    return requested_device


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = resolve_device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print("========== ETAP evaluation ==========", flush=True)
    print(f"checkpoint: {checkpoint_path}", flush=True)
    print(f"data_root: {args.data_root}", flush=True)
    print(f"requested split file: {args.split_file}", flush=True)
    print(f"eval_split: {args.eval_split}", flush=True)
    print(
        f"preprocessed_name: {args.preprocessed_name}",
        flush=True,
    )
    print(f"device: {device}", flush=True)
    print(f"batch size: {args.batch_size}", flush=True)

    split_samples, split_path = load_or_create_data_split(
        data_root=args.data_root,
        split_file=args.split_file,
        split_seed=args.split_seed,
        traj_per_sample=args.traj_per_sample,
        preprocessed_name=args.preprocessed_name,
    )

    eval_sample_names = split_samples[args.eval_split]

    if not eval_sample_names:
        raise RuntimeError(
            f"The '{args.eval_split}' split is empty in {split_path}."
        )

    eval_dataset = RandomEventKubricDataset(
        data_root=args.data_root,
        seq_len=args.seq_len,
        traj_per_sample=args.traj_per_sample,
        preprocessed_name=args.preprocessed_name,
        deterministic_points=True,
        sample_names=eval_sample_names,
    )

    first_sample = eval_dataset[0]
    num_in_channels = int(first_sample.voxels.shape[1])
    del first_sample

    print(f"dataset split file: {split_path}", flush=True)
    print(f"split seed: {args.split_seed}", flush=True)
    print(
        f"number of {args.eval_split} samples: "
        f"{len(eval_dataset)}",
        flush=True,
    )
    print(
        "num_in_channels inferred from event representation: "
        f"{num_in_channels}",
        flush=True,
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_etap,
        persistent_workers=args.num_workers > 0,
    )

    model = Etap(
        window_len=args.window_len,
        stride=args.stride,
        model_resolution=(
            args.resolution,
            args.resolution,
        ),
        num_in_channels=num_in_channels,
        cache_features=False,
    )

    model, checkpoint = load_weights_into_model(
        checkpoint_path=str(checkpoint_path),
        model=model,
        device=device,
    )

    print(
        f"loaded checkpoint from {checkpoint_path}",
        flush=True,
    )

    if (
        isinstance(checkpoint, dict)
        and "step" in checkpoint
    ):
        print(
            f"checkpoint training step: {checkpoint['step']}",
            flush=True,
        )

    amp_enabled = (
        args.amp != "none"
        and device.type == "cuda"
    )
    amp_dtype = (
        torch.float16
        if args.amp == "fp16"
        else torch.bfloat16
    )

    if amp_enabled:
        print(
            f"inference AMP dtype: {amp_dtype}",
            flush=True,
        )

    start_time = time.time()

    metrics = validate(
        model=model,
        loader=eval_loader,
        device=device,
        args=args,
    )

    elapsed = time.time() - start_time

    print(
        "========== Evaluation results ==========",
        flush=True,
    )
    print(f"split            : {args.eval_split}", flush=True)
    print(f"EPE              : {metrics['epe']:.4f}", flush=True)
    print(
        f"Visibility acc   : {metrics['vis_acc']:.4f}",
        flush=True,
    )
    print(
        f"# track points   : {metrics['num_track_points']}",
        flush=True,
    )
    print(
        f"# visibility pts : {metrics['num_vis_points']}",
        flush=True,
    )
    print(
        f"elapsed time     : {elapsed / 60:.2f} min",
        flush=True,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_name = checkpoint_path.stem
    output_path = (
        output_dir
        / (
            f"{args.eval_split}_metrics_"
            f"{checkpoint_name}.json"
        )
    )

    result = {
        "checkpoint": str(checkpoint_path.resolve()),
        "data_root": str(Path(args.data_root).resolve()),
        "split_file": str(split_path.resolve()),
        "split_seed": args.split_seed,
        "eval_split": args.eval_split,
        "preprocessed_name": args.preprocessed_name,
        "resolution": args.resolution,
        "seq_len": args.seq_len,
        "traj_per_sample": args.traj_per_sample,
        "window_len": args.window_len,
        "stride": args.stride,
        "iters": args.iters,
        "num_in_channels": num_in_channels,
        "device": str(device),
        "metrics": metrics,
        "elapsed_min": elapsed / 60.0,
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"saved metrics to: {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
