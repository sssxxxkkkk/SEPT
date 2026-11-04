#!/usr/bin/env python3
"""Supervised EventKubric training for SEPT with a Schur-style sliding-window prior."""
import sys, os, math, argparse, dataclasses, json, random, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

script_dir = os.path.dirname(os.path.abspath(__file__)); project_root = os.path.dirname(script_dir); sys.path.insert(0, project_root)
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from src.model.etap.sept_model import SEPT
from src.data.modules.event_kubric import EventKubricDataset
from src.data.utils import EtapData

SPLIT_RATIOS = {"train": 0.90, "test": 0.05, "val": 0.05}


class TeeStream:
    def __init__(self, terminal, log_file): self.terminal, self.log_file = terminal, log_file
    def write(self, message): self.terminal.write(message); self.log_file.write(message); self.log_file.flush()
    def flush(self): self.terminal.flush(); self.log_file.flush()
    def isatty(self): return self.terminal.isatty()
    def fileno(self): return self.terminal.fileno()


def setup_logging(output_dir, rank, append=True):
    if rank != 0: return None
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"; log_file = open(log_path, "a" if append else "w", buffering=1, encoding="utf-8")
    sys.stdout, sys.stderr = TeeStream(sys.__stdout__, log_file), TeeStream(sys.__stderr__, log_file)
    print(f"\n{'='*80}\nTraining session started\ntime: {datetime.now().isoformat(timespec='seconds')}\nlog file: {log_path}\n{'='*80}", flush=True)
    return log_file


def discover_valid_samples(data_root, traj_per_sample, preprocessed_name):
    root = Path(data_root)
    if not root.exists(): raise FileNotFoundError(root)
    if not root.is_dir(): raise NotADirectoryError(root)
    samples = sorted(x for x in root.iterdir() if x.is_dir()); valid = []
    print(f"[rank 0] scanning {len(samples)} candidate directories...", flush=True)
    for i, path in enumerate(samples, 1):
        gt_path = path / "annotations.npy"; ev_path = path / "event_representations" / f"{preprocessed_name}.h5"
        if not gt_path.exists() or not ev_path.exists(): continue
        try: gt = np.load(str(gt_path), allow_pickle=True).item()
        except Exception as exc:
            print(f"[rank 0] skip {path.name}: annotations error: {exc}", flush=True); continue
        if "occluded" in gt and len(gt["occluded"]) > traj_per_sample: valid.append(path.name)
        if i % 200 == 0 or i == len(samples): print(f"[rank 0] scan {i}/{len(samples)}, valid={len(valid)}", flush=True)
    print(f"[rank 0] found {len(valid)} valid samples", flush=True); return valid


class RandomEventKubricDataset(EventKubricDataset):
    def __init__(self, data_root, seq_len=24, traj_per_sample=256, preprocessed_name="event_stack_v1",
                 deterministic_points=False, sample_names: Optional[Sequence[str]] = None):
        if traj_per_sample < 1: raise ValueError("traj_per_sample must be >=1")
        if sample_names is None:
            super().__init__(data_root=data_root, seq_len=seq_len, traj_per_sample=traj_per_sample,
                             sample_vis_1st_frame=False, preprocessed_name=preprocessed_name)
        else:
            torch.utils.data.Dataset.__init__(self)
            self.data_root, self.traj_per_sample, self.sample_vis_1st_frame, self.seq_len = data_root, traj_per_sample, False, seq_len
            self.pad_bounds, self.resize_lim, self.resize_delta, self.max_crop_offset = [0, 25], [0.75, 1.25], 0.05, 15
            self.preprocessed_name, self.indices, self.samples = preprocessed_name, np.arange(3, 93, 3)[3:-3], [str(x) for x in sample_names]
        self.deterministic_points = deterministic_points

    def __getitem__(self, index):
        seq_name = self.samples[index]; seq_path = Path(self.data_root) / seq_name
        traj_2d, visibility, visible_pts_inds = self.load_ground_truth(seq_path, seq_name)
        if traj_2d.ndim != 3 or traj_2d.shape[-1] < 2: raise RuntimeError(f"{seq_name}: invalid trajectory {tuple(traj_2d.shape)}")
        if visibility.shape != traj_2d.shape[:2]: raise RuntimeError(f"{seq_name}: visibility shape mismatch")
        visibility = visibility.bool(); n_total = traj_2d.shape[1]
        if n_total < 1: raise RuntimeError(f"{seq_name}: no trajectories")
        preferred = torch.unique(torch.as_tensor(visible_pts_inds, dtype=torch.long).flatten())
        if preferred.numel() and (torch.any(preferred < 0) or torch.any(preferred >= n_total)): raise RuntimeError(f"{seq_name}: invalid point indices")
        ever_visible = visibility.any(0); queryable = torch.nonzero(ever_visible, as_tuple=False).squeeze(1)
        if queryable.numel() == 0: raise RuntimeError(f"{seq_name}: no queryable track")
        candidates = preferred[ever_visible[preferred]] if preferred.numel() else preferred
        if candidates.numel() == 0: candidates = queryable
        n = candidates.numel()
        if n >= self.traj_per_sample:
            local = torch.arange(self.traj_per_sample) if self.deterministic_points else torch.randperm(n)[:self.traj_per_sample]
        elif self.deterministic_points:
            local = torch.arange(self.traj_per_sample) % n
        else:
            local = torch.cat([torch.randperm(n), torch.randint(0, n, (self.traj_per_sample - n,))])
        selected = candidates[local]
        trajs, visibles = traj_2d[:, selected].float(), visibility[:, selected]
        if trajs.shape[0] != self.seq_len: raise RuntimeError(f"{seq_name}: trajectory length != seq_len")
        valids = torch.ones((self.seq_len, self.traj_per_sample), dtype=torch.float32)
        ev = self.normalize_representation(self.load_preprocessed_representations(seq_path))
        if ev.ndim != 4 or ev.shape[0] != trajs.shape[0]: raise RuntimeError(f"{seq_name}: invalid event representation")
        qframe = visibles.to(torch.int64).argmax(0); point_idx = torch.arange(visibles.shape[1])
        qcoord = trajs[qframe, point_idx, :2]
        if not torch.isfinite(qcoord).all(): raise RuntimeError(f"{seq_name}: non-finite query")
        queries = torch.cat([qframe[:, None], qcoord], 1)
        return EtapData(voxels=ev, rgbs=None, trajectory=trajs, visibility=visibles, valid=valids, query_points=queries, seq_name=seq_name)


def collate_etap(batch):
    if not batch: raise ValueError("empty batch")
    return EtapData(voxels=torch.stack([b.voxels for b in batch]), rgbs=None,
                    trajectory=torch.stack([b.trajectory for b in batch]), visibility=torch.stack([b.visibility for b in batch]),
                    valid=torch.stack([b.valid for b in batch]), query_points=torch.stack([b.query_points for b in batch]),
                    seq_name=[b.seq_name for b in batch])


def move_to_device(sample, device):
    for field in dataclasses.fields(sample):
        value = getattr(sample, field.name)
        if torch.is_tensor(value): setattr(sample, field.name, value.to(device, non_blocking=True))
    return sample


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1")); distributed = world_size > 1
    if world_size < 1: raise ValueError("WORLD_SIZE must be >=1")
    if distributed:
        if not torch.cuda.is_available(): raise RuntimeError("NCCL requires CUDA")
        local_rank = int(os.environ["LOCAL_RANK"])
        if not 0 <= local_rank < torch.cuda.device_count(): raise RuntimeError(f"invalid LOCAL_RANK={local_rank}")
        torch.cuda.set_device(local_rank); dist.init_process_group("nccl")
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            if not 0 <= local_rank < torch.cuda.device_count(): raise RuntimeError(f"invalid LOCAL_RANK={local_rank}")
            torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return distributed, dist.get_rank() if distributed else 0, local_rank, world_size, device


def cleanup_distributed(distributed):
    if distributed and dist.is_available() and dist.is_initialized(): dist.destroy_process_group()


def is_main_process(rank): return rank == 0


def reduce_mean(value, distributed):
    if not distributed: return value
    value = value.detach().clone(); dist.all_reduce(value); return value / dist.get_world_size()


def reduce_sum(value, distributed):
    if not distributed: return value
    value = value.detach().clone(); dist.all_reduce(value); return value


def reduce_max(value, distributed):
    if not distributed: return value
    value = value.detach().clone(); dist.all_reduce(value, op=dist.ReduceOp.MAX); return value


def all_ranks_finite(value, distributed):
    finite = torch.isfinite(value.detach()).all().to(device=value.device, dtype=torch.int32)
    if distributed: dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    return bool(finite.item())


def get_scheduled_lr(step, base_lr, min_lr, max_steps, warmup_steps, warmup_start_lr, schedule_start_step=0):
    if step < schedule_start_step: return base_lr
    rel = step - schedule_start_step; total = max(max_steps - schedule_start_step, 1)
    warmup = min(max(int(warmup_steps), 0), total)
    if warmup > 0 and rel < warmup:
        if warmup == 1: return base_lr
        return warmup_start_lr + rel / float(warmup - 1) * (base_lr - warmup_start_lr)
    decay = max(total - warmup, 1); dstep = min(max(rel - warmup, 0), decay - 1)
    progress = 1.0 if decay == 1 else dstep / float(decay - 1)
    return float(min_lr + (base_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress)))


def safe_masked_mean(values, mask):
    mask = mask.to(values.dtype)
    while mask.ndim < values.ndim: mask = mask.unsqueeze(-1)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def get_scalar(output, key, reference):
    value = output.get(key)
    if value is None: return reference.new_zeros(())
    if not torch.is_tensor(value): value = reference.new_tensor(value)
    value = value.float()
    return value.mean().reshape(()) if value.numel() != 1 else value.reshape(())


def compute_losses(output, trajectory, visibility, valid, window_step=4, ltp_loss_weight=0.1,
                   occluded_track_weight=0.2, event_weight_reg_weight=0.0, marginal_prior_reg_weight=0.0):
    train_data = output.get("train_data")
    if train_data is None or len(train_data) != 3: raise RuntimeError("model returned invalid train_data")
    all_coords, all_vis, query_mask = train_data
    if not all_coords or len(all_coords) != len(all_vis): raise RuntimeError("invalid training windows")
    trajectory, visibility, valid, query_mask = trajectory.float(), visibility.bool(), valid.bool(), query_mask.bool()
    shape = trajectory.shape[:-1]
    if visibility.shape != shape or valid.shape != shape or query_mask.shape != shape: raise RuntimeError("GT/mask shape mismatch")

    ltp_total, lvis_total = trajectory.new_zeros(()), trajectory.new_zeros(())
    ltp_count = lvis_count = 0
    for win_idx, coords_iters in enumerate(all_coords):
        if not coords_iters: raise RuntimeError(f"window {win_idx}: no iterations")
        start = win_idx * window_step; win_t = coords_iters[0].shape[1]; end = start + win_t
        if end > trajectory.shape[1]: raise RuntimeError(f"window {win_idx} exceeds sequence")
        gt_xy, gt_vis = trajectory[:, start:end], visibility[:, start:end]
        gt_valid, qmask = valid[:, start:end], query_mask[:, start:end]
        support = gt_valid & qmask; denom = support.float().sum().clamp_min(1.0)
        num_iters = len(coords_iters)
        for itr, pred in enumerate(coords_iters):
            if pred.shape != gt_xy.shape: raise RuntimeError(f"window {win_idx}, iter {itr}: shape mismatch")
            iter_weight = 0.8 ** (num_iters - 1 - itr)
            l1 = (pred.float() - gt_xy).abs().mean(-1)
            point_w = torch.where(gt_vis, torch.ones_like(l1), torch.full_like(l1, float(occluded_track_weight))) * support.to(l1.dtype)
            ltp_total = ltp_total + iter_weight * (l1 * point_w).sum() / denom; ltp_count += 1
        vis_pred = all_vis[win_idx]
        if vis_pred.shape != gt_vis.shape: raise RuntimeError(f"window {win_idx}: visibility shape mismatch")
        bce = F.binary_cross_entropy(vis_pred.float().clamp(1e-4, 1 - 1e-4), gt_vis.float(), reduction="none")
        lvis_total = lvis_total + safe_masked_mean(bce, support); lvis_count += 1

    ltp, lvis = ltp_total / max(ltp_count, 1), lvis_total / max(lvis_count, 1)
    ew = get_scalar(output, "event_weight_reg", trajectory)
    mprior = get_scalar(output, "marginal_prior_reg", trajectory)
    loss = ltp_loss_weight * ltp + lvis
    if event_weight_reg_weight > 0: loss = loss + event_weight_reg_weight * ew
    if marginal_prior_reg_weight > 0: loss = loss + marginal_prior_reg_weight * mprior
    return {
        "loss": loss, "ltp": ltp.detach(), "lvis": lvis.detach(), "event_weight_reg": ew.detach(),
        "marginal_prior_reg": mprior.detach(),
        "marginal_correction_norm_mean": get_scalar(output, "marginal_correction_norm_mean", trajectory).detach(),
        "marginal_correction_norm_max": get_scalar(output, "marginal_correction_norm_max", trajectory).detach(),
        "marginal_confidence_mean": get_scalar(output, "marginal_confidence_mean", trajectory).detach(),
    }

@torch.no_grad()
def validate(model, loader, device, args, distributed):
    model.eval(); epe_sum = torch.tensor(0.0, device=device); epe_count = torch.tensor(0.0, device=device)
    vis_correct = torch.tensor(0.0, device=device); vis_count = torch.tensor(0.0, device=device)
    for sample in loader:
        sample = move_to_device(sample, device); output = model(sample.voxels, sample.query_points, iters=args.iters, is_train=False)
        coords, vis = output["coords_predicted"], output["vis_predicted"]
        gt_xy, gt_vis, valid = sample.trajectory.float(), sample.visibility.bool(), sample.valid.bool()
        if coords.shape != gt_xy.shape or vis.shape != gt_vis.shape: raise RuntimeError("validation output shape mismatch")
        T = gt_xy.shape[1]; qf = sample.query_points[..., 0].long()
        if torch.any(qf < 0) or torch.any(qf >= T): raise RuntimeError("validation query outside sequence")
        mask = valid & (torch.arange(T, device=device)[None, :, None] >= qf[:, None, :])
        visible_mask = gt_vis & mask
        epe = torch.linalg.vector_norm(coords.float() - gt_xy, dim=-1)
        epe_sum += (epe * visible_mask.float()).sum(); epe_count += visible_mask.float().sum()
        vis_correct += (((vis > 0.5) == gt_vis) & mask).float().sum(); vis_count += mask.float().sum()
    epe_sum, epe_count = reduce_sum(epe_sum, distributed), reduce_sum(epe_count, distributed)
    vis_correct, vis_count = reduce_sum(vis_correct, distributed), reduce_sum(vis_count, distributed)
    model.train()
    return {"epe": (epe_sum / epe_count.clamp_min(1)).item(), "vis_acc": (vis_correct / vis_count.clamp_min(1)).item()}


def save_checkpoint(path, model, optimizer, scaler, step, args, rank, best_epe=float("inf"), best_step=-1):
    if not is_main_process(rank): return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    m = model.module if isinstance(model, DDP) else model
    torch.save({"model_name": "SEPT", "step": step, "model": m.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "scaler": scaler.state_dict() if scaler is not None else None, "args": vars(args),
                "best_epe": float(best_epe), "best_step": int(best_step)}, path)
    print(f"[rank 0] saved checkpoint: {path} | step={step} | best_epe={best_epe:.4f} | best_step={best_step}", flush=True)


def load_checkpoint(path, model, optimizer=None, scaler=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location); m = model.module if isinstance(model, DDP) else model
    m.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and ckpt.get("optimizer") is not None: optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None: scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt.get("step", 0)), float(ckpt.get("best_epe", float("inf"))), int(ckpt.get("best_step", -1))


def load_initial_weights(path, model, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    if not isinstance(state, dict): raise RuntimeError(f"Unsupported checkpoint format: {path}")
    normalized = {}
    for key, value in state.items():
        new = key; changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model."):
                if new.startswith(prefix): new = new[len(prefix):]; changed = True
        normalized[new] = value
    current = model.state_dict(); compatible, mismatch = {}, []
    for key, value in normalized.items():
        if key in current:
            if current[key].shape == value.shape: compatible[key] = value
            else: mismatch.append((key, tuple(value.shape), tuple(current[key].shape)))
    if not compatible: raise RuntimeError(f"No compatible parameters in {path}")
    incompatible = model.load_state_dict(compatible, strict=False)
    print(f"Initialized from {path}: loaded={len(compatible)}, missing={len(incompatible.missing_keys)}, "
          f"unexpected={len(set(normalized)-set(current))}, shape_mismatch={len(mismatch)}", flush=True)
    for key, src, dst in mismatch[:10]: print(f"  mismatch {key}: checkpoint={src}, model={dst}", flush=True)


def validate_split_manifest(manifest, split_path):
    if "splits" not in manifest: raise RuntimeError(f"{split_path}: missing splits")
    stored = manifest["splits"]; required = {"train", "test", "val"}
    if required - set(stored): raise RuntimeError(f"{split_path}: missing {sorted(required-set(stored))}")
    splits = {name: [str(x) for x in stored[name]] for name in ("train", "test", "val")}
    assigned = splits["train"] + splits["test"] + splits["val"]
    if len(assigned) != len(set(assigned)) or not splits["train"]: raise RuntimeError(f"{split_path}: invalid/empty split")
    return splits


def create_split_file_if_needed(data_root, split_path, split_seed, traj_per_sample, preprocessed_name):
    if split_path.exists(): return
    samples = discover_valid_samples(data_root, traj_per_sample, preprocessed_name)
    if not samples or len(samples) != len(set(samples)): raise RuntimeError("no valid/unique samples")
    samples = sorted(samples); random.Random(split_seed).shuffle(samples); n = len(samples)
    ntrain, ntest = int(n * SPLIT_RATIOS["train"]), int(n * SPLIT_RATIOS["test"])
    if ntrain <= 0: raise RuntimeError("training split would be empty")
    splits = {"train": samples[:ntrain], "test": samples[ntrain:ntrain+ntest], "val": samples[ntrain+ntest:]}
    manifest = {"version": 3, "created_at_utc": datetime.now(timezone.utc).isoformat(), "data_root": str(Path(data_root).resolve()),
                "preprocessed_name": preprocessed_name, "traj_per_sample_at_scan": traj_per_sample, "split_seed": split_seed,
                "ratios": SPLIT_RATIOS, "num_samples": n, "counts": {k: len(v) for k, v in splits.items()}, "splits": splits}
    split_path.parent.mkdir(parents=True, exist_ok=True); tmp = split_path.with_name(f".{split_path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f: json.dump(manifest, f, indent=2, ensure_ascii=False)
        os.replace(tmp, split_path)
    finally:
        if tmp.exists(): tmp.unlink()
    print(f"[rank 0] created split: {split_path} | train={len(splits['train'])} test={len(splits['test'])} val={len(splits['val'])}", flush=True)


def load_or_create_data_split(data_root, split_file, split_seed, traj_per_sample, preprocessed_name, rank, distributed):
    split_path = Path(data_root) / "etap_split_90_05_05.json" if split_file is None else Path(split_file)
    if distributed:
        err = None
        if is_main_process(rank):
            try: create_split_file_if_needed(data_root, split_path, split_seed, traj_per_sample, preprocessed_name)
            except Exception: err = traceback.format_exc()
        box = [err]; dist.broadcast_object_list(box, src=0)
        if box[0] is not None: raise RuntimeError(f"Rank 0 split creation failed:\n{box[0]}")
    else: create_split_file_if_needed(data_root, split_path, split_seed, traj_per_sample, preprocessed_name)
    if not split_path.exists(): raise FileNotFoundError(split_path)
    with split_path.open("r", encoding="utf-8") as f: manifest = json.load(f)
    return validate_split_manifest(manifest, split_path), split_path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_root", required=True); p.add_argument("--val_root", default=None)
    p.add_argument("--preprocessed_name", default="event_stack_v1"); p.add_argument("--split_file", default=None); p.add_argument("--split_seed", type=int, default=None)
    p.add_argument("--output_dir", default="outputs/sept_marginal_prior"); p.add_argument("--resume", default=None); p.add_argument("--init_checkpoint", default=None)
    p.add_argument("--resolution", type=int, default=512); p.add_argument("--seq_len", type=int, default=24); p.add_argument("--traj_per_sample", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=1); p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--window_len", type=int, default=8); p.add_argument("--stride", type=int, default=4); p.add_argument("--iters", type=int, default=4)

    p.add_argument("--use-event-weighting", "--use_event_weighting", dest="use_event_weighting", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--event_weight_hidden", type=int, default=8); p.add_argument("--event_weight_downsample", type=int, default=4)
    p.add_argument("--event_weight_strength", type=float, default=1.0); p.add_argument("--event_weight_reg_weight", type=float, default=0.0)

    p.add_argument("--use-marginalized-prior", "--use_marginalized_prior", dest="use_marginalized_prior",
                   action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--marginal_obs_weight", type=float, default=1.0,
                   help="Diagonal observation information used to build the local quadratic prior.")
    p.add_argument("--marginal_smooth_weight", type=float, default=1.0,
                   help="Second-difference information used before Schur marginalization.")
    p.add_argument("--marginal_update_weight", type=float, default=0.25,
                   help="Step size of the preconditioned Schur-prior coordinate correction.")
    p.add_argument("--marginal_confidence_floor", type=float, default=0.10,
                   help="Minimum prior confidence for tracks with low predicted visibility.")
    p.add_argument("--marginal-detach-state", "--marginal_detach_state", dest="marginal_detach_state",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--marginal-velocity-init", "--marginal_velocity_init", dest="marginal_velocity_init",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--marginal_velocity_clip", type=float, default=4.0,
                   help="Per-frame velocity norm cap in feature-map pixels; 0 disables.")
    p.add_argument("--marginal-feature-memory", "--marginal_feature_memory", dest="marginal_feature_memory",
                   action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--marginal_prior_reg_weight", type=float, default=0.0,
                   help="Optional extra quadratic prior loss; 0 keeps the ablation forward-only.")

    p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--min_lr", type=float, default=5e-5)
    p.add_argument("--warmup_steps", type=int, default=1000); p.add_argument("--warmup_start_lr", type=float, default=5e-5)
    p.add_argument("--lr_schedule_start_step", type=int, default=0); p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--occluded_track_weight", type=float, default=0.2)
    p.add_argument("--max_steps", type=int, default=100000); p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=5000); p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--amp", choices=["none", "fp16", "bf16"], default="bf16"); p.add_argument("--clip_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--loss_alert_threshold", type=float, default=20.0)
    return p.parse_args()


def validate_args(a):
    for name in ("resolution","seq_len","traj_per_sample","batch_size","window_len","stride","iters","event_weight_hidden",
                 "event_weight_downsample","max_steps","log_every","save_every","val_every"):
        if getattr(a, name) < 1: raise ValueError(f"--{name} must be >=1")
    if a.stride > a.window_len or a.num_workers < 0: raise ValueError("invalid stride/num_workers")
    if a.lr <= 0 or a.min_lr < 0 or a.min_lr > a.lr or a.warmup_steps < 0 or a.warmup_start_lr < 0: raise ValueError("invalid LR settings")
    if a.lr_schedule_start_step < 0 or a.weight_decay < 0 or a.clip_grad_norm < 0 or a.occluded_track_weight < 0: raise ValueError("invalid optimization setting")
    if not 0 <= a.event_weight_strength <= 1: raise ValueError("event_weight_strength must be in [0,1]")
    if a.event_weight_reg_weight < 0 or a.marginal_obs_weight <= 0 or a.marginal_smooth_weight < 0: raise ValueError("invalid module setting")
    if a.marginal_update_weight < 0 or not 0 <= a.marginal_confidence_floor <= 1 or a.marginal_velocity_clip < 0: raise ValueError("invalid marginal-prior setting")
    if a.marginal_prior_reg_weight < 0 or a.loss_alert_threshold < 0: raise ValueError("loss weights/threshold must be >=0")
    if a.resume is not None and a.init_checkpoint is not None: raise ValueError("use --resume or --init_checkpoint, not both")
    if a.seq_len != 24: print("Warning: EventKubric indices are configured for 24 frames.", flush=True)


@record
def main():
    args = parse_args(); validate_args(args)
    distributed, rank, local_rank, world_size, device = init_distributed()
    log_file = setup_logging(args.output_dir, rank, append=True)
    try:
        seed = args.seed + rank; torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
        if is_main_process(rank):
            print("========== Arguments ==========", flush=True)
            for key, value in sorted(vars(args).items()): print(f"{key}: {value}", flush=True)
            print(f"================================\nworld_size={world_size} device={device} global_batch={args.batch_size*world_size}", flush=True)

        split_seed = args.seed if args.split_seed is None else args.split_seed
        splits, split_path = load_or_create_data_split(args.train_root, args.split_file, split_seed, args.traj_per_sample,
                                                       args.preprocessed_name, rank, distributed)
        args.split_file, args.split_seed = str(split_path), split_seed
        train_ds = RandomEventKubricDataset(args.train_root, args.seq_len, args.traj_per_sample, args.preprocessed_name, False, splits["train"])
        val_ds = RandomEventKubricDataset(args.train_root, args.seq_len, args.traj_per_sample, args.preprocessed_name, True, splits["val"]) if splits["val"] else None
        test_ds = RandomEventKubricDataset(args.train_root, args.seq_len, args.traj_per_sample, args.preprocessed_name, True, splits["test"]) if splits["test"] else None
        if not len(train_ds): raise RuntimeError("empty training split")
        train_name_to_index = {str(name): i for i, name in enumerate(train_ds.samples)}
        first = train_ds[0]; num_in_channels = int(first.voxels.shape[1]); del first
        if is_main_process(rank):
            print(f"split={split_path} | train={len(train_ds)} val={len(val_ds) if val_ds else 0} test={len(test_ds) if test_ds else 0} channels={num_in_channels}", flush=True)

        train_sampler = DistributedSampler(train_ds, world_size, rank, shuffle=True, drop_last=True) if distributed else None
        val_sampler = DistributedSampler(val_ds, world_size, rank, shuffle=False, drop_last=False) if distributed and val_ds else None
        test_sampler = DistributedSampler(test_ds, world_size, rank, shuffle=False, drop_last=False) if distributed and test_ds else None

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, shuffle=train_sampler is None,
                                  num_workers=args.num_workers, pin_memory=device.type=="cuda", drop_last=True, collate_fn=collate_etap,
                                  persistent_workers=args.num_workers > 0)
        if len(train_loader) == 0: raise RuntimeError("empty train DataLoader")
        def eval_loader(ds, sampler):
            if ds is None: return None
            workers = 0 if args.num_workers == 0 else max(1, args.num_workers // 2)
            return DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=False, num_workers=workers,
                              pin_memory=device.type=="cuda", drop_last=False, collate_fn=collate_etap, persistent_workers=workers > 0)
        val_loader, test_loader = eval_loader(val_ds, val_sampler), eval_loader(test_ds, test_sampler)

        model = SEPT(window_len=args.window_len, stride=args.stride, model_resolution=(args.resolution, args.resolution),
                          num_in_channels=num_in_channels, cache_features=False, use_event_weighting=args.use_event_weighting,
                          event_weight_hidden=args.event_weight_hidden, event_weight_downsample=args.event_weight_downsample,
                          event_weight_strength=args.event_weight_strength, use_marginalized_prior=args.use_marginalized_prior,
                          marginal_obs_weight=args.marginal_obs_weight, marginal_smooth_weight=args.marginal_smooth_weight,
                          marginal_update_weight=args.marginal_update_weight, marginal_confidence_floor=args.marginal_confidence_floor,
                          marginal_detach_state=args.marginal_detach_state, marginal_velocity_init=args.marginal_velocity_init,
                          marginal_velocity_clip=args.marginal_velocity_clip, marginal_feature_memory=args.marginal_feature_memory).to(device)
        if args.init_checkpoint: load_initial_weights(args.init_checkpoint, model, map_location=device)
        if distributed: model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        amp_enabled = args.amp != "none" and device.type == "cuda"
        amp_dtype = torch.float16 if args.amp == "fp16" else torch.bfloat16
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16" and device.type == "cuda")
        if args.amp != "none" and device.type != "cuda" and is_main_process(rank): print("AMP disabled because CUDA is unavailable.", flush=True)

        global_step, best_epe, best_step = 0, float("inf"), -1
        if args.resume:
            global_step, best_epe, best_step = load_checkpoint(args.resume, model, optimizer, scaler, device)
            resume_lr = get_scheduled_lr(global_step, args.lr, args.min_lr, args.max_steps, args.warmup_steps,
                                         args.warmup_start_lr, args.lr_schedule_start_step)
            for group in optimizer.param_groups: group["lr"] = resume_lr
            if is_main_process(rank):
                print(f"resumed {args.resume}: step={global_step} lr={resume_lr:.3e} | "
                      f"best_epe={best_epe:.4f} best_step={best_step}", flush=True)

        model.train(); start_time = time.time(); epoch = 0
        while global_step < args.max_steps:
            if device.type == "cuda" and global_step % 1000 == 0: torch.cuda.empty_cache()
            if train_sampler is not None: train_sampler.set_epoch(epoch)
            for batch_index, sample in enumerate(train_loader):
                if global_step >= args.max_steps: break
                current_lr = get_scheduled_lr(global_step, args.lr, args.min_lr, args.max_steps, args.warmup_steps,
                                              args.warmup_start_lr, args.lr_schedule_start_step)
                for group in optimizer.param_groups: group["lr"] = current_lr
                sample = move_to_device(sample, device); optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                    output = model(sample.voxels, sample.query_points, iters=args.iters, is_train=True)
                losses = compute_losses(output, sample.trajectory, sample.visibility, sample.valid, window_step=args.window_len // 2,
                                        ltp_loss_weight=0.1, occluded_track_weight=args.occluded_track_weight,
                                        event_weight_reg_weight=args.event_weight_reg_weight,
                                        marginal_prior_reg_weight=args.marginal_prior_reg_weight)
                loss = losses["loss"]
                if not all_ranks_finite(loss, distributed):
                    if is_main_process(rank): print(f"[NON-FINITE LOSS] step={global_step} loss={loss.detach().float().item()}", flush=True)
                    optimizer.zero_grad(set_to_none=True); continue

                grad_norm = loss.detach().new_zeros(())
                if args.amp == "fp16" and device.type == "cuda":
                    scaler.scale(loss).backward()
                    if args.clip_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm, error_if_nonfinite=False)
                        if not all_ranks_finite(grad_norm, distributed):
                            if is_main_process(rank): print(f"[NON-FINITE GRAD] step={global_step} grad_norm={grad_norm.float().item()}", flush=True)
                            optimizer.zero_grad(set_to_none=True); scaler.update(); continue
                    scaler.step(optimizer); scaler.update()
                else:
                    loss.backward()
                    if args.clip_grad_norm > 0:
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm, error_if_nonfinite=False)
                        if not all_ranks_finite(grad_norm, distributed):
                            if is_main_process(rank): print(f"[NON-FINITE GRAD] step={global_step} grad_norm={grad_norm.float().item()}", flush=True)
                            optimizer.zero_grad(set_to_none=True); continue
                    optimizer.step()
                global_step += 1

                loss_mean = reduce_mean(loss.detach().float(), distributed); ltp_mean = reduce_mean(losses["ltp"].float(), distributed)
                loss_value, ltp_value = float(loss_mean.item()), float(ltp_mean.item())
                periodic = global_step % args.log_every == 0
                alert = (not np.isfinite(loss_value) or not np.isfinite(ltp_value) or
                         (global_step > 10000 and max(loss_value, ltp_value) > args.loss_alert_threshold))
                if periodic or alert:
                    lvis = reduce_mean(losses["lvis"].float(), distributed)
                    grad = reduce_mean(grad_norm.detach().float(), distributed) if torch.is_tensor(grad_norm) else torch.tensor(0.0, device=device)
                    ew = reduce_mean(losses["event_weight_reg"].float(), distributed)
                    mprior = reduce_mean(losses["marginal_prior_reg"].float(), distributed)
                    mpcorr = reduce_mean(losses["marginal_correction_norm_mean"].float(), distributed)
                    mpcorrmax = reduce_max(losses["marginal_correction_norm_max"].float(), distributed)
                    mpconf = reduce_mean(losses["marginal_confidence_mean"].float(), distributed)
                    if is_main_process(rank):
                        module = f" | ewreg {ew.item():.5f}" if args.use_event_weighting else ""
                        if args.use_marginalized_prior:
                            module += (f" | mprior {mprior.item():.5f}"
                                       f" | mp_corr_mean/max {mpcorr.item():.3f}/{mpcorrmax.item():.3f}"
                                       f" | mp_conf {mpconf.item():.3f}")
                        print(f"[{'LOSS ALERT' if alert else 'TRAIN'}] step {global_step:07d} | epoch {epoch:04d} | "
                              f"loss {loss_value:.5f} | ltp {ltp_value:.5f} | lvis {lvis.item():.5f} | grad {grad.item():.3f} | "
                              f"lr {current_lr:.3e} | time {(time.time()-start_time)/60:.1f} min{module}", flush=True)

                if alert:
                    names = [str(x) for x in sample.seq_name] if isinstance(sample.seq_name, (list, tuple)) else [str(sample.seq_name)]
                    info = {"rank": rank, "local_rank": local_rank, "epoch": epoch, "batch_index": batch_index, "global_step": global_step,
                            "local_loss": float(loss.detach().float().item()), "local_ltp": float(losses["ltp"].float().item()),
                            "local_lvis": float(losses["lvis"].float().item()), "lr": float(current_lr),
                            "marginal_correction_max": float(losses["marginal_correction_norm_max"].float().item()),
                            "marginal_confidence": float(losses["marginal_confidence_mean"].float().item()),
                            "samples": [{"dataset_index": train_name_to_index.get(name, -1), "seq_name": name,
                                         "path": str(Path(args.train_root)/name)} for name in names]}
                    gathered = [None for _ in range(world_size)] if distributed else [info]
                    if distributed: dist.all_gather_object(gathered, info)
                    if is_main_process(rank):
                        print("[LOSS ALERT] Current samples:", flush=True)
                        for x in gathered:
                            print(f"  rank={x['rank']} local_rank={x['local_rank']} epoch={x['epoch']} batch={x['batch_index']} "
                                  f"loss={x['local_loss']:.5f} ltp={x['local_ltp']:.5f} lvis={x['local_lvis']:.5f} "
                                  f"marginal_correction_max={x['marginal_correction_max']:.3f} "
                                  f"marginal_confidence={x['marginal_confidence']:.3f}", flush=True)
                            for s in x["samples"]: print(f"    dataset_index={s['dataset_index']} seq_name={s['seq_name']} path={s['path']}", flush=True)

                if global_step % args.save_every == 0:
                    save_checkpoint(Path(args.output_dir) / f"checkpoint_{global_step:07d}.pt", model, optimizer, scaler,
                                    global_step, args, rank, best_epe=best_epe, best_step=best_step)
                if val_loader is not None and global_step % args.val_every == 0:
                    metrics = validate(model, val_loader, device, args, distributed)
                    current_epe = float(metrics["epe"]); is_best = current_epe < best_epe
                    if is_best:
                        best_epe, best_step = current_epe, global_step
                        save_checkpoint(Path(args.output_dir) / "checkpoint_best.pt", model, optimizer, scaler,
                                        global_step, args, rank, best_epe=best_epe, best_step=best_step)
                    if is_main_process(rank):
                        mark = " | NEW BEST" if is_best else ""
                        print(f"[val] step {global_step:07d} | EPE {current_epe:.4f} | visibility acc {metrics['vis_acc']:.4f} | "
                              f"best EPE {best_epe:.4f} @ {best_step:07d} | lr {current_lr:.3e}{mark}", flush=True)
            epoch += 1

        save_checkpoint(Path(args.output_dir) / "checkpoint_last.pt", model, optimizer, scaler,
                        global_step, args, rank, best_epe=best_epe, best_step=best_step)
        if distributed: dist.barrier()

        if test_loader is not None:
            best_path = Path(args.output_dir) / "checkpoint_best.pt"
            test_step, test_val_epe = global_step, best_epe
            if best_path.exists():
                test_step, test_val_epe, best_step = load_checkpoint(best_path, model, optimizer=None, scaler=None, map_location=device)
                if distributed: dist.barrier()
                if is_main_process(rank):
                    print(f"[test] loaded validation-best checkpoint: step={test_step} | val EPE={test_val_epe:.4f}", flush=True)
            elif is_main_process(rank):
                print("[test] checkpoint_best.pt does not exist; testing the last training state.", flush=True)

            metrics = validate(model, test_loader, device, args, distributed)
            if is_main_process(rank):
                print(f"[test] checkpoint step {test_step:07d} | EPE {metrics['epe']:.4f} | "
                      f"visibility acc {metrics['vis_acc']:.4f}", flush=True)
    finally:
        cleanup_distributed(distributed)
        if log_file is not None:
            try: log_file.flush()
            except Exception: pass


if __name__ == "__main__":
    main()
