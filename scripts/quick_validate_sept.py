#!/usr/bin/env python3
"""
Fast SEPT validation using the SAME JSON split as training.

Key properties
--------------
1. Reads exactly the existing split JSON used by training:
       manifest["splits"]["val"]
2. Randomly selects a FIXED subset of validation sequences (default: 300).
3. Saves the selected sequence names to:
       <out_dir>/selected_val_subset.json
   and reuses that exact subset on later runs.
4. Uses deterministic_points=True, matching the training script's val/test setup.
5. Scans existing checkpoints WITHOUT retraining and reports:
       - old EPE (same semantics as current training validator, t >= query frame)
       - post-query EPE (t > query frame)
       - delta_avg
       - AJ
       - OA
       - best visibility threshold selected by AJ
6. Optionally sweeps inference-only:
       - EventImportanceWeighter strength
       - marginal prior update_weight

Recommended workflow
--------------------
Stage 1: screen checkpoints on 300 fixed val sequences.
Stage 2: keep the best 2-3 checkpoints/settings and evaluate them on full val.
Stage 3: freeze checkpoint + thresholds/hyperparameters, then evaluate test/real benchmarks.

Example
-------
python scripts/quick_validate_sept.py \
    --runs outputs/full \
    --data_root /path/to/EventKubric \
    --split_json /path/to/EventKubric/etap_split_80_05_15.json \
    --subset_size 300 \
    --subset_seed 2026 \
    --device cuda:0

Full validation:
python scripts/quick_validate_sept.py \
    --runs outputs/full/checkpoint_0160000.pt \
    --data_root /path/to/EventKubric \
    --split_json /path/to/EventKubric/etap_split_80_05_15.json \
    --subset_size 0 \
    --device cuda:0

Inference-only Full-model sweep:
python scripts/quick_validate_sept.py \
    --runs outputs/full/checkpoint_0160000.pt \
    --data_root /path/to/EventKubric \
    --split_json /path/to/EventKubric/etap_split_80_05_15.json \
    --subset_size 300 \
    --event_strengths 0.25 0.5 0.75 1.0 \
    --marginal_weights 0.05 0.10 0.15 0.25 \
    --device cuda:0
"""

import argparse
import csv
import glob
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

import train_sept_ddp as trainlib

from src.model.etap.sept_model import SEPT


PIXEL_THRESHOLDS = (1.0, 2.0, 4.0, 8.0, 16.0)


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    p.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help=(
            "Checkpoint files, glob patterns, or run directories. "
            "A directory is searched for checkpoint_*.pt, checkpoint_best.pt, "
            "and checkpoint_last.pt."
        ),
    )

    p.add_argument(
        "--data_root",
        default=None,
        help="EventKubric root. If omitted, uses checkpoint args['train_root'].",
    )
    p.add_argument(
        "--split_json",
        default=None,
        help=(
            "Existing JSON split file used during training. "
            "If omitted, uses checkpoint args['split_file']; if still missing, "
            "falls back to <data_root>/etap_split_80_05_15.json."
        ),
    )
    p.add_argument("--split", choices=["val", "test"], default="val")

    p.add_argument(
        "--subset_size",
        type=int,
        default=300,
        help=(
            "Number of sequences randomly selected from the chosen JSON split. "
            "0 means use the entire split."
        ),
    )
    p.add_argument(
        "--subset_seed",
        type=int,
        default=2026,
        help="Seed used only to select the fixed validation subset.",
    )
    p.add_argument(
        "--subset_file",
        default=None,
        help=(
            "Optional path storing/reusing the selected subset. "
            "Default: <out_dir>/selected_<split>_subset.json"
        ),
    )
    p.add_argument(
        "--resample_subset",
        action="store_true",
        help="Ignore an existing subset_file and draw a new fixed subset.",
    )

    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="bf16")
    p.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Override the checkpoint's refinement-iteration setting.",
    )

    p.add_argument(
        "--vis_thresholds",
        type=float,
        nargs="*",
        default=[x / 20.0 for x in range(1, 20)],  # 0.05 ... 0.95
    )

    p.add_argument("--out_dir", default="quick_val_results")

    # Optional inference-only sweeps.
    p.add_argument(
        "--event_strengths",
        type=float,
        nargs="*",
        default=None,
        help="Inference-only EIW strength sweep. Requires an EIW checkpoint.",
    )
    p.add_argument(
        "--marginal_weights",
        type=float,
        nargs="*",
        default=None,
        help="Inference-only marginal update_weight sweep. Requires MWP.",
    )

    return p.parse_args()


def expand_runs(tokens: Sequence[str]) -> List[Path]:
    found: List[Path] = []

    for token in tokens:
        p = Path(token)

        if p.is_dir():
            # Numbered checkpoints + special checkpoints.
            found.extend(sorted(p.glob("checkpoint_*.pt")))
            for special in ("checkpoint_best.pt", "checkpoint_last.pt"):
                q = p / special
                if q.exists():
                    found.append(q)

        elif any(ch in token for ch in "*?[]"):
            found.extend(Path(x) for x in glob.glob(token))

        elif p.is_file():
            found.append(p)

        else:
            print(f"[warning] run/checkpoint not found: {token}", file=sys.stderr)

    # Deduplicate.
    unique = {}
    for p in found:
        unique[str(p.resolve())] = p

    def sort_key(path: Path):
        digits = "".join(ch for ch in path.stem if ch.isdigit())
        step = int(digits) if digits else 10**18
        return (str(path.parent), step, path.name)

    return sorted(unique.values(), key=sort_key)


def load_ckpt(path: Path, map_location="cpu") -> Dict:
    ckpt = torch.load(path, map_location=map_location)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError(
            f"{path}: expected checkpoint created by train_sept_ddp.py"
        )
    return ckpt


def get_ckpt_args(ckpt: Dict) -> Dict:
    a = ckpt.get("args", {})
    if hasattr(a, "__dict__"):
        a = vars(a)
    if not isinstance(a, dict):
        raise RuntimeError("checkpoint['args'] must be dict-like")
    return dict(a)


def resolve_data_and_split(first_ckpt: Dict, cli) -> Tuple[Path, Path, Dict]:
    a = get_ckpt_args(first_ckpt)

    root_value = cli.data_root or a.get("train_root")
    if not root_value:
        raise ValueError(
            "Data root is unavailable. Pass --data_root explicitly."
        )
    data_root = Path(root_value)
    if not data_root.exists():
        raise FileNotFoundError(data_root)

    split_value = cli.split_json or a.get("split_file")
    if split_value:
        split_path = Path(split_value)

        # If the stored split_file was relative, try several sensible locations.
        if not split_path.exists() and not split_path.is_absolute():
            candidates = [
                Path.cwd() / split_path,
                data_root / split_path,
                data_root / split_path.name,
            ]
            for q in candidates:
                if q.exists():
                    split_path = q
                    break
    else:
        split_path = data_root / "etap_split_80_05_15.json"

    if not split_path.exists():
        raise FileNotFoundError(
            f"Cannot find split JSON: {split_path}\n"
            "Pass the exact training split with --split_json."
        )

    return data_root, split_path, a


def read_split_json(split_path: Path, split: str) -> Tuple[Dict, List[str]]:
    with split_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if "splits" not in manifest:
        raise RuntimeError(f"{split_path}: missing key 'splits'")
    if split not in manifest["splits"]:
        raise RuntimeError(f"{split_path}: missing split '{split}'")

    names = [str(x) for x in manifest["splits"][split]]

    if not names:
        raise RuntimeError(f"{split_path}: split '{split}' is empty")
    if len(names) != len(set(names)):
        raise RuntimeError(f"{split_path}: split '{split}' contains duplicates")

    return manifest, names


def select_fixed_subset(
    all_names: List[str],
    split_path: Path,
    split_name: str,
    cli,
) -> Tuple[List[str], Path]:
    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subset_path = (
        Path(cli.subset_file)
        if cli.subset_file
        else out_dir / f"selected_{split_name}_subset.json"
    )

    # Full split: no random subset.
    if cli.subset_size <= 0 or cli.subset_size >= len(all_names):
        selected = list(all_names)
        payload = {
            "split_json": str(split_path.resolve()),
            "split": split_name,
            "subset_size": len(selected),
            "subset_seed": None,
            "full_split": True,
            "sample_names": selected,
        }
        with subset_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return selected, subset_path

    # Reuse the exact same saved subset unless explicitly asked to resample.
    if subset_path.exists() and not cli.resample_subset:
        with subset_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        selected = [str(x) for x in payload.get("sample_names", [])]
        if not selected:
            raise RuntimeError(f"{subset_path}: missing sample_names")

        missing = [x for x in selected if x not in set(all_names)]
        if missing:
            raise RuntimeError(
                f"{subset_path}: contains {len(missing)} names not present in "
                f"the current '{split_name}' split. Example: {missing[:3]}"
            )

        print(
            f"[subset] reusing {len(selected)} fixed sequences from {subset_path}"
        )
        return selected, subset_path

    # Deterministic random draw from JSON val/test list.
    rng = random.Random(cli.subset_seed)
    selected = rng.sample(all_names, k=cli.subset_size)

    payload = {
        "split_json": str(split_path.resolve()),
        "split": split_name,
        "source_split_size": len(all_names),
        "subset_size": len(selected),
        "subset_seed": cli.subset_seed,
        "full_split": False,
        "sample_names": selected,
    }

    subset_path.parent.mkdir(parents=True, exist_ok=True)
    with subset_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"[subset] sampled {len(selected)}/{len(all_names)} sequences "
        f"with seed={cli.subset_seed} -> {subset_path}"
    )
    return selected, subset_path


def build_loader(first_ckpt: Dict, cli):
    data_root, split_path, a = resolve_data_and_split(first_ckpt, cli)
    manifest, all_names = read_split_json(split_path, cli.split)
    selected_names, subset_path = select_fixed_subset(
        all_names, split_path, cli.split, cli
    )

    seq_len = int(a.get("seq_len", 24))
    traj_per_sample = int(a.get("traj_per_sample", 256))
    preprocessed_name = str(
        a.get(
            "preprocessed_name",
            manifest.get("preprocessed_name", "event_stack_v1"),
        )
    )

    # This exactly matches the training script's val/test construction:
    # deterministic_points=True and sample_names coming from the JSON split.
    ds = trainlib.RandomEventKubricDataset(
        data_root=str(data_root),
        seq_len=seq_len,
        traj_per_sample=traj_per_sample,
        preprocessed_name=preprocessed_name,
        deterministic_points=True,
        sample_names=selected_names,
    )

    loader = DataLoader(
        ds,
        batch_size=cli.batch_size,
        shuffle=False,
        num_workers=cli.num_workers,
        pin_memory=str(cli.device).startswith("cuda"),
        drop_last=False,
        collate_fn=trainlib.collate_etap,
        persistent_workers=cli.num_workers > 0,
    )

    first = ds[0]
    num_in_channels = int(first.voxels.shape[1])

    print(
        f"[data] split_json={split_path}\n"
        f"[data] source {cli.split} size={len(all_names)}, "
        f"selected={len(selected_names)}, subset_file={subset_path}\n"
        f"[data] seq_len={seq_len}, traj_per_sample={traj_per_sample}, "
        f"channels={num_in_channels}, deterministic_points=True"
    )

    return loader, num_in_channels, selected_names


def normalize_state_dict(state):
    out = {}
    for key, value in state.items():
        new = key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model."):
                if new.startswith(prefix):
                    new = new[len(prefix):]
                    changed = True
        out[new] = value
    return out


def build_model(ckpt: Dict, num_in_channels: int, device: torch.device):
    a = get_ckpt_args(ckpt)
    resolution = int(a.get("resolution", 512))

    model = SEPT(
        window_len=int(a.get("window_len", 8)),
        stride=int(a.get("stride", 4)),
        model_resolution=(resolution, resolution),
        num_in_channels=num_in_channels,
        cache_features=False,

        use_event_weighting=bool(a.get("use_event_weighting", False)),
        event_weight_hidden=int(a.get("event_weight_hidden", 8)),
        event_weight_downsample=int(a.get("event_weight_downsample", 4)),
        event_weight_strength=float(a.get("event_weight_strength", 1.0)),
        event_weight_normalize=bool(a.get("event_weight_normalize", True)),

        use_marginalized_prior=bool(a.get("use_marginalized_prior", False)),
        marginal_obs_weight=float(a.get("marginal_obs_weight", 1.0)),
        marginal_smooth_weight=float(a.get("marginal_smooth_weight", 1.0)),
        marginal_update_weight=float(a.get("marginal_update_weight", 0.25)),
        marginal_confidence_floor=float(
            a.get("marginal_confidence_floor", 0.10)
        ),
        marginal_detach_state=bool(a.get("marginal_detach_state", True)),
        marginal_velocity_init=bool(a.get("marginal_velocity_init", True)),
        marginal_velocity_clip=float(a.get("marginal_velocity_clip", 4.0)),
        marginal_feature_memory=bool(
            a.get("marginal_feature_memory", False)
        ),
    ).to(device)

    state = normalize_state_dict(ckpt["model"])
    incompatible = model.load_state_dict(state, strict=False)

    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected checkpoint keys: {incompatible.unexpected_keys[:10]}"
        )

    if incompatible.missing_keys:
        print(
            f"[warning] missing keys ({len(incompatible.missing_keys)}): "
            f"{incompatible.missing_keys[:10]}",
            file=sys.stderr,
        )

    model.eval()
    return model


def safe_div(num, den):
    return num / den.clamp_min(1.0)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    iters,
    vis_thresholds,
    amp,
):
    vis_thresholds = [float(x) for x in vis_thresholds]
    if not vis_thresholds:
        vis_thresholds = [0.5]

    amp_enabled = amp != "none" and device.type == "cuda"
    amp_dtype = torch.float16 if amp == "fp16" else torch.bfloat16

    # EPE pooled globally, matching current training validator semantics.
    old_epe_num = torch.zeros((), device=device, dtype=torch.float64)
    old_epe_den = torch.zeros((), device=device, dtype=torch.float64)

    post_epe_num = torch.zeros((), device=device, dtype=torch.float64)
    post_epe_den = torch.zeros((), device=device, dtype=torch.float64)

    # TAP metrics are accumulated per sequence/video.
    n_seq = 0
    delta_sum = torch.zeros((), device=device, dtype=torch.float64)

    by_tau = {
        tau: {
            "aj": torch.zeros((), device=device, dtype=torch.float64),
            "oa": torch.zeros((), device=device, dtype=torch.float64),
        }
        for tau in vis_thresholds
    }

    vis_on_visible_sum = torch.zeros((), device=device, dtype=torch.float64)
    vis_on_visible_n = torch.zeros((), device=device, dtype=torch.float64)
    vis_on_occ_sum = torch.zeros((), device=device, dtype=torch.float64)
    vis_on_occ_n = torch.zeros((), device=device, dtype=torch.float64)

    for batch_idx, sample in enumerate(loader):
        sample = trainlib.move_to_device(sample, device)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled,
            dtype=amp_dtype,
        ):
            output = model(
                sample.voxels,
                sample.query_points,
                iters=iters,
                is_train=False,
            )

        pred_xy = output["coords_predicted"].float()
        pred_vis_prob = output["vis_predicted"].float()

        gt_xy = sample.trajectory.float()
        gt_vis = sample.visibility.bool()
        valid = sample.valid.bool()

        B, T, N, _ = gt_xy.shape
        qf = sample.query_points[..., 0].long()
        frame_id = torch.arange(T, device=device)[None, :, None]

        # Current training validator:
        old_mask = valid & (frame_id >= qf[:, None, :])

        # More appropriate post-query metric:
        eval_mask = valid & (frame_id > qf[:, None, :])

        epe = torch.linalg.vector_norm(pred_xy - gt_xy, dim=-1)

        old_visible = old_mask & gt_vis
        old_epe_num += (epe.double() * old_visible.double()).sum()
        old_epe_den += old_visible.double().sum()

        post_visible = eval_mask & gt_vis
        post_epe_num += (epe.double() * post_visible.double()).sum()
        post_epe_den += post_visible.double().sum()

        vis_on_visible_sum += (
            pred_vis_prob.double() * post_visible.double()
        ).sum()
        vis_on_visible_n += post_visible.double().sum()

        occ_mask = eval_mask & (~gt_vis)
        vis_on_occ_sum += (
            pred_vis_prob.double() * occ_mask.double()
        ).sum()
        vis_on_occ_n += occ_mask.double().sum()

        sqdist = ((pred_xy - gt_xy) ** 2).sum(dim=-1)

        gt_visible_eval = gt_vis & eval_mask
        gt_visible_count = (
            gt_visible_eval.sum(dim=(1, 2)).double().clamp_min(1.0)
        )

        # delta_avg does not depend on predicted visibility threshold.
        delta_per_seq = torch.zeros(
            (B,), device=device, dtype=torch.float64
        )
        within_cache = {}

        for px in PIXEL_THRESHOLDS:
            within = sqdist < px * px
            within_cache[px] = within

            correct = within & gt_vis & eval_mask
            frac = (
                correct.sum(dim=(1, 2)).double() / gt_visible_count
            )
            delta_per_seq += frac / len(PIXEL_THRESHOLDS)

        delta_sum += delta_per_seq.sum()

        # AJ / OA for each visibility threshold.
        for tau in vis_thresholds:
            pred_visible = pred_vis_prob > tau

            oa = (
                ((pred_visible == gt_vis) & eval_mask)
                .sum(dim=(1, 2))
                .double()
                /
                eval_mask.sum(dim=(1, 2)).double().clamp_min(1.0)
            )

            aj = torch.zeros(
                (B,), device=device, dtype=torch.float64
            )

            for px in PIXEL_THRESHOLDS:
                within = within_cache[px]

                is_correct = within & gt_vis

                tp = (
                    (is_correct & pred_visible & eval_mask)
                    .sum(dim=(1, 2))
                    .double()
                )

                gt_pos = (
                    (gt_vis & eval_mask)
                    .sum(dim=(1, 2))
                    .double()
                )

                false_pos = (
                    ((~gt_vis) & pred_visible)
                    | ((~within) & pred_visible)
                )

                fp = (
                    (false_pos & eval_mask)
                    .sum(dim=(1, 2))
                    .double()
                )

                aj += tp / (gt_pos + fp).clamp_min(1.0)
                aj /= 1.0  # keeps expression explicit

            aj /= len(PIXEL_THRESHOLDS)

            by_tau[tau]["aj"] += aj.sum()
            by_tau[tau]["oa"] += oa.sum()

        n_seq += B

        if (batch_idx + 1) % 25 == 0:
            print(f"  processed {n_seq} sequences", flush=True)

    if n_seq == 0:
        raise RuntimeError("No validation samples processed.")

    delta_avg = (delta_sum / n_seq).item()

    sweep = []
    for tau in vis_thresholds:
        sweep.append(
            {
                "vis_threshold": tau,
                "AJ": (by_tau[tau]["aj"] / n_seq).item(),
                "OA": (by_tau[tau]["oa"] / n_seq).item(),
                "delta_avg": delta_avg,
            }
        )

    best = max(sweep, key=lambda x: x["AJ"])
    at_05 = min(sweep, key=lambda x: abs(x["vis_threshold"] - 0.5))

    summary = {
        "num_sequences": int(n_seq),
        "EPE_old_ge_query": safe_div(
            old_epe_num, old_epe_den
        ).item(),
        "EPE_post_query": safe_div(
            post_epe_num, post_epe_den
        ).item(),
        "delta_avg": delta_avg,
        "AJ_at_0.5": at_05["AJ"],
        "OA_at_0.5": at_05["OA"],
        "best_vis_threshold_by_AJ": best["vis_threshold"],
        "best_AJ": best["AJ"],
        "OA_at_best_AJ_threshold": best["OA"],
        "mean_pred_vis_on_GT_visible": safe_div(
            vis_on_visible_sum, vis_on_visible_n
        ).item(),
        "mean_pred_vis_on_GT_occluded": safe_div(
            vis_on_occ_sum, vis_on_occ_n
        ).item(),
    }

    return summary, sweep


def model_flags(model):
    return {
        "has_eiw": model.event_weighter is not None,
        "has_mwp": model.marginal_prior is not None,
        "event_strength": (
            float(model.event_weighter.strength)
            if model.event_weighter is not None
            else math.nan
        ),
        "marginal_update_weight": (
            float(model.marginal_prior.update_weight)
            if model.marginal_prior is not None
            else math.nan
        ),
    }


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    fields = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                fields.append(k)
                seen.add(k)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(row):
    print(
        f"  EPE(old)={row['EPE_old_ge_query']:.4f} | "
        f"EPE(post-q)={row['EPE_post_query']:.4f} | "
        f"delta={row['delta_avg']:.4f} | "
        f"AJ@0.5={row['AJ_at_0.5']:.4f} | "
        f"OA@0.5={row['OA_at_0.5']:.4f} | "
        f"best_tau={row['best_vis_threshold_by_AJ']:.2f} | "
        f"best_AJ={row['best_AJ']:.4f} | "
        f"OA(best_tau)={row['OA_at_best_AJ_threshold']:.4f}"
    )


def main():
    cli = parse_args()

    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = expand_runs(cli.runs)
    if not checkpoints:
        raise FileNotFoundError("No checkpoints found from --runs")

    print("[checkpoints]")
    for p in checkpoints:
        print(f"  {p}")

    device = torch.device(cli.device)
    print(f"[device] {device}")

    first_ckpt = load_ckpt(checkpoints[0], "cpu")
    loader, num_in_channels, selected_names = build_loader(
        first_ckpt, cli
    )

    summary_rows = []
    vis_sweep_rows = []

    # ---------------------------------------------------------
    # Checkpoint scan
    # ---------------------------------------------------------
    for ckpt_path in checkpoints:
        print(f"\n=== {ckpt_path} ===")

        ckpt = load_ckpt(ckpt_path, "cpu")
        model = build_model(
            ckpt,
            num_in_channels=num_in_channels,
            device=device,
        )

        a = get_ckpt_args(ckpt)
        iters = int(
            cli.iters if cli.iters is not None else a.get("iters", 4)
        )

        flags = model_flags(model)

        print(
            f"  step={ckpt.get('step', -1)} "
            f"EIW={flags['has_eiw']} "
            f"MWP={flags['has_mwp']} "
            f"EIW_strength={flags['event_strength']} "
            f"MWP_weight={flags['marginal_update_weight']}"
        )

        summary, sweep = evaluate(
            model,
            loader,
            device,
            iters,
            cli.vis_thresholds,
            cli.amp,
        )

        common = {
            "checkpoint": str(ckpt_path),
            "run": ckpt_path.parent.name,
            "step": int(ckpt.get("step", -1)),
            "split": cli.split,
            "subset_size": len(selected_names),
            "subset_seed": (
                cli.subset_seed if cli.subset_size > 0 else ""
            ),
            **flags,
        }

        row = {**common, **summary}
        summary_rows.append(row)
        print_summary(row)

        for x in sweep:
            vis_sweep_rows.append({**common, **x})

        write_csv(
            out_dir / "checkpoint_summary.csv",
            summary_rows,
        )
        write_csv(
            out_dir / "visibility_sweep.csv",
            vis_sweep_rows,
        )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # Optional inference-only strength sweep
    # ---------------------------------------------------------
    strength_rows = []

    if (
        cli.event_strengths is not None
        or cli.marginal_weights is not None
    ):
        if len(checkpoints) != 1:
            raise ValueError(
                "Inference strength sweep requires exactly one checkpoint."
            )

        ckpt_path = checkpoints[0]
        ckpt = load_ckpt(ckpt_path, "cpu")
        model = build_model(
            ckpt,
            num_in_channels=num_in_channels,
            device=device,
        )

        a = get_ckpt_args(ckpt)
        iters = int(
            cli.iters if cli.iters is not None else a.get("iters", 4)
        )

        if (
            cli.event_strengths is not None
            and model.event_weighter is None
        ):
            raise ValueError(
                "--event_strengths specified, but checkpoint has no EIW."
            )

        if (
            cli.marginal_weights is not None
            and model.marginal_prior is None
        ):
            raise ValueError(
                "--marginal_weights specified, but checkpoint has no MWP."
            )

        event_strengths = (
            cli.event_strengths
            if cli.event_strengths is not None
            else [float(model.event_weighter.strength)]
        )
        marginal_weights = (
            cli.marginal_weights
            if cli.marginal_weights is not None
            else [float(model.marginal_prior.update_weight)]
        )

        print("\n=== inference-only strength sweep ===")

        for ew in event_strengths:
            for mw in marginal_weights:
                if model.event_weighter is not None:
                    if not 0.0 <= ew <= 1.0:
                        raise ValueError(
                            "EIW strength must be in [0, 1]."
                        )
                    model.event_weighter.strength = float(ew)

                if model.marginal_prior is not None:
                    if mw < 0:
                        raise ValueError(
                            "Marginal update weight must be >= 0."
                        )
                    model.marginal_prior.update_weight = float(mw)

                print(
                    f"\n--- EIW strength={ew:.3f}, "
                    f"MWP weight={mw:.3f} ---"
                )

                summary, _ = evaluate(
                    model,
                    loader,
                    device,
                    iters,
                    cli.vis_thresholds,
                    cli.amp,
                )

                row = {
                    "checkpoint": str(ckpt_path),
                    "step": int(ckpt.get("step", -1)),
                    "split": cli.split,
                    "subset_size": len(selected_names),
                    "event_strength": float(ew),
                    "marginal_update_weight": float(mw),
                    **summary,
                }

                strength_rows.append(row)
                print_summary(row)

                write_csv(
                    out_dir / "strength_sweep.csv",
                    strength_rows,
                )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # Final ranking
    # ---------------------------------------------------------
    if summary_rows:
        best_aj = max(
            summary_rows,
            key=lambda x: x["best_AJ"],
        )
        best_epe = min(
            summary_rows,
            key=lambda x: x["EPE_post_query"],
        )

        print("\n=== ranking on fixed validation subset ===")
        print(
            f"Best by calibrated AJ:\n"
            f"  {best_aj['checkpoint']}\n"
            f"  step={best_aj['step']} "
            f"AJ={best_aj['best_AJ']:.4f} "
            f"tau={best_aj['best_vis_threshold_by_AJ']:.2f}"
        )
        print(
            f"Best by post-query EPE:\n"
            f"  {best_epe['checkpoint']}\n"
            f"  step={best_epe['step']} "
            f"EPE={best_epe['EPE_post_query']:.4f}"
        )

        if best_aj["checkpoint"] != best_epe["checkpoint"]:
            print(
                "NOTE: best-AJ and best-EPE checkpoints differ. "
                "This directly demonstrates checkpoint-selection mismatch."
            )

    if strength_rows:
        best_strength = max(
            strength_rows,
            key=lambda x: x["best_AJ"],
        )
        print("\n=== best inference-only strength setting ===")
        print(
            f"EIW={best_strength['event_strength']:.3f}, "
            f"MWP={best_strength['marginal_update_weight']:.3f}, "
            f"AJ={best_strength['best_AJ']:.4f}, "
            f"tau={best_strength['best_vis_threshold_by_AJ']:.2f}"
        )

    print(f"\nResults: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
