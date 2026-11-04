#!/usr/bin/env python3
"""Evaluate event response width at aligned EventKubric segmentation edges.

Object boundaries come from segmentation, while RGB gradients select visible
boundaries and supply the profile normal. Raw and weighted event images are
measured on the same GT boundary samples. Widths use only paired GT hits;
separate hit rates and localization prevent edge removal from looking good.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.modules.event_kubric import EventKubricDataset
from src.model.etap.inference_loader import load_tracker_from_checkpoint
from src.utils.event_gt_edge_quality import (
    GT_EDGE_PARAMS, evaluate_gt_edge_frame, segmentation_boundary,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "config/exe/inference_offline/event_kubric_sept.yaml")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "weights/checkpoint_sept.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int,
                        help="Limit sorted samples for a smoke test; default all")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "output/evaluation_sept_gt_edges")
    parser.add_argument("--save-previews", action="store_true",
                        help="Save high-motion RGB/event panels with GT boundaries")
    parser.add_argument("--motion-preview-count", type=int, default=5,
                        help="Maximum number of previews from distinct sequences")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.motion_preview_count < 1:
        parser.error("--motion-preview-count must be positive")
    return args


def rgba_to_rgb(rgba):
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[-1] != 4:
        raise ValueError("Expected EventKubric RGBA frame [H,W,4]")
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    return np.rint(rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)


def event_image(frame):
    if isinstance(frame, torch.Tensor):
        frame = frame.detach().cpu().numpy()
    return np.abs(np.asarray(frame, dtype=np.float64)).sum(axis=0)


def mean_valid(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def summarize(rows):
    paired = [row for row in rows if row["paired_gt_width_samples"] > 0]
    candidates = [row for row in rows if row["visible_gt_candidates"] > 0]
    concentration = [row for row in rows if row["raw_gt_band_concentration"] is not None
                     and row["weighted_gt_band_concentration"] is not None]
    return {
        "frames": len(rows),
        "frames_with_gt_candidates": len(candidates),
        "frames_with_paired_width": len(paired),
        "sampled_gt_boundary_points": sum(row["visible_gt_candidates"] for row in rows),
        "paired_gt_width_samples": sum(row["paired_gt_width_samples"] for row in rows),
        "raw_gt_edge_width_mean_px": mean_valid(paired, "raw_gt_edge_width_px"),
        "weighted_gt_edge_width_mean_px": mean_valid(paired, "weighted_gt_edge_width_px"),
        "raw_gt_hit_rate_mean": mean_valid(candidates, "raw_gt_hit_rate"),
        "weighted_gt_hit_rate_mean": mean_valid(candidates, "weighted_gt_hit_rate"),
        "raw_gt_localization_mean_px": mean_valid(paired, "raw_gt_localization_px"),
        "weighted_gt_localization_mean_px": mean_valid(paired, "weighted_gt_localization_px"),
        "raw_gt_band_concentration_mean": mean_valid(concentration, "raw_gt_band_concentration"),
        "weighted_gt_band_concentration_mean": mean_valid(concentration, "weighted_gt_band_concentration"),
    }


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_preview(path, rgb, raw_image, weighted_image, segmentation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    boundary = segmentation_boundary(segmentation)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, image, title in zip(
        axes, (rgb, raw_image, weighted_image),
        ("RGB + GT Boundary", "Event Tensor", "Event Evidence"),
    ):
        if image.ndim == 3:
            axis.imshow(image)
        else:
            positive = image[image > 0]
            upper = max(float(np.quantile(positive, 0.99)), 1e-8) if positive.size else 1.0
            axis.imshow(image, cmap="gray", vmin=0, vmax=upper)
        axis.contour(boundary.astype(np.uint8), levels=[0.5], colors="lime", linewidths=0.5)
        axis.set_title(title)
        axis.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    data = config["data"]
    if data["dataset_name"] != "event_kubric":
        raise ValueError("This evaluator requires EventKubric data")
    dataset = EventKubricDataset(
        data_root=Path(data["data_root"]),
        seq_len=int(data["seq_len"]),
        traj_per_sample=int(data["traj_per_sample"]),
        preprocessed_name=data["preprocessed_name"],
    )
    dataset.samples.sort()
    count = min(len(dataset), args.max_samples or len(dataset))
    tracker = load_tracker_from_checkpoint(config["model"], args.checkpoint, args.device)
    weighter = getattr(tracker, "event_weighter", None)
    if weighter is None:
        raise ValueError("The requested model does not have an event weighter")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows, sequences = [], []
    motion_candidates = []

    for index in range(count):
        sample = dataset[index]
        source_indices = dataset.indices
        sample_dir = Path(dataset.data_root) / sample.seq_name
        voxels = sample.voxels[None].to(args.device)
        with torch.inference_mode():
            weighted, _, _ = weighter(voxels)
        rows = []
        best_motion = None
        with h5py.File(sample_dir / "data.hdf5", "r") as h5:
            for t, source_index in enumerate(source_indices):
                rgb = rgba_to_rgb(h5["rgba"][int(source_index)])
                segmentation = h5["segmentation"][int(source_index)]
                raw_image = event_image(voxels[0, t])
                weighted_image = event_image(weighted[0, t])
                metrics = evaluate_gt_edge_frame(raw_image, weighted_image, rgb, segmentation)
                rows.append({
                    "sequence": sample.seq_name,
                    "event_frame_index": t,
                    "source_frame_index": int(source_index),
                    "timestamp_s": float(sample.timestamps[t]),
                    **metrics,
                })
                if args.save_previews:
                    previous_seg = h5["segmentation"][max(0, int(source_index) - 3)]
                    changed = np.any(segmentation != previous_seg, axis=-1)
                    motion_fraction = float(np.mean(changed))
                    if best_motion is None or motion_fraction > best_motion["motion_fraction"]:
                        best_motion = {
                            "sequence": sample.seq_name,
                            "event_frame_index": t,
                            "source_frame_index": int(source_index),
                            "motion_fraction": motion_fraction,
                            "rgb": rgb,
                            "segmentation": segmentation,
                            "raw_image": raw_image,
                            "weighted_image": weighted_image,
                        }
        if best_motion is not None:
            motion_candidates.append(best_motion)
        all_rows.extend(rows)
        sequences.append({"sequence": sample.seq_name, **summarize(rows)})
        print(f"[{index + 1}/{count}] {sample.seq_name}: "
              f"{len(rows)} frames, {sum(r['paired_gt_width_samples'] for r in rows)} paired GT profiles",
              flush=True)
        del voxels, weighted, sample

    if not all_rows:
        raise RuntimeError("No EventKubric frames were evaluated")
    overall = summarize(all_rows)
    write_csv(args.output_dir / "gt_edge_per_frame.csv", all_rows, tuple(all_rows[0]))
    write_csv(args.output_dir / "gt_edge_by_sequence.csv", sequences, tuple(sequences[0]))
    write_csv(args.output_dir / "gt_edge_summary.csv", [overall], tuple(overall))
    selected_previews = []
    if args.save_previews:
        for candidate in sorted(motion_candidates, key=lambda item: item["motion_fraction"],
                                reverse=True)[:args.motion_preview_count]:
            filename = (f"{candidate['sequence']}_source_"
                        f"{candidate['source_frame_index']:03d}.png")
            destination = args.output_dir / "motion_previews" / filename
            save_preview(destination, candidate["rgb"], candidate["raw_image"],
                         candidate["weighted_image"], candidate["segmentation"])
            selected_previews.append({
                "sequence": candidate["sequence"],
                "event_frame_index": candidate["event_frame_index"],
                "source_frame_index": candidate["source_frame_index"],
                "changed_segmentation_pixel_fraction": candidate["motion_fraction"],
                "image": str(destination),
            })
        (args.output_dir / "motion_previews.json").write_text(
            json.dumps(selected_previews, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "config": str(args.config.resolve()),
        "reference": "EventKubric segmentation object boundaries filtered by aligned RGB gradient",
        "event_input": "same normalized voxel tensor and event weighter used in offline inference",
        "width_protocol": "Paired event profile FWHM on identical sampled GT boundary pixels; hit/localization reported separately",
        "params": GT_EDGE_PARAMS,
        "motion_previews": selected_previews,
        "overall": overall,
        "by_sequence": sequences,
    }
    (args.output_dir / "gt_edge_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Raw GT-edge width mean: {overall['raw_gt_edge_width_mean_px']}")
    print(f"Weighted GT-edge width mean: {overall['weighted_gt_edge_width_mean_px']}")
    print(f"Raw/weighted GT hit rates: {overall['raw_gt_hit_rate_mean']}, "
          f"{overall['weighted_gt_hit_rate_mean']}")
    print(f"Report: {args.output_dir / 'gt_edge_summary.json'}")


if __name__ == "__main__":
    main()
