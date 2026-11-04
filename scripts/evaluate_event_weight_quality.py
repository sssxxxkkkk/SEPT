#!/usr/bin/env python3
"""Measure RFWL-inspired event contrast before/after learned weighting.

This runs only the model's event weighter on the EventKubric test split.
It does not compute the paper's optical-flow RFWL, because no events are
warped with a flow field. See quality_summary.json for the exact definition.
"""

import argparse
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.modules.event_kubric import EventKubricDataset
from src.model.etap.inference_loader import load_tracker_from_checkpoint
from src.utils.event_weight_quality import event_weight_quality_row, write_event_weight_quality_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="EventKubric inference YAML for a model with event weighting")
    parser.add_argument("--checkpoint", type=Path, help="Override common.checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int, help="Optional smoke-test limit")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: <common.output_dir>/<common.exp_name>/event_weight_visualization")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")

    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    data = config["data"]
    if data["dataset_name"] != "event_kubric":
        parser.error("This standalone evaluator expects dataset_name: event_kubric")
    checkpoint = args.checkpoint or Path(config["common"]["checkpoint"])
    output_dir = args.output_dir or (Path(config["common"].get("output_dir", "output/inference"))
                                     / config["common"]["exp_name"] / "event_weight_visualization")

    dataset = EventKubricDataset(
        data_root=Path(data["data_root"]),
        seq_len=int(data["seq_len"]),
        traj_per_sample=int(data["traj_per_sample"]),
        preprocessed_name=data["preprocessed_name"],
    )
    dataset.samples.sort()
    tracker = load_tracker_from_checkpoint(config["model"], checkpoint, args.device)
    weighter = getattr(tracker, "event_weighter", None)
    if weighter is None:
        raise ValueError(f"{checkpoint} has no active event weighter")

    quality_rows = []
    count = len(dataset) if args.max_samples is None else min(len(dataset), args.max_samples)
    for index in range(count):
        sample = dataset[index]
        voxels = sample.voxels[None].to(args.device)
        with torch.inference_mode():
            weighted, _, _ = weighter(voxels)
        for frame_index in range(voxels.shape[1]):
            quality_rows.append(event_weight_quality_row(
                voxels[0, frame_index], weighted[0, frame_index], sample.seq_name,
                frame_index, sample.timestamps[frame_index], "s",
            ))
        print(f"[{index + 1}/{count}] {sample.seq_name}: {voxels.shape[1]} frames", flush=True)
        del weighted, voxels, sample

    report = write_event_weight_quality_report(quality_rows, output_dir)
    print(f"Mean raw contrast: {report['overall']['raw_contrast_mean']}")
    print(f"Mean weighted contrast: {report['overall']['weighted_contrast_mean']}")
    print(f"Mean framewise contrast ratio: {report['overall']['contrast_ratio_mean']}")
    print(f"Mean raw edge width (model pixels): {report['overall']['raw_edge_width_mean_px']}")
    print(f"Mean weighted edge width (model pixels): {report['overall']['weighted_edge_width_mean_px']}")
    print(f"Mean edge retention: {report['overall']['edge_retention_mean']}")
    print(f"Mean raw off-edge energy fraction: {report['overall']['raw_offedge_energy_mean']}")
    print(f"Mean weighted off-edge energy fraction: {report['overall']['weighted_offedge_energy_mean']}")
    print(f"Mean raw median-Sobel gradient: {report['overall']['raw_gradient_mean']}")
    print(f"Mean weighted median-Sobel gradient: {report['overall']['weighted_gradient_mean']}")
    print(f"Mean raw-edge median-Sobel gradient: {report['overall']['raw_edge_gradient_mean']}")
    print(f"Mean weighted raw-edge median-Sobel gradient: {report['overall']['weighted_edge_gradient_mean']}")
    print(f"Report: {output_dir / 'quality_summary.json'}")


if __name__ == "__main__":
    main()
