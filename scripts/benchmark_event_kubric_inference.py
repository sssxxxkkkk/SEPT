#!/usr/bin/env python3
"""Benchmark ETAP and SEPT EventKubric checkpoints with equal inference settings.

The default 1000 timed forwards per checkpoint are distributed across all
valid EventKubric test sequences. Data loading, host-to-device copies, model
loading, and warmup are excluded from latency. Peak PyTorch GPU allocation
includes model parameters, input tensors, outputs, and temporary activations.
"""

import argparse
import csv
import gc
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.modules.event_kubric import EventKubricDataset
from src.model.etap.inference_loader import load_tracker_from_checkpoint


ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 ** 2
MODELS = (
    ("etap", "config/exe/inference_offline/event_kubric_etap.yaml",
     "weights/checkpoint_etap.pt"),
    ("sept", "config/exe/inference_offline/event_kubric_sept.yaml",
     "weights/checkpoint_sept.pt"),
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="CUDA device for all models")
    parser.add_argument("--repeats", type=int, default=1000,
                        help="Timed forward passes per model, across selected sequences")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Untimed forward passes per sequence and model")
    parser.add_argument("--iters", type=int, default=4,
                        help="Same tracker refinement iterations for both models")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit sorted EventKubric test samples; default: all valid samples")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "output" / "benchmark_event_kubric_speed_memory")
    return parser.parse_args()


def load_configurations():
    configurations = []
    shared_data = None
    for name, config_name, checkpoint_name in MODELS:
        config_path = ROOT / config_name
        checkpoint_path = ROOT / checkpoint_name
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        data = config["data"]
        if data["dataset_name"] != "event_kubric":
            raise ValueError(f"{config_path}: expected EventKubric data")
        if shared_data is None:
            shared_data = data
        elif data != shared_data:
            raise ValueError(f"{config_path}: data settings differ across models")
        configurations.append((name, config_path, checkpoint_path, config))
    return configurations, shared_data


def write_results(rows, output_dir, metadata):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            fieldnames = [key for key in rows[0] if key != "samples"]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fieldnames} for row in rows)
    (output_dir / "benchmark.json").write_text(
        json.dumps({**metadata, "results": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def benchmark_model(name, config_path, checkpoint_path, config, dataset,
                    sample_indices, repetitions, args, device):
    torch.cuda.empty_cache()
    tracker = load_tracker_from_checkpoint(
        model_config=config["model"], checkpoint_path=checkpoint_path, device=device)
    model_mib = torch.cuda.memory_allocated(device) / MIB
    elapsed_ms = []
    total_tracks = 0
    peak_allocated = 0
    peak_reserved = 0
    peak_incremental = 0
    peak_per_track = 0.0
    peak_incremental_per_track = 0.0
    sample_details = []

    try:
        for index, count in zip(sample_indices, repetitions):
            sample = dataset[index]
            voxels = sample.voxels.unsqueeze(0).to(device)
            queries = sample.query_points.unsqueeze(0).to(device)
            track_count = int(queries.shape[1])
            if track_count < 1 or count < 1:
                raise ValueError(f"Invalid trajectory/repetition count for {sample.seq_name}")
            torch.cuda.synchronize(device)

            with torch.inference_mode():
                for _ in range(args.warmup):
                    result = tracker(voxels, queries, iters=args.iters)
                    del result
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            sample_times = []

            for _ in range(count):
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                with torch.inference_mode():
                    result = tracker(voxels, queries, iters=args.iters)
                torch.cuda.synchronize(device)
                sample_times.append((time.perf_counter() - started) * 1000.0)
                if result["coords_predicted"].shape[:3] != (1, voxels.shape[1], track_count):
                    raise RuntimeError(f"Unexpected output shape for {sample.seq_name}")
                del result
                completed = len(elapsed_ms) + len(sample_times)
                if args.progress_every > 0 and completed % args.progress_every == 0:
                    print(f"[{name}] {completed}/{args.repeats} forwards", flush=True)

            torch.cuda.synchronize(device)
            allocated = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            incremental = max(0, allocated - baseline)
            peak_allocated = max(peak_allocated, allocated)
            peak_reserved = max(peak_reserved, reserved)
            peak_incremental = max(peak_incremental, incremental)
            peak_per_track = max(peak_per_track, allocated / track_count)
            peak_incremental_per_track = max(
                peak_incremental_per_track, incremental / track_count)
            elapsed_ms.extend(sample_times)
            total_tracks += count * track_count
            sample_details.append({
                "sequence": sample.seq_name,
                "tracks": track_count,
                "repeats": count,
                "mean_ms": statistics.mean(sample_times),
                "peak_allocated_mib": allocated / MIB,
                "peak_incremental_mib": incremental / MIB,
            })
            print(f"[{name}] {sample.seq_name}: {count} forwards, {track_count} tracks, "
                  f"{statistics.mean(sample_times):.3f} ms/forward", flush=True)
            del voxels, queries, sample
            gc.collect()
            torch.cuda.empty_cache()

        total_ms = sum(elapsed_ms)
        return {
            "model": name,
            "checkpoint": str(checkpoint_path),
            "config": str(config_path),
            "sequences": len(sample_indices),
            "repeats": len(elapsed_ms),
            "iters": args.iters,
            "total_tracks_inferred": total_tracks,
            "mean_tracks_per_forward": total_tracks / len(elapsed_ms),
            "mean_forward_ms": statistics.mean(elapsed_ms),
            "median_forward_ms": statistics.median(elapsed_ms),
            "amortized_ms_per_track": total_ms / total_tracks,
            "throughput_tracks_per_second": 1000.0 * total_tracks / total_ms,
            "model_allocated_mib": model_mib,
            "peak_allocated_mib": peak_allocated / MIB,
            "peak_reserved_mib": peak_reserved / MIB,
            "peak_incremental_mib": peak_incremental / MIB,
            "amortized_peak_allocated_mib_per_track": peak_per_track / MIB,
            "amortized_peak_incremental_mib_per_track": peak_incremental_per_track / MIB,
            "samples": sample_details,
        }
    finally:
        del tracker
        gc.collect()
        torch.cuda.empty_cache()


def main():
    args = arguments()
    if args.repeats < 1 or args.warmup < 0 or args.iters < 1:
        raise ValueError("repeats and iters must be positive; warmup must be nonnegative")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("max-samples must be positive")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch is required; activate the dpvo environment")
    device = torch.device(args.device)
    configurations, data_config = load_configurations()
    dataset = EventKubricDataset(
        data_root=Path(data_config["data_root"]) / "test",
        seq_len=data_config["seq_len"],
        traj_per_sample=data_config["traj_per_sample"],
        preprocessed_name=data_config["preprocessed_name"],
    )
    dataset.samples.sort()
    sample_count = min(len(dataset), args.max_samples or len(dataset), args.repeats)
    if sample_count < 1:
        raise RuntimeError("No valid EventKubric test samples")
    sample_indices = list(range(sample_count))
    per_sample, remainder = divmod(args.repeats, sample_count)
    repetitions = [per_sample + (index < remainder) for index in sample_indices]
    metadata = {
        "dataset_root": str(Path(data_config["data_root"]) / "test"),
        "selected_sequences": [dataset.samples[index] for index in sample_indices],
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "precision": "FP32 (no autocast)",
        "timing": "wall clock around forward + CUDA synchronize; excludes data loading, copying, warmup",
        "memory": "PyTorch peak allocated/reserved; incremental peak is above model+input baseline",
        "per_track": "total timed forward milliseconds / total trajectories processed; memory values are amortized shared peaks, not isolated single-track allocations",
        "warmup_per_sequence": args.warmup,
    }
    rows = []
    print(f"Benchmarking {sample_count} EventKubric sequences, {args.repeats} timed forwards/model "
          f"on {metadata['gpu']}", flush=True)
    for name, config_path, checkpoint_path, config in configurations:
        print(f"Starting {name}: {checkpoint_path}", flush=True)
        row = benchmark_model(name, config_path, checkpoint_path, config, dataset,
                              sample_indices, repetitions, args, device)
        rows.append(row)
        write_results(rows, args.output_dir, metadata)
        print(f"Completed {name}: {row['mean_forward_ms']:.3f} ms/forward, "
              f"{row['amortized_ms_per_track']:.6f} ms/track, "
              f"{row['peak_allocated_mib']:.1f} MiB peak allocated", flush=True)
    print(f"Saved results to {args.output_dir / 'benchmark.csv'}", flush=True)


if __name__ == "__main__":
    main()
