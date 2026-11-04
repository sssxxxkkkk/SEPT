#!/usr/bin/env python3
"""Evaluate ETAP or SEPT on the same reviewed M3ED 2s windows."""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.m3ed_tracking import (discover_tracking_packs, feature_age_metrics,
                                    normalize_events, read_tracking_sample, tracking_metrics)
from src.model.etap.inference_loader import load_tracker_from_checkpoint
from src.utils.event_weight_quality import event_weight_quality_row, write_event_weight_quality_report


def model_inputs(voxels, queries, resolution):
    """Resize image/query together, preserving endpoints; return inverse scale."""
    height, width = voxels.shape[-2:]
    target_h, target_w = map(int, resolution)
    if min(height, width, target_h, target_w) < 2:
        raise ValueError("Image dimensions must be at least 2")
    scale = torch.tensor([(target_w - 1) / (width - 1), (target_h - 1) / (height - 1)],
                         device=queries.device, dtype=queries.dtype)
    if (height, width) != (target_h, target_w):
        voxels = F.interpolate(voxels, (target_h, target_w), mode="bilinear", align_corners=True)
    queries = queries.clone()
    queries[:, 1:] *= scale
    # Same per-channel, nonzero normalization used in EventKubric training.
    return normalize_events(voxels)[None], queries[None], scale


def predict_online(tracker, voxels, queries, resolution, iters=4, precision="fp32"):
    """Use the tracker's persistent online state, with padded final window.

    Each call sees only its current window. The final repeated frame pads the
    model input, while predictions are trimmed to the real timestamp count.
    """
    frames = len(voxels)
    window = int(tracker.window_len)
    step = window // 2
    if frames < 1 or step < 1:
        raise ValueError("Online inference requires frames and window_len >= 2")
    starts = range(0, ((max(frames - window, 0) + step - 1) // step) * step + 1, step)
    tracker.init_video_online_processing()
    for start in starts:
        if tracker.online_ind != start:
            raise RuntimeError("Online model state and window start differ")
        chunk = voxels[start:start + window].to(queries.device)
        if len(chunk) < window:
            chunk = torch.cat([chunk, chunk[-1:].expand(window - len(chunk), -1, -1, -1)])
        inputs, resized_queries, scale = model_inputs(chunk, queries, resolution)
        amp = (torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
               if queries.device.type == "cuda" and precision != "fp32" else nullcontext())
        with torch.inference_mode(), amp:
            result = tracker(video=inputs, queries=resized_queries, is_online=True, iters=iters)
    # ETAP online results contain all frames accumulated so far, not just the
    # most recent chunk. Remove padding and map into the annotated image plane.
    return (result["coords_predicted"][0, :frames].float() / scale,
            result["vis_predicted"][0, :frames].float())


def save_event_weight_frame(raw_voxels, weighted_voxels, weights, timestamp_us, destination, native_shape):
    """Save an event tensor, its learned weights, and weighted event evidence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = raw_voxels.detach().float().cpu().abs().sum(dim=0)
    evidence = weighted_voxels.detach().float().cpu().abs().sum(dim=0)
    weight = weights.detach().float().cpu().mean(dim=0)
    raw_max = max(float(torch.quantile(raw.flatten(), 0.99)), 1e-8)
    evidence_max = max(float(torch.quantile(evidence.flatten(), 0.99)), 1e-8)
    weight_range = max(float(torch.quantile((weight - 1).abs().flatten(), 0.99)), 1e-3)
    native_height, native_width = native_shape
    image_aspect = native_height / native_width

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    axes[0].imshow(raw.numpy(), cmap="gray", vmin=0, vmax=raw_max, aspect=image_aspect)
    axes[0].set_title("Event Tensor")
    im_weight = axes[1].imshow(weight.numpy(), cmap="coolwarm", vmin=1 - weight_range,
                               vmax=1 + weight_range, aspect=image_aspect)
    axes[1].set_title("Event Weights")
    fig.colorbar(im_weight, ax=axes[1], fraction=0.046, pad=0.04)
    axes[2].imshow(evidence.numpy(), cmap="gray", vmin=0, vmax=evidence_max, aspect=image_aspect)
    axes[2].set_title("Event Evidence")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"timestamp={timestamp_us} us")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(fig)


def visualize_m3ed_event_weights(tracker, sample, resolution, output_dir, online,
                                 frame_stride=1, max_frames=0, precision="fp32",
                                 save_images=True):
    """Visualize weights from the same normalized model inputs used for inference."""
    weighter = getattr(tracker, "event_weighter", None)
    if weighter is None:
        print("Warning: visualize_event_weights=True, but tracker.event_weighter is None.", flush=True)
        return []

    timestamps = sample.timestamps_us
    frames = len(sample.voxels)
    native_shape = sample.voxels.shape[-2:]
    stride = max(int(frame_stride), 1)
    limit = int(max_frames)
    saved = 0
    quality_rows = []
    sequence_dir = output_dir / "event_weight_visualization" / sample.name.replace("/", "__")
    device = next(weighter.parameters()).device

    def weighted_input(normalized):
        amp = (torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
               if device.type == "cuda" and precision != "fp32" else nullcontext())
        with torch.inference_mode(), amp:
            return weighter(normalized, return_weights=True)

    if online:
        window = int(tracker.window_len)
        step = window // 2
        overlap = window - step
        starts = range(0, ((max(frames - window, 0) + step - 1) // step) * step + 1, step)
        for start in starts:
            chunk = sample.voxels[start:start + window]
            real_length = len(chunk)
            if real_length < window:
                chunk = torch.cat([chunk, chunk[-1:].expand(window - real_length, -1, -1, -1)])
            normalized, _, _ = model_inputs(chunk.to(device),
                                            torch.zeros((1, 3), device=device),
                                            resolution)
            weighted, _, stats = weighted_input(normalized)
            weights = stats["event_weights"][0]
            raw = normalized[0]
            weighted = weighted[0]
            first_local = 0 if start == 0 else overlap
            for local_index in range(first_local, real_length):
                frame_index = start + local_index
                if frame_index >= frames:
                    continue
                quality_rows.append(event_weight_quality_row(
                    raw[local_index], weighted[local_index], sample.name,
                    frame_index, timestamps[frame_index], "us",
                ))
                if not save_images or frame_index % stride != 0 or (limit > 0 and saved >= limit):
                    continue
                save_event_weight_frame(
                    raw[local_index], weighted[local_index], weights[local_index],
                    int(timestamps[frame_index]),
                    sequence_dir / f"timestamp_{int(timestamps[frame_index])}.png",
                    native_shape,
                )
                saved += 1
    else:
        normalized, _, _ = model_inputs(sample.voxels.to(device),
                                        torch.zeros((1, 3), device=device), resolution)
        weighted, _, stats = weighted_input(normalized)
        weights = stats["event_weights"][0]
        for frame_index in range(frames):
            quality_rows.append(event_weight_quality_row(
                normalized[0, frame_index], weighted[0, frame_index], sample.name,
                frame_index, timestamps[frame_index], "us",
            ))
            if not save_images or frame_index % stride != 0 or (limit > 0 and saved >= limit):
                continue
            save_event_weight_frame(
                normalized[0, frame_index], weighted[0, frame_index], weights[frame_index],
                int(timestamps[frame_index]),
                sequence_dir / f"timestamp_{int(timestamps[frame_index])}.png",
                native_shape,
            )
            saved += 1
    if save_images:
        print(f"Saved {saved} event-weight visualizations to {sequence_dir}", flush=True)
    return quality_rows


def event_stack_image(voxels, channel_overlap=True):
    """Visualize the entire fixed-count history in native rectified pixels.

    Overlapping stacks store the full history in channel zero. Disjoint
    stacks partition that history and must be summed. Values are signed
    event counts: zero is gray, positive lighter, negative darker.
    """
    if isinstance(voxels, torch.Tensor):
        voxels = voxels.detach().cpu().numpy()
    voxels = np.asarray(voxels)
    if voxels.ndim != 3 or not voxels.shape[0] or not np.isfinite(voxels).all():
        raise ValueError("Expected a finite [C,H,W] event stack")
    counts = voxels[0] if channel_overlap else voxels.sum(axis=0)
    nonzero = np.abs(counts[counts != 0])
    scale = float(np.percentile(nonzero, 99)) if len(nonzero) else 1.0
    gray = np.rint(127.5 + np.clip(counts / max(scale, 1e-8), -1, 1) * 127.5).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def write_video(sample, predictions, predicted_visible, destination):
    """Compare tracks on fixed-count model event histories at GT timestamps."""
    height, width = sample.voxels.shape[-2:]
    interval_s = float(np.median(np.diff(sample.timestamps_us))) / 1e6
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"),
                             1. / interval_s, (width * 2, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video output: {destination}")
    colors = np.random.default_rng(0).integers(70, 256, (len(sample.track_ids), 3)).tolist()
    try:
        for i in range(len(sample.timestamps_us)):
            original = event_stack_image(sample.voxels[i], sample.channel_overlap)
            panels = []
            for label, tracks, visible in (("GT", sample.trajectory, sample.visibility),
                                           ("Prediction", predictions, predicted_visible)):
                frame = original.copy()
                for j, color in enumerate(colors):
                    for k in range(max(1, i - 10), i + 1):
                        if visible[k - 1, j] and visible[k, j]:
                            a, b = np.rint(tracks[k - 1, j]).astype(int), np.rint(tracks[k, j]).astype(int)
                            cv2.line(frame, tuple(a), tuple(b), color, 1, cv2.LINE_AA)
                    if visible[i, j]:
                        xy = tuple(np.rint(tracks[i, j]).astype(int))
                        cv2.circle(frame, xy, 3, color, 1, cv2.LINE_AA)
                relative_s = (int(sample.timestamps_us[i]) - int(sample.timestamps_us[0])) / 1e6
                cv2.rectangle(frame, (0, 0), (width, 47), (20, 20, 20), -1)
                cv2.putText(frame, f"{label} | t={relative_s:.2f}s | visible={visible[i].sum()}",
                            (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"Fixed history: {sample.num_events:,} events | signed count",
                            (8, 39), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(frame)
            writer.write(np.concatenate(panels, axis=1))
    finally:
        writer.release()


def render_saved_videos(config, max_sequences=None):
    """Re-render saved M3ED predictions without loading a model or CUDA."""
    common, data = config["common"], config["data"]
    packs = discover_tracking_packs(data["data_root"], data.get("tracking_directory", "tracking_annotations_static"),
                                    data.get("camera_sides", ["left"]), data.get("sequences"))
    if max_sequences is not None:
        if max_sequences < 1:
            raise ValueError("max_sequences must be positive")
        packs = packs[:max_sequences]
    if not packs:
        raise RuntimeError("No M3ED annotation windows found")
    require_tracking_inputs(packs, data.get("preprocessed_name", "event_stack_static_2s"))
    output = Path(common.get("output_dir", "output/inference_m3ed")) / common["exp_name"]
    manifest = []
    for pack in packs:
        sample = read_tracking_sample(pack, data.get("preprocessed_name", "event_stack_static_2s"))
        filename = sample.name.replace("/", "__")
        prediction_path = output / "predictions" / f"{filename}.npz"
        with np.load(prediction_path, allow_pickle=False) as saved:
            if (str(saved["window_id"].item()) != sample.window_id
                    or str(saved["annotation_sha256"].item()) != sample.annotation_sha256
                    or not np.array_equal(saved["timestamps_us"], sample.timestamps_us)
                    or not np.array_equal(saved["track_ids"], sample.track_ids)):
                raise ValueError(f"{prediction_path}: stale or misaligned prediction/GT")
            predictions = saved["trajectory"]
            visible = saved["visibility"].astype(bool)
        if (predictions.shape != sample.trajectory.shape or visible.shape != sample.visibility.shape
                or not np.isfinite(predictions).all()):
            raise ValueError(f"{prediction_path}: invalid prediction shapes/coordinates")
        destination = output / "videos" / f"{filename}.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_video(sample, predictions, visible, destination)
        manifest.append({"sample": sample.name, "video": str(destination), "num_events": sample.num_events,
                         "background": "full fixed-count event stack, signed count; native rectified pixels",
                         "channel_overlap": sample.channel_overlap, "window_id": sample.window_id,
                         "annotation_sha256": sample.annotation_sha256})
        print(f"[VIDEO] {sample.name}: {sample.num_events:,} events/frame -> {destination}", flush=True)
    (output / "videos" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def require_tracking_inputs(packs, representation_name):
    """Fail before loading a model when GT or its event stack is missing."""
    for filename, stage in (("tracks_gt.h5", "finalize"),
                            (f"event_representations/{representation_name}.h5", "events")):
        missing = [pack / filename for pack in packs if not (pack / filename).is_file()]
        if missing:
            raise FileNotFoundError(
                f"M3ED {stage} output missing for {len(missing)} pack(s); first: {missing[0]}. "
                f"After confirming the annotations, run: python scripts/prepare_m3ed_tracking_data.py "
                f"--stage {stage} --config config/exe/prepare_event_representations/m3ed_tracking.yaml"
            )


def run_evaluation(config, device="cuda:0", max_sequences=None, skip_video=False, online=False):
    common, data = config["common"], config["data"]
    inference = config.get("inference", {})
    packs = discover_tracking_packs(data["data_root"], data.get("tracking_directory", "tracking_annotations_static"),
                                    data.get("camera_sides", ["left"]), data.get("sequences"))
    if max_sequences is not None:
        if max_sequences < 1:
            raise ValueError("max_sequences must be positive")
        packs = packs[:max_sequences]
    if not packs:
        raise RuntimeError("No M3ED annotation windows found")
    require_tracking_inputs(packs, data.get("preprocessed_name", "event_stack_static_2s"))
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this Python environment; use a driver-compatible PyTorch environment")
    precision = inference.get("precision", "bf16")
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("precision must be fp32/fp16/bf16")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU evaluation requires precision: fp32")
    threshold = float(inference.get("visibility_threshold", .8))
    if not 0 <= threshold <= 1:
        raise ValueError("visibility_threshold must be in [0,1]")
    fa_threshold = float(inference.get("feature_age_threshold_px", 5.0))
    efa_thresholds = inference.get("efa_thresholds_px", list(range(1, 32)))
    visualize_event_weights = inference.get("visualize_event_weights", False)
    if not isinstance(visualize_event_weights, bool):
        raise TypeError("inference.visualize_event_weights must be a YAML boolean")
    event_weight_frame_stride = int(inference.get("event_weight_frame_stride", 1))
    event_weight_max_frames = int(inference.get("event_weight_max_frames", 0))
    if event_weight_frame_stride < 1 or event_weight_max_frames < 0:
        raise ValueError("event_weight_frame_stride must be positive and event_weight_max_frames nonnegative")
    torch.manual_seed(0)
    np.random.seed(0)
    output = Path(common.get("output_dir", "output/inference_m3ed")) / common["exp_name"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    (output / "predictions").mkdir(exist_ok=True)
    if not skip_video:
        (output / "videos").mkdir(exist_ok=True)
    tracker = load_tracker_from_checkpoint(config["model"], common["checkpoint"], device)
    resolution = tracker.model_resolution
    rows, manifest, age_curves, quality_rows = [], [], [], []
    for number, pack in enumerate(packs, 1):
        sample = read_tracking_sample(pack, data.get("preprocessed_name", "event_stack_static_2s"))
        frames, channels, height, width = sample.voxels.shape
        if channels != int(config["model"].get("num_in_channels", 10)):
            raise ValueError(f"{sample.name}: event channel count differs from model")
        queries = torch.from_numpy(sample.queries).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        if online:
            predictions_tensor, probabilities_tensor = predict_online(
                tracker, sample.voxels, queries, resolution, int(inference.get("iters", 4)), precision)
        else:
            voxels, resized_queries, scale = model_inputs(sample.voxels.to(device), queries, resolution)
            amp = (torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
                   if device.type == "cuda" and precision != "fp32" else nullcontext())
            with torch.inference_mode(), amp:
                result = tracker(voxels, resized_queries, iters=int(inference.get("iters", 4)))
            predictions_tensor = result["coords_predicted"][0].float() / scale
            probabilities_tensor = result["vis_predicted"][0].float()
            del result, voxels, resized_queries
        if visualize_event_weights:
            quality_rows.extend(visualize_m3ed_event_weights(
                tracker, sample, resolution, output, online,
                frame_stride=event_weight_frame_stride,
                max_frames=event_weight_max_frames,
                precision=precision,
            ))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        predictions = predictions_tensor.cpu().numpy()
        probabilities = probabilities_tensor.cpu().numpy()
        if predictions.shape != sample.trajectory.shape or probabilities.shape != sample.visibility.shape:
            raise ValueError(f"{sample.name}: invalid model output shapes")
        if not np.isfinite(predictions).all() or not np.isfinite(probabilities).all():
            raise RuntimeError(f"{sample.name}: model returned non-finite predictions")
        predicted_inside = ((predictions[..., 0] >= 0) & (predictions[..., 0] < width)
                            & (predictions[..., 1] >= 0) & (predictions[..., 1] < height))
        predicted_visible = (probabilities > threshold) & predicted_inside
        metrics = tracking_metrics(sample.trajectory, sample.visibility, predictions,
                                    predicted_visible, width, height)
        age_metrics, age_curve = feature_age_metrics(
            sample.trajectory, sample.visibility, predictions, sample.timestamps_us,
            fa_threshold, efa_thresholds,
        )
        row = {"sequence": sample.name, "frames": frames, "tracks": len(sample.track_ids),
               **age_metrics, **metrics, "inference_seconds": seconds}
        rows.append(row)
        age_curves.extend({"sequence": sample.name, **entry} for entry in age_curve)
        filename = sample.name.replace("/", "__")
        np.savez_compressed(output / "predictions" / f"{filename}.npz", trajectory=predictions,
                            coords_predicted=predictions, vis_predicted=probabilities,
                            visibility_probability=probabilities, visibility=predicted_visible,
                            gt_trajectory=sample.trajectory, gt_visibility=sample.visibility,
                            gt_valid=sample.valid, query_points=sample.queries,
                            timestamps_us=sample.timestamps_us, track_ids=sample.track_ids,
                            window_id=sample.window_id, annotation_sha256=sample.annotation_sha256)
        rows_xy = [[ident, timestamp / 1e6, *predictions[i, j]]
                   for j, ident in enumerate(sample.track_ids) for i, timestamp in enumerate(sample.timestamps_us)]
        np.savetxt(output / "predictions" / f"{filename}.txt", rows_xy,
                   fmt=["%d", "%.6f", "%.6f", "%.6f"])
        rows_visible = [[ident, timestamp / 1e6, int(predicted_visible[i, j])]
                        for j, ident in enumerate(sample.track_ids) for i, timestamp in enumerate(sample.timestamps_us)]
        np.savetxt(output / "predictions" / f"{filename}.visibility.txt", rows_visible,
                   fmt=["%d", "%.6f", "%d"])
        if not skip_video:
            write_video(sample, predictions, predicted_visible, output / "videos" / f"{filename}.mp4")
        manifest.append({"sample": sample.name, "pack": str(sample.pack), "window_id": sample.window_id,
                         "annotation_sha256": sample.annotation_sha256, "num_events": sample.num_events,
                         "event_channel_overlap": sample.channel_overlap})
        print(f"[{number}/{len(packs)}] {sample.name}: FA={age_metrics['fa']}, EFA={age_metrics['efa']}, "
              f"EPE={metrics['epe_px']}px, "
              f"AJ={metrics['average_jaccard']}, OA={metrics['occlusion_accuracy']}, {seconds:.2f}s", flush=True)
        del predictions_tensor, probabilities_tensor, queries
    metric_keys = [key for key in rows[0] if key not in ("sequence", "frames", "tracks", "visible_samples", "evaluated_samples", "feature_age_tracks", "feature_age_excluded_tracks")]
    average = {key: float(np.mean([row[key] for row in rows if row[key] is not None]))
               if any(row[key] is not None for row in rows) else None for key in metric_keys}
    with (output / "sequence_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"sequence": "average", **average})
    with (output / "feature_age_thresholds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sequence", "threshold_px", "fa", "efa", "inlier_ratio"])
        writer.writeheader()
        writer.writerows(age_curves)
    checkpoint = Path(common["checkpoint"])
    quality_report = None
    if quality_rows:
        quality_report = write_event_weight_quality_report(
            quality_rows, output / "event_weight_visualization")
        print(f"Event contrast mean: {quality_report['overall']}", flush=True)
    summary = {
        "sequences": len(rows), "average": average, "config": config, "device": str(device),
        "checkpoint": {"path": str(checkpoint.resolve()), "size": checkpoint.stat().st_size,
                       "mtime_ns": checkpoint.stat().st_mtime_ns},
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "samples": manifest,
        "protocol": {"inference_mode": "online" if online else "offline",
                     "window_len": int(tracker.window_len), "window_step": int(tracker.window_len) // 2,
                     "final_window": "repeat last input to fill window, trim predictions to real timestamps",
                     "location_thresholds": "1,2,4,8,16 pixels after scaling xy to 256x256",
                     "feature_age_metric_version": "ec_eds_threshold_sweep_v1",
                     "feature_age": "FA is the mean per-threshold positive-track relative age; EFA is the mean per-threshold all-track relative age over the same configured thresholds",
                     "feature_age_threshold_px": fa_threshold,
                     "efa_thresholds_px": list(efa_thresholds),
                     "feature_age_at_selected_threshold": "fa_at_fa_threshold and efa_at_fa_threshold use feature_age_threshold_px; fa_inlier_ratio and fa_seconds also use this threshold",
                     "feature_age_coordinates": "native rectified image pixels; no 256x256 scaling; predicted visibility ignored",
                     "feature_age_visibility_policy": "first contiguous GT-visible span from query; first invisible sample ends span; no re-entry reset",
                     "feature_age_failure": "first error > threshold ends age at last correct timestamp; nonfinite prediction fails; query excluded",
                     "feature_age_reference": "adapted from scripts/benchmark_feature_tracking.py; explicit timestamps avoid legacy failure-index offset",
                     "epe": "original rectified pixels, visible GT only, exclude query frame",
                     "average": "equal weight per sequence", "query": "first frame, all retained tracks",
                     "predicted_visibility": "probability > threshold AND predicted xy inside image",
                     "model_resolution_hw": list(resolution), "resize": "bilinear align_corners=True; inverse-map predictions",
                     "normalization": "channel mean/std over nonzero samples after resizing; per online window" if online
                                      else "channel mean/std over nonzero samples after resizing",
                     "video_background": "full fixed-count model event history; signed count, 99th-percentile contrast; no short-exposure PNGs",
                     "video_timing": "GT timestamp spacing; event history duration varies with event rate"},
    }
    if quality_report is not None:
        summary["event_weight_quality"] = quality_report["overall"]
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Results: {output}\nMean metrics: {json.dumps(average)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", help="Override common.checkpoint")
    parser.add_argument("--max-sequences", type=int, help="Limit sequences for a smoke test")
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()
    with open(args.config) as stream:
        config = yaml.safe_load(stream)
    if args.checkpoint:
        config["common"]["checkpoint"] = args.checkpoint
    run_evaluation(config, args.device, args.max_sequences, args.skip_video)


if __name__ == "__main__":
    main()
