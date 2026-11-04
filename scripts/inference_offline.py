import argparse
from pathlib import Path
import sys

import yaml
from tqdm import tqdm
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).parent.parent))

from src.data.modules import DataModuleFactory
from src.model.etap.inference_loader import load_tracker_from_checkpoint
from src.utils.event_weight_quality import event_weight_quality_row, write_event_weight_quality_report
from src.utils import Visualizer, compute_tapvid_metrics


def normalize_and_expand_channels(image):
    if not isinstance(image, torch.Tensor):
        raise TypeError("Input must be a torch tensor")

    *batch_dims, height, width = image.shape
    if len(image.shape) < 2:
        raise ValueError("Input tensor must have at least shape (..., height, width)")

    image_flat = image.view(-1, height, width)
    min_val = image_flat.min()
    max_val = image_flat.max()
    range_val = max_val - min_val

    if range_val == 0:
        range_val = torch.ones_like(range_val)

    image_normalized = (image_flat - min_val) / range_val * 255
    image_rgb_flat = image_normalized.to(torch.uint8).unsqueeze(1).repeat(1, 3, 1, 1)
    image_rgb = image_rgb_flat.view(*batch_dims, 3, height, width)
    return image_rgb


def save_event_weight_visualization(raw_voxels, weighted_voxels, weights, save_dir, sequence_name,
                                    timestamps, frame_stride=1, max_frames=0):
    if raw_voxels.ndim != 5 or weighted_voxels.ndim != 5 or weights.ndim != 5:
        raise ValueError("raw_voxels, weighted_voxels and weights must be [B,T,C,H,W]")

    raw_voxels = raw_voxels.detach().float().cpu()
    weighted_voxels = weighted_voxels.detach().float().cpu()
    weights = weights.detach().float().cpu()

    raw_map = raw_voxels.abs().sum(dim=2)
    weighted_map = weighted_voxels.abs().sum(dim=2)
    weight_map = weights.mean(dim=2)

    sequence_dir = Path(save_dir) / sequence_name
    sequence_dir.mkdir(parents=True, exist_ok=True)

    T = raw_map.shape[1]
    timestamps = torch.as_tensor(timestamps).detach().cpu().reshape(-1)
    if timestamps.numel() != T:
        raise ValueError(f"Expected {T} timestamps, got {timestamps.numel()}")
    frame_indices = list(range(0, T, max(int(frame_stride), 1)))
    if max_frames > 0:
        frame_indices = frame_indices[:max_frames]

    for t in frame_indices:
        raw_t = raw_map[0, t]
        weighted_t = weighted_map[0, t]
        weight_t = weight_map[0, t]
        event_evidence_t = weighted_t
        intensity_max = max(torch.quantile(raw_t.flatten(), 0.99).item(), 1e-8)

        weight_delta = (weight_t - 1.0).abs()
        weight_range = torch.quantile(weight_delta.flatten(), 0.99).item()
        weight_range = max(weight_range, 1e-3)

        evidence_max = max(torch.quantile(event_evidence_t.flatten(), 0.99).item(), 1e-8)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        axes[0].imshow(raw_t.numpy(), cmap="gray", vmin=0, vmax=intensity_max)
        axes[0].set_title("Event Tensor")
        axes[0].axis("off")

        im_weight = axes[1].imshow(
            weight_t.numpy(),
            cmap="coolwarm",
            vmin=1.0 - weight_range,
            vmax=1.0 + weight_range,
        )
        axes[1].set_title("Event Weights")
        axes[1].axis("off")
        fig.colorbar(im_weight, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(
            event_evidence_t.numpy(),
            cmap="gray",
            vmin=0,
            vmax=evidence_max,
        )
        axes[2].set_title("Event Evidence")
        axes[2].axis("off")

        plt.tight_layout()
        timestamp = float(timestamps[t].item())
        timestamp_name = f"{timestamp:.6f}".replace("-", "m").replace(".", "p")
        plt.savefig(
            sequence_dir / f"timestamp_{timestamp_name}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        type=str,
        default='config/exe/inference_offline/evimo2_etap.yaml',
    )
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    output_dir = config['common'].get('output_dir', 'output/inference_sept')
    output_dir = Path(output_dir) / config['common']['exp_name']
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = config['common'].get('checkpoint')
    if checkpoint_path is None:
        raise ValueError("common.checkpoint is required")

    inference_config = config.get('inference', {})
    iters = int(inference_config.get('iters', 6))
    visibility_threshold = float(inference_config.get('visibility_threshold', 0.8))

    visualize_event_weights = bool(inference_config.get('visualize_event_weights', False))
    event_weight_frame_stride = int(inference_config.get('event_weight_frame_stride', 1))
    event_weight_max_frames = int(inference_config.get('event_weight_max_frames', 0))

    data_module = DataModuleFactory.create(config['data'])
    data_module.prepare_data()
    test_set = data_module.test_dataset

    tracker = load_tracker_from_checkpoint(
        model_config=config['model'],
        checkpoint_path=checkpoint_path,
        device=args.device,
    )

    viz = Visualizer(
        save_dir=output_dir,
        tracks_leave_trace=-1,
    )

    event_weight_dir = output_dir / "event_weight_visualization"
    if visualize_event_weights:
        event_weight_dir.mkdir(parents=True, exist_ok=True)

    seq_names = []
    sequence_metrics = []
    quality_rows = []

    for i, sample in tqdm(
        enumerate(test_set),
        total=len(test_set),
        desc="Testing",
    ):
        voxels = sample.voxels[None].to(args.device)
        trajs_g = sample.trajectory[None].to(args.device) if sample.trajectory is not None else None
        vis_g = sample.visibility[None].to(args.device) if sample.visibility is not None else None
        queries = sample.query_points[None].to(args.device)

        B, T, C, H, W = voxels.shape

        weighted_voxels = None
        event_weights = None

        if visualize_event_weights and getattr(tracker, "event_weighter", None) is not None:
            with torch.no_grad():
                weighted_voxels, _, event_weight_stats = tracker.event_weighter(
                    voxels,
                    return_weights=True,
                )
                event_weights = event_weight_stats["event_weights"]

            print(
                f"[{sample.seq_name}] "
                f"weight_mean={event_weight_stats['event_weight_mean'].item():.4f}, "
                f"weight_std={event_weight_stats['event_weight_std'].item():.4f}, "
                f"weight_min={event_weight_stats['event_weight_min'].item():.4f}, "
                f"weight_max={event_weight_stats['event_weight_max'].item():.4f}"
            )

        with torch.no_grad():
            result = tracker(
                voxels,
                queries,
                iters=iters,
            )
            predictions = result['coords_predicted']
            visibility = result['vis_predicted']

        if weighted_voxels is not None and event_weights is not None:
            for frame_index in range(T):
                quality_rows.append(event_weight_quality_row(
                    voxels[0, frame_index], weighted_voxels[0, frame_index],
                    sample.seq_name, frame_index, sample.timestamps[frame_index], "s",
                ))
            save_event_weight_visualization(
                raw_voxels=voxels,
                weighted_voxels=weighted_voxels,
                weights=event_weights,
                save_dir=event_weight_dir,
                sequence_name=sample.seq_name,
                timestamps=sample.timestamps,
                frame_stride=event_weight_frame_stride,
                max_frames=event_weight_max_frames,
            )

        if visibility.dtype != torch.bool:
            visibility = visibility > visibility_threshold

        if inference_config.get("visualize_rgb", False) and sample.rgbs is not None:
            video = sample.rgbs[None].cpu().to(torch.uint8)
        else:
            projection = voxels.sum(2).cpu()
            lower_bound = torch.tensor(np.percentile(projection.numpy(), 2))
            upper_bound = torch.tensor(np.percentile(projection.numpy(), 98))
            projection_clipped = torch.clamp(projection, lower_bound, upper_bound)
            video = normalize_and_expand_channels(projection_clipped)

        viz.visualize(
            video=video,
            tracks=predictions,
            visibility=visibility,
            filename=f"pred_{sample.seq_name}",
        )

        if trajs_g is not None and vis_g is not None:
            viz.visualize(
                video=video,
                tracks=trajs_g,
                visibility=vis_g,
                filename=f"gt_{sample.seq_name}",
            )

            queries_np = queries.cpu().numpy()
            trajs_g_np = trajs_g.cpu().numpy().transpose(0, 2, 1, 3)
            gt_occluded_np = ~vis_g.cpu().numpy().transpose(0, 2, 1)
            trajs_pred_np = predictions.cpu().numpy().transpose(0, 2, 1, 3)
            pred_occluded_np = ~visibility.cpu().numpy().transpose(0, 2, 1)

            seq_metrics = compute_tapvid_metrics(
                query_points=queries_np,
                gt_occluded=gt_occluded_np,
                gt_tracks=trajs_g_np,
                pred_occluded=pred_occluded_np,
                pred_tracks=trajs_pred_np,
                query_mode="first",
            )

            for key in (
                "event_weight_mean",
                "event_weight_std",
                "event_weight_min",
                "event_weight_max",
                "marginal_prior_reg",
                "marginal_correction_norm_mean",
                "marginal_correction_norm_max",
                "marginal_confidence_mean",
            ):
                value = result.get(key)
                if value is not None:
                    if torch.is_tensor(value):
                        value = value.detach().cpu().item()
                    seq_metrics[key] = float(value)

            seq_names.append(sample.seq_name)
            sequence_metrics.append(seq_metrics)

    if quality_rows:
        quality = write_event_weight_quality_report(quality_rows, event_weight_dir)["overall"]
        print(f"Event contrast mean: {quality}")

    if not sequence_metrics:
        print("No ground-truth tracks were provided; skipping TAP-Vid metrics.")
        print(f"Predictions and visualizations saved to: {output_dir}")
        print("Done.")
        return

    data = []
    for seq_name, seq_metrics in zip(seq_names, sequence_metrics):
        row = {'sequence': seq_name}
        row.update(seq_metrics)
        data.append(row)

    avg_metrics = {}
    metric_keys = sequence_metrics[0].keys()

    for key in metric_keys:
        values = [metrics[key] for metrics in sequence_metrics]
        avg_metrics[key] = np.mean(values)

    avg_row = {'sequence': 'average'}
    avg_row.update(avg_metrics)
    data.append(avg_row)

    df = pd.DataFrame(data)

    first_columns = [
        'sequence',
        'occlusion_accuracy',
        'average_jaccard',
        'average_pts_within_thresh',
    ]

  
    other_columns = [
        col for col in df.columns if col not in first_columns
    ]
    df = df[first_columns + other_columns]

    csv_path = output_dir / 'sequence_metrics.csv'
    df.to_csv(csv_path, index=False)

    print(f'Metrics saved to: {csv_path}')
    print('Done.')


if __name__ == '__main__':
    main()
