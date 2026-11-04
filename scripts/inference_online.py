import argparse
import subprocess
from pathlib import Path
import sys

import numpy as np
import yaml
import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.model.etap.inference_loader import load_tracker_from_checkpoint
from src.utils.event_weight_quality import event_weight_quality_row, write_event_weight_quality_report

torch.set_float32_matmul_precision('high')


def write_points_to_file(points, timestamps, filepath):
    """Write tracking points to a file."""
    T, N, _ = points.shape
    with open(filepath, 'w') as f:
        for t in range(T):
            for n in range(N):
                x, y = points[t, n]
                f.write(f"{n} {timestamps[t]:.9f} {x:.9f} {y:.9f}\n")


def get_git_commit_hash():
    """Get the current git commit hash."""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.STDOUT).decode().strip()
    except subprocess.CalledProcessError as e:
        print(f"Error obtaining git commit hash: {e.output.decode().strip()}")
        return "unknown"


def normalize_voxels(voxels):
    """Perform channelwise std-mean normalization on voxels."""
    mask = voxels != 0
    count = mask.sum(dim=(0, 2, 3), keepdim=True).clamp(min=1)
    mean = voxels.sum(dim=(0, 2, 3), keepdim=True) / count
    var = (((voxels - mean) ** 2 * mask).sum(dim=(0, 2, 3), keepdim=True) / count)
    std = torch.sqrt(var + 1e-8)
    return torch.where(mask, (voxels - mean) / std, voxels)


def save_event_weight_visualization(raw_voxels, weighted_voxels, weights, save_dir, sequence_name,
                                    timestamps, frame_start=0, frame_stride=1, max_frames=0):
    import matplotlib.pyplot as plt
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
    frame_start = max(int(frame_start), 0)
    frame_stride = max(int(frame_stride), 1)
    frame_indices = list(range(frame_start, T, frame_stride))
    if max_frames > 0:
        frame_indices = frame_indices[:max_frames]

    for t in frame_indices:
        raw_t = raw_map[0, t]
        weight_t = weight_map[0, t]
        event_evidence_t = weighted_map[0, t]
        intensity_max = max(torch.quantile(raw_t.flatten(), 0.99).item(), 1e-8)

        weight_delta = (weight_t - 1.0).abs()
        weight_range = max(torch.quantile(weight_delta.flatten(), 0.99).item(), 1e-3)

        evidence_max = max(torch.quantile(event_evidence_t.flatten(), 0.99).item(), 1e-8)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        axes[0].imshow(raw_t.numpy(), cmap="gray", vmin=0, vmax=intensity_max)
        axes[0].set_title("Event Tensor")
        axes[0].axis("off")

        im_weight = axes[1].imshow(
            weight_t.numpy(), cmap="coolwarm",
            vmin=1.0 - weight_range, vmax=1.0 + weight_range
        )
        axes[1].set_title("Event Weights")
        axes[1].axis("off")
        fig.colorbar(im_weight, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(
            event_evidence_t.numpy(), cmap="gray",
            vmin=0, vmax=evidence_max
        )
        axes[2].set_title("Event Evidence")
        axes[2].axis("off")

        plt.tight_layout()
        timestamp = float(timestamps[t].item())
        timestamp_name = f"{timestamp:.6f}".replace("-", "m").replace(".", "p")
        plt.savefig(sequence_dir / f"timestamp_{timestamp_name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/exe/inference_online/feature_tracking_etap.yaml')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--max-sequences', type=int, help='M3ED: limit the sequence count')
    parser.add_argument('--skip-video', action='store_true', help='M3ED: save predictions/metrics without videos')
    parser.add_argument('--video-only', action='store_true', help='M3ED: re-render saved predictions using fixed-count event stacks; no model inference')
    args = parser.parse_args()

    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config['data']['dataset_name'] == 'm3ed_tracking':
        # Same online state/window mechanism as the existing datasets. This
        # path also retains the short final window and scores visibility GT.
        from eval_m3ed_tracking import render_saved_videos, run_evaluation
        if args.video_only:
            if args.skip_video:
                parser.error('--video-only and --skip-video cannot be combined')
            render_saved_videos(config, args.max_sequences)
            return
        config['runtime_info'] = {'command': ' '.join(sys.argv), 'git_commit': get_git_commit_hash()}
        run_evaluation(config, args.device, args.max_sequences,
                       args.skip_video or not config.get('inference', {}).get('save_video', True), online=True)
        return

    if args.video_only:
        parser.error('--video-only currently supports dataset_name: m3ed_tracking')

    from tqdm import tqdm
    from src.data.modules import DataModuleFactory
    from src.utils import Visualizer, normalize_and_expand_channels, make_grid

    project_root = Path(__file__).parent.parent
    output_root = Path(config['common'].get('output_dir', 'output/inference_sept'))
    if not output_root.is_absolute():
        output_root = project_root / output_root
    save_dir = output_root / config['common']['exp_name']
    save_dir.mkdir(parents=True, exist_ok=True)

    config['runtime_info'] = {
        'command': ' '.join(sys.argv),
        'git_commit': get_git_commit_hash()
    }
    with open(save_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    inference_config = config.get('inference', {})
    iters = int(inference_config.get('iters', 6))
    visualize_event_weights = bool(inference_config.get('visualize_event_weights', False))
    event_weight_frame_stride = int(inference_config.get('event_weight_frame_stride', 1))
    event_weight_max_frames = int(inference_config.get('event_weight_max_frames', 0))

    add_support_points = inference_config.get(
        'add_support_points',
        config['common'].get('add_support_points', False)
    )
    if add_support_points:
        support_point_stride = inference_config.get(
            'support_point_stride',
            config['common'].get('support_point_stride', 20)
        )
        height, width = config['common']['height'], config['common']['width']

    device = torch.device(args.device)

    data_module = DataModuleFactory.create(config['data'])
    data_module.prepare_data()

    checkpoint_path = config['common'].get('checkpoint', config['common'].get('ckp_path'))
    if checkpoint_path is None:
        raise ValueError("common.checkpoint is required (common.ckp_path is also supported for compatibility)")

    tracker = load_tracker_from_checkpoint(
        model_config=config['model'],
        checkpoint_path=checkpoint_path,
        device=device
    )

    viz = Visualizer(
        save_dir=save_dir,
        pad_value=0,
        linewidth=1,
        tracks_leave_trace=-1,
        show_first_frame=5
    )

    event_weight_dir = save_dir / "event_weight_visualization"
    if visualize_event_weights:
        event_weight_dir.mkdir(parents=True, exist_ok=True)
        if getattr(tracker, "event_weighter", None) is None:
            print("Warning: visualize_event_weights=True, but tracker.event_weighter is None.")

    quality_rows = []
    for dataset in data_module.test_datasets:
        sequence_name = dataset.subsequence_name
        tracker.init_video_online_processing()
        timestamps_s = None

        original_queries = dataset.query_points.to(device)

        if add_support_points:
            support_query_xy = torch.from_numpy(
                make_grid(height, width, stride=support_point_stride)
            ).float().to(device)
            support_num_queries = support_query_xy.shape[0]
            support_query_t = torch.zeros(
                support_num_queries,
                dtype=torch.int64,
                device=device
            )
            support_queries = torch.cat([support_query_t[:, None], support_query_xy], dim=1)
            queries = torch.cat([original_queries, support_queries])

            print(
                f"Added {support_num_queries} support points "
                f"to {original_queries.shape[0]} original queries"
            )
        else:
            queries = original_queries
            support_num_queries = 0

        event_visus = None

        memory_diagnostics = {
            "marginal_prior_reg": [],
            "marginal_correction_norm_mean": [],
            "marginal_correction_norm_max": [],
            "marginal_confidence_mean": [],
        }

        event_weight_diagnostics = {
            "event_weight_mean": [],
            "event_weight_std": [],
            "event_weight_min": [],
            "event_weight_max": [],
        }

        for sample, start_idx in tqdm(dataset, desc=f'Predicting {sequence_name}'):
            assert start_idx == tracker.online_ind

            voxels = sample.voxels.to(device)
            window_len = voxels.shape[0]
            step = window_len // 2
            overlap = window_len - step

            if timestamps_s is None:
                timestamps_s = sample.timestamps
            else:
                timestamps_s = torch.cat([timestamps_s, sample.timestamps[-step:]])

            voxels = normalize_voxels(voxels)

            weighted_voxels = None
            event_weights = None

            if visualize_event_weights and getattr(tracker, "event_weighter", None) is not None:
                with torch.no_grad():
                    weighted_voxels, _, event_weight_stats = tracker.event_weighter(
                        voxels[None],
                        return_weights=True,
                    )
                    event_weights = event_weight_stats["event_weights"]

                for key in event_weight_diagnostics:
                    value = event_weight_stats[key]
                    if torch.is_tensor(value):
                        value = value.detach().cpu().item()
                    event_weight_diagnostics[key].append(float(value))

                print(
                    f"[{sequence_name} | start={start_idx}] "
                    f"weight_mean={event_weight_stats['event_weight_mean'].item():.4f}, "
                    f"weight_std={event_weight_stats['event_weight_std'].item():.4f}, "
                    f"weight_min={event_weight_stats['event_weight_min'].item():.4f}, "
                    f"weight_max={event_weight_stats['event_weight_max'].item():.4f}"
                )

            with torch.no_grad():
                results = tracker(
                    video=voxels[None],
                    queries=queries[None],
                    is_online=True,
                    iters=iters
                )

            coords_predicted = results['coords_predicted'].clone()
            vis_predicted = results['vis_predicted']

            if weighted_voxels is not None and event_weights is not None:
                frame_start = 0 if start_idx == 0 else overlap
                for local_index in range(frame_start, window_len):
                    quality_rows.append(event_weight_quality_row(
                        voxels[local_index], weighted_voxels[0, local_index],
                        sequence_name, start_idx + local_index,
                        sample.timestamps[local_index], "s",
                    ))
                save_event_weight_visualization(
                    raw_voxels=voxels[None],
                    weighted_voxels=weighted_voxels,
                    weights=event_weights,
                    save_dir=event_weight_dir,
                    sequence_name=sequence_name,
                    timestamps=sample.timestamps,
                    frame_start=frame_start,
                    frame_stride=event_weight_frame_stride,
                    max_frames=event_weight_max_frames,
                )

            for key in memory_diagnostics:
                value = results.get(key)
                if value is not None:
                    if torch.is_tensor(value):
                        value = value.detach().cpu().item()
                    memory_diagnostics[key].append(float(value))

            if support_num_queries > 0:
                coords_predicted = coords_predicted[:, :, :-support_num_queries]
                vis_predicted = vis_predicted[:, :, :-support_num_queries]

            event_visu = normalize_and_expand_channels(voxels.sum(dim=1))
            event_visus = (
                torch.cat([event_visus, event_visu[-step:]])
                if event_visus is not None
                else event_visu
            )

        output_file = save_dir / f'{sequence_name}.npz'
        np.savez(
            output_file,
            coords_predicted=coords_predicted[0].cpu().numpy(),
            vis_logits=vis_predicted[0].cpu().numpy(),
            vis_predicted=vis_predicted[0].cpu().numpy(),
            timestamps=timestamps_s.cpu().numpy(),
            # **{
            #     key: np.asarray(values, dtype=np.float32)
            #     for key, values in memory_diagnostics.items()
            # },
            # **{
            #     key: np.asarray(values, dtype=np.float32)
            #     for key, values in event_weight_diagnostics.items()
            # }
        )

        output_file = save_dir / f'{sequence_name}.txt'
        write_points_to_file(
            coords_predicted.cpu().numpy()[0],
            timestamps_s,
            output_file
        )

        viz.visualize(
            event_visus[None],
            coords_predicted,
            filename=sequence_name
        )

    if quality_rows:
        quality = write_event_weight_quality_report(quality_rows, event_weight_dir)["overall"]
        print(f"Event contrast mean: {quality}")

    print('Done.')


if __name__ == '__main__':
    main()
