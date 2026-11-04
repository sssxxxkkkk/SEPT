"""Read reviewed M3ED static-scene packs without training-data dependencies."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .m3ed_feature_age import feature_age_metrics


@dataclass
class M3EDTrackingSample:
    name: str
    pack: Path
    voxels: torch.Tensor  # [T,C,H,W], unnormalized
    trajectory: np.ndarray  # [T,N,2], original rectified pixels; NaN if behind camera
    visibility: np.ndarray  # [T,N]
    valid: np.ndarray  # Finite projection exists, not a visibility flag
    queries: np.ndarray  # [N,3]: frame,x,y
    timestamps_us: np.ndarray
    track_ids: np.ndarray
    window_id: str
    annotation_sha256: str
    num_events: int
    channel_overlap: bool


def normalize_events(voxels):
    """Training-compatible channel normalization; empty channels stay zero."""
    mask = voxels != 0
    count = mask.sum(dim=(0, 2, 3), keepdim=True).clamp_min(1)
    mean = voxels.sum(dim=(0, 2, 3), keepdim=True) / count
    variance = ((voxels - mean).square() * mask).sum(dim=(0, 2, 3), keepdim=True) / count
    return torch.where(mask, (voxels - mean) / torch.sqrt(variance + 1e-8), voxels)


def _event_stack_channel_overlap(events, meta):
    if "channel_overlap" in events.attrs:
        return bool(events.attrs["channel_overlap"])
    # Legacy exports recorded only a configuration hash. Recover the layout
    # from that hash, rather than silently summing overlapping histories or
    # treating a disjoint first channel as the complete event history.
    with h5py.File(meta["source"], "r") as source:
        width, height = map(int, source[f"prophesee/{meta['side']}/calib/resolution"][:])
    base = {"representation_name": "event_stack", "num_stacks": int(events["representations"].shape[1]),
            "image_shape": (height, width)}
    for interpolation in (None, "bilinear", "nearest_neighbor"):
        for overlap in (None, False, True):
            for centered in (None, False):
                config = dict(base)
                for key, value in (("interpolation", interpolation), ("channel_overlap", overlap),
                                   ("centered_channels", centered)):
                    if value is not None:
                        config[key] = value
                signature = hashlib.sha256(json.dumps({"representation": config, "num_events": int(meta["num_events"])},
                                                      sort_keys=True).encode()).hexdigest()
                if signature == events.attrs.get("representation_sha256"):
                    return bool(overlap)
    raise ValueError("Unknown legacy event-stack layout; regenerate event representations with --force")


def read_tracking_sample(pack, representation_name="event_stack_static_2s"):
    pack = Path(pack)
    meta = json.loads((pack / "metadata.json").read_text())
    labels = json.loads((pack / "annotations.json").read_text())
    if meta.get("tracking_task") != "static_scene" or labels.get("window_id") != meta["window_id"]:
        raise ValueError("Wrong task or annotation window")
    if not labels["tracks"] or len(labels["tracks"]) > 128:
        raise ValueError("Expected 1..128 retained tracks")
    if any(not t.get("static_confirmed") or not all(t["reviewed"]) for t in labels["tracks"]):
        raise ValueError("Annotations require human confirmation and finalize")
    digest = hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
    # Loading inputs must not bypass the source-change checks in preprocessing.
    for source in [{"path": meta["source"], "size": meta["source_size"],
                    "mtime_ns": meta["source_mtime_ns"]}, *meta.get("geometry_sources", [])]:
        path = Path(source["path"])
        if (not path.is_file() or path.stat().st_size != source["size"] or
                path.stat().st_mtime_ns != source["mtime_ns"]):
            raise ValueError("Source recording changed since annotation preparation")
    with h5py.File(pack / "tracks_gt.h5", "r") as gt:
        if (gt.attrs.get("annotation_sha256") != digest or gt.attrs.get("window_id") != meta["window_id"]
                or gt.attrs.get("tracking_task") != "static_scene"):
            raise ValueError("Stale or incompatible GT; finalize current annotations")
        trajectory = gt["trajectory"][:].astype(np.float32)
        visibility, valid = gt["visibility"][:].astype(bool), gt["valid"][:].astype(bool)
        queries, timestamps, ids = gt["query_points"][:], gt["timestamps_us"][:], gt["track_ids"][:]
    with h5py.File(pack / "event_representations" / f"{representation_name}.h5", "r") as events:
        if (events.attrs.get("window_id") != meta["window_id"] or
                not np.array_equal(events["timestamps_us"][:], timestamps) or
                not np.allclose(events["intrinsics"][:], meta["K_out"], rtol=0, atol=1e-8)):
            raise ValueError("Event representation and GT time/camera mismatch")
        voxels = events["representations"][:].astype(np.float32)
        num_events = int(events.attrs.get("num_events", meta["num_events"]))
        channel_overlap = _event_stack_channel_overlap(events, meta)
        if num_events < 1 or num_events != int(meta["num_events"]):
            raise ValueError("Event history count differs from annotation metadata")
    frames, points, xy = trajectory.shape
    if (xy != 2 or frames < 2 or visibility.shape != (frames, points) or valid.shape != visibility.shape
            or queries.shape != (points, 3) or len(ids) != points or points != len(labels["tracks"])):
        raise ValueError("Invalid GT shapes")
    if (not np.array_equal(timestamps, meta["timestamps_us"]) or np.any(np.diff(timestamps) <= 0)
            or voxels.ndim != 4 or voxels.shape[0] != frames
            or voxels.shape[-2:] != (meta["height"], meta["width"]) or not np.isfinite(voxels).all()):
        raise ValueError("Invalid event tensor or timestamps")
    finite = np.isfinite(trajectory).all(axis=-1)
    if not np.array_equal(valid, finite) or np.any(visibility & ~valid):
        raise ValueError("Visible GT must have valid coordinates")
    inside = (finite & (trajectory[..., 0] >= 0) & (trajectory[..., 0] < meta["width"])
              & (trajectory[..., 1] >= 0) & (trajectory[..., 1] < meta["height"]))
    if (np.any(visibility & ~inside) or not visibility[0].all() or
            not np.isfinite(queries).all() or np.any(queries[:, 0] != 0)
            or not np.allclose(queries[:, 1:], trajectory[0], atol=1e-5)):
        raise ValueError("Invalid visible first-frame queries")
    return M3EDTrackingSample(
        f"{meta['sequence']}/{meta['side']}", pack, torch.from_numpy(voxels), trajectory,
        visibility, valid, queries.astype(np.float32), timestamps, ids,
        meta["window_id"], digest, num_events, channel_overlap,
    )


def discover_tracking_packs(data_root, directory="tracking_annotations_static", sides=("left",), sequences=None):
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if Path(directory).name != directory or directory in ("", ".", ".."):
        raise ValueError("directory must be a single directory name")
    if not sides or any(side not in ("left", "right") for side in sides):
        raise ValueError("sides must contain left/right")
    names = sorted(path.name for path in root.iterdir() if path.is_dir()) if sequences is None else sequences
    packs = []
    for name in names:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("sequences must contain directory names")
        for side in sides:
            pack = root / name / directory / side
            if (pack / "metadata.json").is_file():
                packs.append(pack)
            elif sequences is not None:
                raise FileNotFoundError(pack)
    return packs


def tracking_metrics(trajectory, visible, predictions, predicted_visible, width, height):
    """First-query TAP-Vid metrics in 256x256 space, EPE in native pixels.

    Invisible samples still contribute to visibility accuracy and Jaccard false
    positives; NaN positions behind the camera never enter location errors.
    """
    trajectory, predictions = np.asarray(trajectory), np.asarray(predictions)
    visible, predicted_visible = np.asarray(visible, bool), np.asarray(predicted_visible, bool)
    if (trajectory.shape != predictions.shape or trajectory.ndim != 3 or trajectory.shape[-1] != 2
            or visible.shape != trajectory.shape[:2] or predicted_visible.shape != visible.shape
            or width <= 0 or height <= 0):
        raise ValueError("Invalid metric shapes/resolution")
    if np.any(visible & ~np.isfinite(trajectory).all(axis=-1)):
        raise ValueError("Visible GT contains non-finite coordinates")
    evaluation = np.ones_like(visible)
    evaluation[0] = False  # The known query frame is excluded from all scores.
    target = visible & evaluation
    error = np.zeros(visible.shape, dtype=np.float64)
    difference = predictions[target].astype(np.float64) - trajectory[target]
    error[target] = np.linalg.norm(difference, axis=-1)
    # A failed non-finite visible prediction counts as a miss, not NaN removal.
    error[target & ~np.isfinite(predictions).all(axis=-1)] = np.inf
    scaled_error = np.full(visible.shape, np.inf, dtype=np.float64)
    scaled_error[target] = np.linalg.norm(difference * [256. / width, 256. / height], axis=-1)
    scaled_error[np.isnan(scaled_error)] = np.inf
    n_visible, n_eval = int(target.sum()), int(evaluation.sum())
    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None
    metrics = {"occlusion_accuracy": ratio(((visible == predicted_visible) & evaluation).sum(), n_eval),
               "epe_px": float(np.mean(error[target])) if n_visible else None,
               "median_epe_px": float(np.median(error[target])) if n_visible else None,
               "visible_samples": n_visible, "evaluated_samples": n_eval}
    for threshold in (1, 2, 4, 8, 16):
        correct = (scaled_error < threshold) & target
        true_positive = (correct & predicted_visible).sum()
        false_positive = (predicted_visible & evaluation & ~correct).sum()
        metrics[f"pts_within_{threshold}"] = ratio(correct.sum(), n_visible)
        metrics[f"jaccard_{threshold}"] = ratio(true_positive, n_visible + false_positive)
    for average, prefix in (("average_pts_within_thresh", "pts_within_"), ("average_jaccard", "jaccard_")):
        values = [metrics[f"{prefix}{threshold}"] for threshold in (1, 2, 4, 8, 16)]
        defined = [value for value in values if value is not None]
        metrics[average] = float(np.mean(defined)) if defined else None
    return metrics

