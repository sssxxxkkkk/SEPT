#!/usr/bin/env python3
"""Compute FA/EFA from saved M3ED predictions without running a model."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.m3ed_feature_age import feature_age_metrics


AGE_METRIC_KEYS = ("fa", "efa", "fa_at_fa_threshold", "efa_at_fa_threshold",
                   "fa_inlier_ratio", "fa_inlier_ratio_mean", "fa_seconds")


def sync_inference_results(pred_dir, rows, curves, average, provenance, threshold, thresholds):
    """Refresh only age metrics in a matching saved inference report."""
    result_dir = pred_dir.parent
    csv_path, curve_path, summary_path = (result_dir / "sequence_metrics.csv",
                                         result_dir / "feature_age_thresholds.csv",
                                         result_dir / "summary.json")
    if not all(path.is_file() for path in (csv_path, curve_path, summary_path)):
        raise FileNotFoundError(f"Missing saved inference report in {result_dir}")
    with csv_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns, previous = list(reader.fieldnames or []), list(reader)
    saved = json.loads(summary_path.read_text())
    names = {row["sequence"] for row in rows}
    old_rows = {row["sequence"]: row for row in previous if row["sequence"] != "average"}
    old_manifest = {item["sample"]: item for item in saved.get("samples", [])}
    if (set(old_rows) != names or set(old_manifest) != names or
            sum(row["sequence"] == "average" for row in previous) != 1):
        raise ValueError("Saved inference report and prediction samples differ; refusing to sync")
    for item in provenance:
        old = old_manifest[item["sequence"]]
        if (old.get("window_id") != item["window_id"] or
                old.get("annotation_sha256") != item["annotation_sha256"]):
            raise ValueError("Saved inference report contains a different annotation window")
    for row in rows:
        old = old_rows[row["sequence"]]
        for key in (*AGE_METRIC_KEYS, "feature_age_tracks", "feature_age_excluded_tracks"):
            old[key] = row[key]
    for row in previous:
        if row["sequence"] == "average":
            row.update(average)
    for key in (*AGE_METRIC_KEYS, "feature_age_tracks", "feature_age_excluded_tracks"):
        if key not in columns:
            columns.append(key)
    for path, fieldnames, content in (
            (csv_path, columns, previous),
            (curve_path, ["sequence", "threshold_px", "fa", "efa", "inlier_ratio"], curves)):
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(content)
        temporary.replace(path)
    saved["average"].update(average)
    saved["metrics_recalculated_at_utc"] = datetime.now(timezone.utc).isoformat()
    protocol = saved.setdefault("protocol", {})
    protocol.update({
        "feature_age_metric_version": "ec_eds_threshold_sweep_v1",
        "feature_age": "FA is mean positive-track age across thresholds; EFA is mean all-track age across the same thresholds",
        "feature_age_threshold_px": threshold,
        "efa_thresholds_px": list(thresholds),
        "feature_age_at_selected_threshold": "fa_at_fa_threshold and efa_at_fa_threshold use feature_age_threshold_px; fa_inlier_ratio and fa_seconds also use this threshold",
    })
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    temporary.write_text(json.dumps(saved, indent=2, ensure_ascii=False, allow_nan=False) + chr(10))
    temporary.replace(summary_path)


def benchmark(config, prediction_directory=None, output_directory=None,
              fa_threshold=None, efa_thresholds=None, sync_inference=False):
    if config["data"].get("dataset_name") != "m3ed_tracking":
        raise ValueError("Expected a M3ED tracking inference config")
    data, inference = config["data"], config.get("inference", {})
    pred_root = Path(prediction_directory or Path(config["common"]["output_dir"]) / config["common"]["exp_name"])
    pred_dir = pred_root / "predictions" if (pred_root / "predictions").is_dir() else pred_root
    output = Path(output_directory) if output_directory else pred_dir.parent / "feature_age"
    threshold = float(fa_threshold if fa_threshold is not None else inference.get("feature_age_threshold_px", 5.0))
    thresholds = efa_thresholds if efa_thresholds is not None else inference.get("efa_thresholds_px", list(range(1, 32)))
    root = Path(data["data_root"])
    if not root.is_dir() or not pred_dir.is_dir():
        raise FileNotFoundError(f"Missing data/prediction directory: {root}, {pred_dir}")
    directory = data.get("tracking_directory", "tracking_annotations_static")
    if Path(directory).name != directory or directory in ("", ".", ".."):
        raise ValueError("tracking_directory must be a single name")
    names = data.get("sequences")
    explicit = names is not None
    if names is None:
        names = sorted(path.name for path in root.iterdir() if path.is_dir())
    rows, curves, provenance = [], [], []
    for name in names:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid sequence name")
        for side in data.get("camera_sides", ["left"]):
            if side not in ("left", "right"):
                raise ValueError("camera_sides must contain left/right")
            pack = root / name / directory / side
            if not (pack / "metadata.json").is_file():
                if explicit:
                    raise FileNotFoundError(pack)
                continue  # Incomplete raw recording without a prepared window.
            meta = json.loads((pack / "metadata.json").read_text())
            labels = json.loads((pack / "annotations.json").read_text())
            if meta.get("tracking_task") != "static_scene" or labels.get("window_id") != meta["window_id"]:
                raise ValueError(f"{pack}: invalid task/window")
            if labels.get("no_static_points") and not labels["tracks"]:
                continue
            if not labels["tracks"] or any(not t.get("static_confirmed") or not all(t["reviewed"]) for t in labels["tracks"]):
                raise ValueError(f"{pack}: annotations must be confirmed and exported")
            digest = hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
            with h5py.File(pack / "tracks_gt.h5", "r") as gt:
                if gt.attrs.get("window_id") != meta["window_id"] or gt.attrs.get("annotation_sha256") != digest:
                    raise ValueError(f"{pack}: stale ground truth; finalize first")
                trajectory, visible = gt["trajectory"][:], gt["visibility"][:].astype(bool)
                timestamps, ids = gt["timestamps_us"][:], gt["track_ids"][:]
            prediction_path = pred_dir / f"{name}__{side}.npz"
            with np.load(prediction_path, allow_pickle=False) as prediction:
                if (str(prediction["window_id"].item()) != meta["window_id"] or
                        str(prediction["annotation_sha256"].item()) != digest or
                        not np.array_equal(prediction["timestamps_us"], timestamps) or
                        not np.array_equal(prediction["track_ids"], ids)):
                    raise ValueError(f"{prediction_path}: stale or misaligned prediction/GT")
                predicted = prediction["trajectory"] if "trajectory" in prediction else prediction["coords_predicted"]
            scores, curve = feature_age_metrics(trajectory, visible, predicted, timestamps, threshold, thresholds)
            sample = f"{name}/{side}"
            rows.append({"sequence": sample, "tracks": len(ids), **scores})
            curves.extend({"sequence": sample, **entry} for entry in curve)
            provenance.append({"sequence": sample, "prediction": str(prediction_path),
                               "window_id": meta["window_id"], "annotation_sha256": digest})
            print(f"{sample}: FA={scores['fa']}, EFA={scores['efa']}, tracks={scores['feature_age_tracks']}", flush=True)
    if not rows:
        raise RuntimeError("No matching M3ED prediction samples")
    average = {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
               if any(r[key] is not None for r in rows) else None for key in AGE_METRIC_KEYS}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "feature_age_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"sequence": "average", **average})
    with (output / "feature_age_thresholds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sequence", "threshold_px", "fa", "efa", "inlier_ratio"])
        writer.writeheader()
        writer.writerows(curves)
    summary = {"sequences": len(rows), "average": average, "samples": provenance,
               "feature_age_threshold_px": threshold, "efa_thresholds_px": list(thresholds),
               "coordinates": "original rectified event-image pixels",
               "visibility": "first continuous GT-visible span; end before first invisible frame; no re-entry reset",
               "failure": "first error > threshold; lifetime ends at last correct timestamp",
               "fa": "mean over thresholds of positive-track relative age; no positive tracks means zero at that threshold",
               "efa": "mean over the same thresholds of all-track relative age, including immediate failures as zero",
               "fa_at_fa_threshold": "positive-track relative age at feature_age_threshold_px",
               "efa_at_fa_threshold": "all-track relative age at feature_age_threshold_px",
               "feature_age_metric_version": "ec_eds_threshold_sweep_v1",
               "aggregation": "equal-weight sequence mean; undefined zero-duration tracks excluded"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if sync_inference:
        sync_inference_results(pred_dir, rows, curves, average, provenance, threshold, thresholds)
    print(f"Results: {output}\nFA={average['fa']}, EFA={average['efa']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Same M3ED inference config used for prediction")
    parser.add_argument("--pred-dir", help="Result root or its predictions/ subdirectory")
    parser.add_argument("--output-dir", help="Default: feature_age/ inside result root")
    parser.add_argument("--fa-threshold-px", type=float, help="Default 5 original-image pixels")
    parser.add_argument("--efa-thresholds-px", type=float, nargs="+", help="Default 1..31 original-image pixels")
    parser.add_argument("--sync-inference-results", action="store_true",
                        help="Also refresh FA/EFA columns in the matching saved inference report")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    benchmark(config, args.pred_dir, args.output_dir, args.fa_threshold_px,
              args.efa_thresholds_px, args.sync_inference_results)


if __name__ == "__main__":
    main()
