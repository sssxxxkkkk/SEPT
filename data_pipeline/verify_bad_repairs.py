#!/usr/bin/env python3
# Audit depth repair logs and saved point-track annotations; optionally replay repairs.
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def check_saved_annotations(path: Path, num_frames: int | None,
                            tracks: int | None) -> tuple[np.ndarray, float]:
    # annotations.npy is a pickled dictionary: load only your own trusted files.
    data = np.load(path, allow_pickle=True).item()
    if not isinstance(data, dict):
        raise ValueError("annotations.npy is not a dictionary")
    for key in ("frame_indices", "target_points", "occluded"):
        if key not in data:
            raise ValueError(f"missing annotation field: {key}")

    frames = np.asarray(data["frame_indices"])
    pts = np.asarray(data["target_points"])
    occ = np.asarray(data["occluded"])
    if frames.ndim != 1 or len(frames) == 0 or not np.issubdtype(frames.dtype, np.integer):
        raise ValueError("frame_indices must be a nonempty 1-D integer array")
    if np.any(np.diff(frames) <= 0):
        raise ValueError("frame_indices must be strictly increasing")
    if num_frames is not None and len(frames) != num_frames:
        raise ValueError(f"frame count {len(frames)} != {num_frames}")
    if pts.ndim != 3 or pts.shape[-1] != 2 or pts.shape[1] != len(frames) or pts.shape[0] == 0:
        raise ValueError(f"invalid target_points shape: {pts.shape}")
    if tracks is not None and pts.shape[0] != tracks:
        raise ValueError(f"track count {pts.shape[0]} != {tracks}")
    if occ.shape != pts.shape[:2]:
        raise ValueError(f"occluded shape {occ.shape} != {pts.shape[:2]}")
    if not np.issubdtype(pts.dtype, np.number) or not np.all(np.isfinite(pts)):
        raise ValueError("target_points contains nonfinite/non-numeric values")
    if not (np.issubdtype(occ.dtype, np.bool_) or
            (np.issubdtype(occ.dtype, np.number) and np.all((occ == 0) | (occ == 1)))):
        raise ValueError("occluded must be a boolean / 0-1 mask")
    return frames, float(np.mean(occ))


def check_log(log: dict, threshold: float) -> tuple[int, float, float]:
    before = log["before_qc"]
    after = log["after_qc"]
    repairs = log["repairs"]
    count = int(log["repair_count"])
    if not isinstance(repairs, list) or count == 0 or count != len(repairs):
        raise ValueError("repair_count and repairs do not match, or no repairs recorded")
    if before.get("is_bad") is not True or after.get("is_bad") is not False:
        raise ValueError("log did not record BAD -> OK")
    b = float(before["false_occlusion_risk_fraction"])
    a = float(after["false_occlusion_risk_fraction"])
    if not (math.isfinite(b) and math.isfinite(a) and b > threshold and 0 <= a <= threshold):
        raise ValueError(f"QC fraction invalid: before={b}, after={a}, threshold={threshold}")

    seen = set()
    for r in repairs:
        key = (int(r["frame"]), int(r["y"]), int(r["x"]))
        old, new = float(r["old_depth"]), float(r["new_depth"])
        if key in seen or min(key) < 0 or int(r["segmentation_id"]) != 0:
            raise ValueError(f"duplicate/bad repair position or non-background repair: {key}")
        if not (math.isfinite(old) and math.isfinite(new) and old > new > 0):
            raise ValueError(f"invalid old/new depth at {key}: {old} -> {new}")
        seen.add(key)
    return count, b, a


def replay_from_source(scene_dir: Path, log: dict, expected_frames: np.ndarray,
                       args: argparse.Namespace) -> float:
    # This import requires the same TF + Kubric environment as annotator.py.
    import annotator as a
    reader, _ = a.choose_scene_reader(scene_dir, args.hdf5_name, args.num_frames)
    try:
        indices = a.common_frame_indices(reader)[:args.num_frames]
        if not np.array_equal(indices, expected_frames):
            raise ValueError("source frame indices differ from saved annotation")
        metadata = reader.read_metadata()
        size = (args.resolution, args.resolution)
        seg = a.prepare_segmentation_frames(reader, indices, size, len(metadata["instances"]))
        depth = a.load_resized_frames(reader, "depth", indices, size)
    finally:
        reader.close()

    before_bad, before = a.detect_depth_quantization_problem(
        depth, seg, bad_fraction_threshold=args.threshold, verbose=False)
    if not before_bad:
        raise ValueError("current source is no longer BAD; repair log may be stale")
    if not math.isclose(float(before["false_occlusion_risk_fraction"]),
                        float(log["before_qc"]["false_occlusion_risk_fraction"]),
                        rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError("current source BAD fraction disagrees with repair log")

    depth3 = depth[..., 0] if depth.ndim == 4 else depth
    seg3 = seg[..., 0] if seg.ndim == 4 else seg
    corrected = depth.copy()
    dst = corrected[..., 0] if corrected.ndim == 4 else corrected
    for r in log["repairs"]:
        t, y, x = (int(r[k]) for k in ("frame", "y", "x"))
        if not (0 <= t < len(indices) and 0 <= y < depth3.shape[1] and 0 <= x < depth3.shape[2]):
            raise ValueError(f"repair coordinate out of bounds: {(t, y, x)}")
        original = float(depth3[t, y, x])
        if int(seg3[t, y, x]) != 0 or not np.isclose(
                original, r["old_depth"], rtol=1e-5, atol=1e-5):
            raise ValueError(f"log's pixel does not match original background: {(t, y, x)}")
        dst[t, y, x] = r["new_depth"]

    after_bad, after = a.detect_depth_quantization_problem(
        corrected, seg, bad_fraction_threshold=args.threshold, verbose=False)
    if after_bad:
        raise ValueError("replayed repair still fails QC")
    if not math.isclose(float(after["false_occlusion_risk_fraction"]),
                        float(log["after_qc"]["false_occlusion_risk_fraction"]),
                        rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError("replayed QC fraction differs from repair log")

    # Additional check: use the *actual* uint16 converter and full min/max,
    # exactly as main() does. This can differ from the QC proxy if zeros exist.
    vmin, vmax = float(np.min(corrected)), float(np.max(corrected))
    if not (math.isfinite(vmin) and math.isfinite(vmax) and vmax > vmin):
        raise ValueError("repaired volume has invalid full min/max")
    packed = a.convert_float_to_uint16(corrected, vmin, vmax)
    reconstructed = vmin + packed.astype(np.float64) * (vmax - vmin) / 65535.0
    corr3 = corrected[..., 0] if corrected.ndim == 4 else corrected
    rec3 = reconstructed[..., 0] if reconstructed.ndim == 4 else reconstructed
    fg = (seg3 > 0) & np.isfinite(corr3) & (corr3 > 0)
    if not np.any(fg):
        raise ValueError("no valid foreground pixels")
    actual_fraction = float(np.mean(rec3[fg] < 0.99 * corr3[fg]))
    if actual_fraction > args.threshold:
        raise ValueError(f"actual uint16 conversion risk still high: {actual_fraction:.6%}")
    return actual_fraction


def audit_one(scene_dir: Path, args: argparse.Namespace) -> dict:
    log_path = scene_dir / "depth_repair_log.json"
    ann_path = scene_dir / "annotations.npy"
    result = {"index": scene_dir.name, "status": "", "repairs": "", "before": "",
              "after": "", "occluded_fraction": "", "actual_risk": "", "detail": ""}
    if not scene_dir.is_dir():
        result["status"] = "MISSING_SAMPLE_DIR"
        return result
    if not log_path.is_file():
        result["status"] = "NO_REPAIR_LOG" if ann_path.is_file() else "MISSING_ANNOTATION"
        return result

    try:
        with log_path.open("r", encoding="utf-8") as f:
            log = json.load(f)
        count, before, after = check_log(log, args.threshold)
        result.update(repairs=count, before=before, after=after)
        if not ann_path.is_file():
            raise ValueError("depth repair log exists, but annotations.npy is missing")
        frame_indices, occ_rate = check_saved_annotations(
            ann_path, args.num_frames, args.tracks)
        result["occluded_fraction"] = occ_rate
        if ann_path.stat().st_mtime_ns < log_path.stat().st_mtime_ns:
            raise ValueError("annotations.npy is older than repair log (possibly stale)")
        if args.replay:
            if args.resolution is None or args.num_frames is None:
                raise ValueError("--replay requires --resolution and --num_frames")
            result["actual_risk"] = replay_from_source(scene_dir, log, frame_indices, args)
            result["status"] = "REPLAY_QC_OK"
        else:
            result["status"] = "LOG_AND_OUTPUT_OK"
    except Exception as e:
        result["status"] = "NEEDS_REVIEW"
        result["detail"] = f"{type(e).__name__}: {e}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit BAD depth repairs (end_index excluded).")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=7022)
    parser.add_argument("--indices", nargs="*", type=int, help="Only audit these sample IDs")
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--tracks", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--hdf5_name", default="data.hdf5")
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="Same as depth_bad_fraction_threshold used in annotator")
    parser.add_argument("--replay", action="store_true",
                        help="Reload source depth, replay logged pixels and verify actual uint16 risk")
    parser.add_argument("--csv", type=Path, default=Path("repair_audit.csv"))
    args = parser.parse_args()
    if args.indices is None and args.start_index >= args.end_index:
        parser.error("start_index must be smaller than end_index")
    if not 0 < args.threshold <= 1:
        parser.error("threshold must be in (0, 1]")
    if args.replay and (args.resolution is None or args.num_frames is None):
        parser.error("--replay requires --resolution and --num_frames")
    ids = args.indices if args.indices is not None else range(args.start_index, args.end_index)
    rows = []
    for i in ids:
        row = audit_one(args.dataset_path / f"{i:08d}", args)
        rows.append(row)
        if row["status"] not in ("NO_REPAIR_LOG", "LOG_AND_OUTPUT_OK"):
            print(f"{i:08d} {row['status']}: {row['detail'] or 'checked'}")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["index", "status", "repairs",
            "before", "after", "occluded_fraction", "actual_risk", "detail"])
        writer.writeheader()
        writer.writerows(rows)
    print("Summary:", dict(sorted(Counter(r["status"] for r in rows).items())))
    print("Report:", args.csv.resolve())
    return 1 if any(r["status"] in ("NEEDS_REVIEW", "MISSING_ANNOTATION", "MISSING_SAMPLE_DIR")
                    for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
