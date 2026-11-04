#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan numbered samples. Existing annotations are depth-QC "
            "checked; clean ones are skipped, unsafe ones are repaired "
            "and regenerated, and missing annotations are generated."
        )
    )

    parser.add_argument(
        "--dataset_path",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--start_index",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--end_index",
        type=int,
        required=True,
        help="Exclusive end index.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--tracks_to_sample",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--hdf5_name",
        default="data.hdf5",
        help="HDF5 filename inside each sample directory.",
    )
    parser.add_argument(
        "--annotator",
        type=Path,
        default=Path(__file__).resolve().with_name(
            "annotator.py"
        ),
        help="Path to the per-sample annotator.",
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="Continue scanning after one sample fails.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress annotator stdout and stderr.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate even clean existing annotations.",
    )

    # Optional tuning; defaults are suitable for the identified failure.
    parser.add_argument(
        "--depth_bad_fraction_threshold",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--depth_extreme_threshold",
        type=float,
        default=1000.0,
    )
    parser.add_argument(
        "--depth_robust_percentile",
        type=float,
        default=99.999,
    )
    parser.add_argument(
        "--depth_outlier_ratio",
        type=float,
        default=100.0,
    )
    parser.add_argument(
        "--max_depth_repairs",
        type=int,
        default=1000,
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    dataset_path = args.dataset_path.resolve()
    annotator_path = args.annotator.resolve()

    if not dataset_path.is_dir():
        print(
            f"Dataset path does not exist: {dataset_path}",
            file=sys.stderr,
        )
        return 2

    if not annotator_path.is_file():
        print(
            f"Annotator script does not exist: {annotator_path}",
            file=sys.stderr,
        )
        return 2

    if args.start_index >= args.end_index:
        print(
            "--start_index must be smaller than --end_index.",
            file=sys.stderr,
        )
        return 2

    failed_samples: list[int] = []

    for example_index in range(
        args.start_index,
        args.end_index,
    ):
        sample_dir = (
            dataset_path
            / f"{example_index:08d}"
        )
        raw_dir = sample_dir / "raw"
        hdf5_path = (
            sample_dir
            / args.hdf5_name
        )

        print(
            f"\nProcessing example {example_index} "
            f"({sample_dir.name})"
        )

        if not sample_dir.is_dir():
            print(
                "Failed: sample directory does not exist: "
                f"{sample_dir}"
            )
            failed_samples.append(example_index)

            if not args.continue_on_error:
                break
            continue

        if (
            not raw_dir.is_dir()
            and not hdf5_path.is_file()
        ):
            print(
                "Failed: neither raw/ nor HDF5 exists:\n"
                f"  raw:  {raw_dir}\n"
                f"  hdf5: {hdf5_path}"
            )
            failed_samples.append(example_index)

            if not args.continue_on_error:
                break
            continue

        command = [
            sys.executable,
            str(annotator_path),
            f"--scene_dir={sample_dir}",
            f"--hdf5_name={args.hdf5_name}",
            f"--resolution={args.resolution}",
            f"--num_frames={args.num_frames}",
            f"--output_dir={sample_dir}",
            f"--tracks_to_sample={args.tracks_to_sample}",
            (
                "--depth_bad_fraction_threshold="
                f"{args.depth_bad_fraction_threshold}"
            ),
            (
                "--depth_extreme_threshold="
                f"{args.depth_extreme_threshold}"
            ),
            (
                "--depth_robust_percentile="
                f"{args.depth_robust_percentile}"
            ),
            (
                "--depth_outlier_ratio="
                f"{args.depth_outlier_ratio}"
            ),
            (
                "--max_depth_repairs="
                f"{args.max_depth_repairs}"
            ),
        ]

        if args.force:
            command.append("--force")

        run_kwargs = {}

        if args.quiet:
            run_kwargs = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }

        result = subprocess.run(
            command,
            check=False,
            **run_kwargs,
        )

        if result.returncode == 0:
            print(
                f"Successfully processed example "
                f"{example_index}"
            )
        else:
            print(
                f"Failed to process example "
                f"{example_index}, "
                f"return code: {result.returncode}"
            )
            failed_samples.append(example_index)

            if not args.continue_on_error:
                break

    if failed_samples:
        print(
            "\nFailed sample indices: "
            + ", ".join(
                map(str, failed_samples)
            )
        )
        return 1

    print(
        "\nAll selected samples were processed successfully."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
