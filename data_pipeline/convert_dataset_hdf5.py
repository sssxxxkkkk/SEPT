#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert each numbered sample directory under dataset_root into one data.hdf5.

Expected input layout:
dataset_root/
├── 00002001/
│   ├── _SUCCESS.json
│   ├── annotations.npy
│   ├── raw/
│   │   ├── rgba_00000.png
│   │   ├── depth_00000.tiff
│   │   └── ...
│   └── events/
│       ├── 0000000000.npz
│       ├── 0000000001.npz
│       └── ...
└── ...

HDF5 layout:
data.hdf5
├── raw/
│   ├── rgba/
│   │   ├── data
│   │   ├── file_names
│   │   ├── frame_indices
│   │   └── source_sha256
│   ├── depth/
│   └── ...
├── raw_auxiliary/             # non-indexed/non-image files under raw/
├── events/
│   ├── files/
│   │   ├── 0000000000/
│   │   │   └── arrays/...
│   │   └── ...
│   └── auxiliary/             # non-NPZ files under events/
└── subsample_indices

Safety properties:
1. Numbered sample folders are discovered and processed in ascending numeric order.
2. A temporary data.hdf5.tmp is written first.
3. Every selected raw image and every NPZ array is compared against the source.
4. The temporary file is atomically renamed to data.hdf5 only after verification.
5. raw/ and events/ are deleted only after successful full verification.
6. Failures are recorded in hdf5_conversion_failures.jsonl.

Examples:
    # Safe test: convert two samples but keep source folders
    python data_pipeline/convert_dataset_hdf5.py data/event_kubric/train --limit 2 --keep-source

    # Formal conversion: verify everything, then delete raw/ and events/
    python data_pipeline/convert_dataset_hdf5.py data/event_kubric/train

    # Parallel mode. Input is submitted in sorted order, but completion order can differ.
    python data_pipeline/convert_dataset_hdf5.py data/event_kubric/train -j 4
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import quote

import cv2
import h5py
import numpy as np
from tqdm import tqdm


IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff",
    ".bmp", ".webp", ".exr", ".pfm",
}

INDEXED_FILE_RE = re.compile(r"^(?P<modality>.+)_(?P<index>\d+)$")


@dataclass(frozen=True)
class RawImageEntry:
    path: Path
    relative_name: str
    modality: str
    frame_index: int


@dataclass(frozen=True)
class AuxiliaryEntry:
    path: Path
    relative_name: str


@dataclass(frozen=True)
class EventEntry:
    path: Path
    relative_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert sorted sample folders containing raw/ and events/ into "
            "verified HDF5 files."
        )
    )
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Dataset root, e.g. data/event_kubric/train",
    )
    parser.add_argument(
        "-o", "--output-name",
        default="data.hdf5",
        help="Output HDF5 filename inside each sample directory.",
    )
    parser.add_argument(
        "-j", "--jobs",
        type=int,
        default=1,
        help=(
            "Number of worker processes. Default 1 guarantees strict ascending "
            "processing order. Values >1 process sorted inputs concurrently."
        ),
    )
    parser.add_argument(
        "-s", "--subsample",
        type=int,
        default=1,
        help="Subsample factor for raw modalities other than rgba.",
    )
    parser.add_argument(
        "-c", "--compression",
        type=int,
        default=4,
        choices=range(0, 10),
        metavar="[0-9]",
        help="Gzip compression level. 0 disables gzip; default 4.",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="Keep raw/ and events/ after successful verification.",
    )
    parser.add_argument(
        "--keep-empty-dirs",
        action="store_true",
        help=(
            "After successful deletion, recreate empty raw/ and events/ folders. "
            "Ignored with --keep-source."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild an existing data.hdf5 when source folders still exist.",
    )
    parser.add_argument(
        "--start-sample",
        default=None,
        help="Process sample names greater than or equal to this value.",
    )
    parser.add_argument(
        "--end-sample",
        default=None,
        help="Process sample names less than or equal to this value.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many sample folders.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print per-sample size and compression statistics.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep data.hdf5.tmp after failure for debugging.",
    )
    return parser.parse_args()


def sample_sort_key(path: Path) -> tuple[int, int | str]:
    """Numbered folders first, in numeric ascending order."""
    if path.name.isdigit():
        return (0, int(path.name))
    return (1, path.name)


def discover_sample_paths(
    dataset_root: Path,
    output_name: str,
    start_sample: str | None,
    end_sample: str | None,
) -> list[Path]:
    sample_paths: list[Path] = []

    for child in dataset_root.iterdir():
        if not child.is_dir():
            continue

        # The shown dataset uses zero-padded numeric sample directory names.
        # Ignoring non-numeric directories prevents accidentally processing logs/.
        if not child.name.isdigit():
            continue

        if start_sample is not None and child.name < start_sample:
            continue
        if end_sample is not None and child.name > end_sample:
            continue

        if (
            (child / "raw").is_dir()
            or (child / "events").is_dir()
            or (child / output_name).is_file()
        ):
            sample_paths.append(child)

    return sorted(sample_paths, key=sample_sort_key)


def load_image(file_path: Path) -> np.ndarray:
    image = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to load image: {file_path}")

    # Preserve the behavior of the original script.
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

    return image


def sha256_file(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def directory_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for file_path in path.rglob("*"):
        if file_path.is_file():
            total += file_path.stat().st_size
    return total


def human_size(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    number = float(value)
    for unit in units:
        if number < 1024.0 or unit == units[-1]:
            return f"{number:.2f} {unit}"
        number /= 1024.0
    return f"{value} B"


def parse_modality_and_index(path: Path) -> tuple[str, int]:
    match = INDEXED_FILE_RE.match(path.stem)
    if match:
        return match.group("modality"), int(match.group("index"))

    # A non-indexed image is still preserved as a one-element modality.
    return path.stem, -1


def collect_raw_entries(
    raw_dir: Path,
    subsample_factor: int,
) -> tuple[dict[str, list[RawImageEntry]], list[AuxiliaryEntry], int]:
    grouped: dict[str, list[RawImageEntry]] = defaultdict(list)
    auxiliary: list[AuxiliaryEntry] = []

    if not raw_dir.is_dir():
        return {}, [], 0

    all_files = sorted(
        (path for path in raw_dir.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(raw_dir).as_posix(),
    )

    for path in all_files:
        relative_name = path.relative_to(raw_dir).as_posix()
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            modality, frame_index = parse_modality_and_index(path)
            grouped[modality].append(
                RawImageEntry(
                    path=path,
                    relative_name=relative_name,
                    modality=modality,
                    frame_index=frame_index,
                )
            )
        else:
            auxiliary.append(
                AuxiliaryEntry(path=path, relative_name=relative_name)
            )

    selected: dict[str, list[RawImageEntry]] = {}
    rgba_total_frames = 0

    for modality in sorted(grouped):
        entries = sorted(
            grouped[modality],
            key=lambda item: (item.frame_index, item.relative_name),
        )
        if modality == "rgba":
            selected[modality] = entries
            rgba_total_frames = len(entries)
        else:
            selected[modality] = entries[::subsample_factor]

    return selected, auxiliary, rgba_total_frames


def collect_event_entries(
    events_dir: Path,
) -> tuple[list[EventEntry], list[AuxiliaryEntry]]:
    npz_entries: list[EventEntry] = []
    auxiliary: list[AuxiliaryEntry] = []

    if not events_dir.is_dir():
        return [], []

    all_files = sorted(
        (path for path in events_dir.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(events_dir).as_posix(),
    )

    for path in all_files:
        relative_name = path.relative_to(events_dir).as_posix()
        if path.suffix.lower() == ".npz":
            npz_entries.append(
                EventEntry(path=path, relative_name=relative_name)
            )
        else:
            auxiliary.append(
                AuxiliaryEntry(path=path, relative_name=relative_name)
            )

    return npz_entries, auxiliary


def gzip_kwargs(compression_level: int, array: np.ndarray) -> dict[str, Any]:
    if compression_level <= 0:
        return {}
    if array.ndim == 0 or array.size == 0:
        return {}

    return {
        "compression": "gzip",
        "compression_opts": compression_level,
        "shuffle": True,
    }


def decode_hdf5_string(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def write_string_dataset(
    group: h5py.Group,
    name: str,
    values: Sequence[str],
) -> h5py.Dataset:
    dtype = h5py.string_dtype(encoding="utf-8")
    return group.create_dataset(
        name,
        data=np.asarray(list(values), dtype=object),
        dtype=dtype,
    )


def encoded_hdf5_name(name: str) -> str:
    # Encodes '/', '%' and other unsafe characters while retaining a reversible name.
    return quote(name, safe="")


def write_raw_modalities(
    h5: h5py.File,
    raw_entries: dict[str, list[RawImageEntry]],
    compression_level: int,
) -> None:
    raw_group = h5.create_group("raw")
    raw_group.attrs["modalities"] = json.dumps(
        sorted(raw_entries.keys()), ensure_ascii=False
    )

    for modality in sorted(raw_entries):
        entries = raw_entries[modality]
        if not entries:
            continue

        modality_group = raw_group.create_group(encoded_hdf5_name(modality))
        modality_group.attrs["modality"] = modality
        modality_group.attrs["count"] = len(entries)

        first_image = load_image(entries[0].path)
        output_shape = (len(entries),) + first_image.shape

        dataset_kwargs: dict[str, Any] = {}
        if compression_level > 0:
            dataset_kwargs.update(
                compression="gzip",
                compression_opts=compression_level,
                shuffle=True,
            )

        # One image per chunk supports efficient frame-wise access and bounded memory.
        chunks = (1,) + first_image.shape
        data_dataset = modality_group.create_dataset(
            "data",
            shape=output_shape,
            dtype=first_image.dtype,
            chunks=chunks,
            **dataset_kwargs,
        )

        names: list[str] = []
        frame_indices: list[int] = []
        hashes: list[str] = []

        for index, entry in enumerate(entries):
            image = first_image if index == 0 else load_image(entry.path)

            if image.shape != first_image.shape:
                raise ValueError(
                    f"Inconsistent image shape in modality {modality!r}: "
                    f"{entry.path} has {image.shape}, expected {first_image.shape}"
                )
            if image.dtype != first_image.dtype:
                raise ValueError(
                    f"Inconsistent image dtype in modality {modality!r}: "
                    f"{entry.path} has {image.dtype}, expected {first_image.dtype}"
                )

            data_dataset[index] = image
            names.append(entry.relative_name)
            frame_indices.append(entry.frame_index)
            hashes.append(sha256_file(entry.path))

        write_string_dataset(modality_group, "file_names", names)
        modality_group.create_dataset(
            "frame_indices",
            data=np.asarray(frame_indices, dtype=np.int64),
        )
        hash_dtype = h5py.string_dtype(encoding="ascii", length=64)
        modality_group.create_dataset(
            "source_sha256",
            data=np.asarray(hashes, dtype="S64"),
            dtype=hash_dtype,
        )


def write_auxiliary_files(
    parent_group: h5py.Group,
    entries: Sequence[AuxiliaryEntry],
    compression_level: int,
) -> None:
    parent_group.attrs["count"] = len(entries)

    for index, entry in enumerate(entries):
        item_group = parent_group.create_group(f"{index:08d}")
        payload = entry.path.read_bytes()
        payload_array = np.frombuffer(payload, dtype=np.uint8)

        item_group.attrs["relative_name"] = entry.relative_name
        item_group.attrs["source_sha256"] = hashlib.sha256(payload).hexdigest()
        item_group.attrs["size_bytes"] = len(payload)

        kwargs = gzip_kwargs(compression_level, payload_array)
        item_group.create_dataset("data", data=payload_array, **kwargs)


def write_event_array(
    arrays_group: h5py.Group,
    key: str,
    array: np.ndarray,
    compression_level: int,
) -> None:
    encoded_key = encoded_hdf5_name(key)

    # Object arrays cannot be represented safely as a normal HDF5 numerical dataset.
    # Store such an array as a complete NPY byte stream so that its dtype and shape survive.
    if array.dtype.kind == "O":
        key_group = arrays_group.create_group(encoded_key)
        key_group.attrs["original_key"] = key
        key_group.attrs["storage"] = "npy_bytes"
        key_group.attrs["numpy_dtype"] = array.dtype.str

        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=True)
        payload = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
        key_group.create_dataset(
            "data",
            data=payload,
            **gzip_kwargs(compression_level, payload),
        )
        return

    # h5py does not directly store NumPy fixed-width Unicode dtype.
    if array.dtype.kind == "U":
        string_dtype = h5py.string_dtype(encoding="utf-8")
        dataset = arrays_group.create_dataset(
            encoded_key,
            data=array.astype(object),
            dtype=string_dtype,
        )
        dataset.attrs["storage"] = "utf8"
        dataset.attrs["original_key"] = key
        dataset.attrs["numpy_dtype"] = array.dtype.str
        return

    dataset = arrays_group.create_dataset(
        encoded_key,
        data=array,
        **gzip_kwargs(compression_level, array),
    )
    dataset.attrs["storage"] = "array"
    dataset.attrs["original_key"] = key
    dataset.attrs["numpy_dtype"] = array.dtype.str


def write_events(
    h5: h5py.File,
    event_entries: Sequence[EventEntry],
    event_auxiliary: Sequence[AuxiliaryEntry],
    compression_level: int,
) -> None:
    events_group = h5.create_group("events")
    events_group.attrs["npz_count"] = len(event_entries)

    files_group = events_group.create_group("files")

    for index, entry in enumerate(event_entries):
        file_group = files_group.create_group(f"{index:010d}")
        file_group.attrs["relative_name"] = entry.relative_name
        file_group.attrs["source_sha256"] = sha256_file(entry.path)

        arrays_group = file_group.create_group("arrays")
        with np.load(entry.path, allow_pickle=False) as npz_file:
            keys = sorted(npz_file.files)
            file_group.attrs["keys"] = json.dumps(keys, ensure_ascii=False)

            for key in keys:
                array = np.asarray(npz_file[key])
                write_event_array(
                    arrays_group,
                    key,
                    array,
                    compression_level,
                )

    auxiliary_group = events_group.create_group("auxiliary")
    write_auxiliary_files(
        auxiliary_group,
        event_auxiliary,
        compression_level,
    )


def read_stored_event_array(node: h5py.Dataset | h5py.Group) -> np.ndarray:
    storage = decode_hdf5_string(node.attrs["storage"])

    if storage == "npy_bytes":
        assert isinstance(node, h5py.Group)
        payload = node["data"][:].tobytes()
        return np.load(io.BytesIO(payload), allow_pickle=True)

    if storage == "utf8":
        assert isinstance(node, h5py.Dataset)
        value = node.asstr()[()]
        return np.asarray(value)

    if storage == "array":
        assert isinstance(node, h5py.Dataset)
        return np.asarray(node[()])

    raise ValueError(f"Unsupported event array storage mode: {storage}")


def arrays_equal(source: np.ndarray, stored: np.ndarray) -> bool:
    source = np.asarray(source)
    stored = np.asarray(stored)

    if source.shape != stored.shape:
        return False

    if source.dtype.kind in {"U", "S"}:
        return np.array_equal(source.astype(str), stored.astype(str))

    if source.dtype.kind in {"f", "c"}:
        return np.array_equal(source, stored, equal_nan=True)

    return np.array_equal(source, stored)


def verify_raw_modalities(
    h5: h5py.File,
    raw_entries: dict[str, list[RawImageEntry]],
) -> None:
    if "raw" not in h5:
        raise RuntimeError("Missing /raw group in HDF5.")

    raw_group = h5["raw"]

    for modality in sorted(raw_entries):
        entries = raw_entries[modality]
        encoded_modality = encoded_hdf5_name(modality)

        if encoded_modality not in raw_group:
            raise RuntimeError(f"Missing raw modality in HDF5: {modality}")

        modality_group = raw_group[encoded_modality]
        data_dataset = modality_group["data"]
        names_dataset = modality_group["file_names"]
        indices_dataset = modality_group["frame_indices"]
        hashes_dataset = modality_group["source_sha256"]

        if data_dataset.shape[0] != len(entries):
            raise RuntimeError(
                f"Raw modality count mismatch for {modality}: "
                f"{data_dataset.shape[0]} != {len(entries)}"
            )

        for index, entry in enumerate(entries):
            stored_name = decode_hdf5_string(names_dataset[index])
            if stored_name != entry.relative_name:
                raise RuntimeError(
                    f"Raw filename mismatch for {modality}[{index}]: "
                    f"{stored_name!r} != {entry.relative_name!r}"
                )

            stored_frame_index = int(indices_dataset[index])
            if stored_frame_index != entry.frame_index:
                raise RuntimeError(
                    f"Frame index mismatch for {entry.relative_name}: "
                    f"{stored_frame_index} != {entry.frame_index}"
                )

            source_hash = sha256_file(entry.path)
            stored_hash = decode_hdf5_string(hashes_dataset[index])
            if source_hash != stored_hash:
                raise RuntimeError(
                    f"Source checksum changed for raw file: {entry.path}"
                )

            source_image = load_image(entry.path)
            stored_image = np.asarray(data_dataset[index])

            if source_image.dtype != stored_image.dtype:
                raise RuntimeError(
                    f"Raw dtype mismatch for {entry.relative_name}: "
                    f"{source_image.dtype} != {stored_image.dtype}"
                )

            if not np.array_equal(source_image, stored_image):
                raise RuntimeError(
                    f"Raw image data mismatch: {entry.path}"
                )


def verify_auxiliary_files(
    parent_group: h5py.Group,
    entries: Sequence[AuxiliaryEntry],
    category: str,
) -> None:
    if int(parent_group.attrs.get("count", -1)) != len(entries):
        raise RuntimeError(
            f"{category} auxiliary file count mismatch."
        )

    for index, entry in enumerate(entries):
        item_group = parent_group[f"{index:08d}"]
        stored_name = decode_hdf5_string(
            item_group.attrs["relative_name"]
        )
        if stored_name != entry.relative_name:
            raise RuntimeError(
                f"{category} auxiliary filename mismatch: "
                f"{stored_name!r} != {entry.relative_name!r}"
            )

        source_payload = entry.path.read_bytes()
        stored_payload = item_group["data"][:].tobytes()

        if source_payload != stored_payload:
            raise RuntimeError(
                f"{category} auxiliary content mismatch: {entry.path}"
            )

        source_hash = hashlib.sha256(source_payload).hexdigest()
        stored_hash = decode_hdf5_string(
            item_group.attrs["source_sha256"]
        )
        if source_hash != stored_hash:
            raise RuntimeError(
                f"{category} auxiliary checksum mismatch: {entry.path}"
            )


def verify_events(
    h5: h5py.File,
    event_entries: Sequence[EventEntry],
    event_auxiliary: Sequence[AuxiliaryEntry],
) -> None:
    if "events" not in h5:
        raise RuntimeError("Missing /events group in HDF5.")

    events_group = h5["events"]
    if int(events_group.attrs["npz_count"]) != len(event_entries):
        raise RuntimeError("Event NPZ count mismatch.")

    files_group = events_group["files"]

    for index, entry in enumerate(event_entries):
        file_group = files_group[f"{index:010d}"]

        stored_name = decode_hdf5_string(
            file_group.attrs["relative_name"]
        )
        if stored_name != entry.relative_name:
            raise RuntimeError(
                f"Event filename mismatch: "
                f"{stored_name!r} != {entry.relative_name!r}"
            )

        source_hash = sha256_file(entry.path)
        stored_hash = decode_hdf5_string(
            file_group.attrs["source_sha256"]
        )
        if source_hash != stored_hash:
            raise RuntimeError(
                f"Source checksum changed for event file: {entry.path}"
            )

        arrays_group = file_group["arrays"]

        with np.load(entry.path, allow_pickle=False) as npz_file:
            source_keys = sorted(npz_file.files)
            stored_keys = json.loads(
                decode_hdf5_string(file_group.attrs["keys"])
            )

            if source_keys != stored_keys:
                raise RuntimeError(
                    f"Event key mismatch for {entry.path}: "
                    f"{source_keys} != {stored_keys}"
                )

            for key in source_keys:
                source_array = np.asarray(npz_file[key])
                encoded_key = encoded_hdf5_name(key)

                if encoded_key not in arrays_group:
                    raise RuntimeError(
                        f"Missing event key {key!r} for {entry.path}"
                    )

                node = arrays_group[encoded_key]
                stored_dtype = decode_hdf5_string(
                    node.attrs["numpy_dtype"]
                )
                if stored_dtype != source_array.dtype.str:
                    raise RuntimeError(
                        f"Event dtype metadata mismatch for "
                        f"{entry.path}:{key}: "
                        f"{stored_dtype} != {source_array.dtype.str}"
                    )

                stored_array = read_stored_event_array(node)
                if not arrays_equal(source_array, stored_array):
                    raise RuntimeError(
                        f"Event array mismatch: {entry.path}:{key}"
                    )

    verify_auxiliary_files(
        events_group["auxiliary"],
        event_auxiliary,
        "events",
    )


def verify_hdf5(
    hdf5_path: Path,
    raw_entries: dict[str, list[RawImageEntry]],
    raw_auxiliary: Sequence[AuxiliaryEntry],
    event_entries: Sequence[EventEntry],
    event_auxiliary: Sequence[AuxiliaryEntry],
) -> None:
    with h5py.File(hdf5_path, "r") as h5:
        verify_raw_modalities(h5, raw_entries)
        verify_auxiliary_files(
            h5["raw_auxiliary"],
            raw_auxiliary,
            "raw",
        )
        verify_events(h5, event_entries, event_auxiliary)


def fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def atomic_finalize(temp_path: Path, output_path: Path) -> None:
    fsync_file(temp_path)
    os.replace(temp_path, output_path)

    # Best-effort directory fsync.
    try:
        directory_fd = os.open(str(output_path.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass


def delete_source_directories(
    raw_dir: Path,
    events_dir: Path,
    keep_empty_dirs: bool,
) -> None:
    for directory in (raw_dir, events_dir):
        if directory.exists():
            shutil.rmtree(directory)

    if keep_empty_dirs:
        raw_dir.mkdir(parents=True, exist_ok=True)
        events_dir.mkdir(parents=True, exist_ok=True)


def create_hdf5(
    temp_path: Path,
    sample_path: Path,
    raw_entries: dict[str, list[RawImageEntry]],
    raw_auxiliary: Sequence[AuxiliaryEntry],
    rgba_total_frames: int,
    event_entries: Sequence[EventEntry],
    event_auxiliary: Sequence[AuxiliaryEntry],
    subsample_factor: int,
    compression_level: int,
) -> None:
    if temp_path.exists():
        temp_path.unlink()

    with h5py.File(temp_path, "w", libver="latest") as h5:
        h5.attrs["format"] = "ETAP sample HDF5"
        h5.attrs["format_version"] = 2
        h5.attrs["sample_name"] = sample_path.name
        h5.attrs["created_unix_time"] = time.time()
        h5.attrs["subsample_factor"] = subsample_factor
        h5.attrs["verification_status"] = "pending"

        write_raw_modalities(
            h5,
            raw_entries,
            compression_level,
        )

        raw_auxiliary_group = h5.create_group("raw_auxiliary")
        write_auxiliary_files(
            raw_auxiliary_group,
            raw_auxiliary,
            compression_level,
        )

        write_events(
            h5,
            event_entries,
            event_auxiliary,
            compression_level,
        )

        if rgba_total_frames > 0:
            subsample_indices = np.arange(
                0,
                rgba_total_frames,
                subsample_factor,
                dtype=np.int64,
            )
        else:
            subsample_indices = np.empty((0,), dtype=np.int64)

        h5.create_dataset(
            "subsample_indices",
            data=subsample_indices,
            **gzip_kwargs(compression_level, subsample_indices),
        )

        h5.flush()


def mark_verified(hdf5_path: Path) -> None:
    with h5py.File(hdf5_path, "r+") as h5:
        h5.attrs["verification_status"] = "passed"
        h5.attrs["verified_unix_time"] = time.time()
        h5.flush()


def process_sample(
    sample_path: Path,
    output_name: str,
    subsample_factor: int,
    compression_level: int,
    keep_source: bool,
    keep_empty_dirs: bool,
    overwrite: bool,
    keep_temp: bool,
    verbose: bool,
) -> dict[str, Any]:
    sample_name = sample_path.name

    raw_dir = sample_path / "raw"
    events_dir = sample_path / "events"

    output_path = sample_path / output_name
    temp_path = sample_path / f"{output_name}.tmp"

    raw_dir_exists = raw_dir.is_dir()
    events_dir_exists = events_dir.is_dir()

    # The HDF5 file already exists and both source directories
    # have already been removed, which means this sample was
    # successfully processed previously.
    if (
        output_path.exists()
        and not overwrite
        and not raw_dir_exists
        and not events_dir_exists
    ):
        return {
            "sample": sample_name,
            "status": "skipped-complete",
            "hdf5_size": output_path.stat().st_size,
        }

    # Skip samples that have neither an HDF5 file nor source directories.
    if (
        not output_path.exists()
        and not raw_dir_exists
        and not events_dir_exists
    ):
        return {
            "sample": sample_name,
            "status": "skipped-no-source",
        }

    # The raw and events directories must exist at the same time.
    if not raw_dir_exists or not events_dir_exists:
        missing_directories = []

        if not raw_dir_exists:
            missing_directories.append(str(raw_dir))

        if not events_dir_exists:
            missing_directories.append(str(events_dir))

        raise RuntimeError(
            f"Sample {sample_name} is incomplete. "
            f"raw/ and events/ must exist at the same time. "
            f"Missing directories: {', '.join(missing_directories)}"
        )

    original_size = (
        directory_size(raw_dir)
        + directory_size(events_dir)
    )

    # Collect the source files only after confirming that both
    # source directories exist.
    raw_entries, raw_auxiliary, rgba_total_frames = collect_raw_entries(
        raw_dir,
        subsample_factor,
    )

    event_entries, event_auxiliary = collect_event_entries(
        events_dir,
    )

    # The raw directory must contain at least one valid image file.
    # Auxiliary JSON or YAML files do not count as image data.
    if not raw_entries:
        raise RuntimeError(
            f"Sample {sample_name} contains no valid image files "
            f"under {raw_dir}"
        )

    # The events directory must contain at least one valid event file.
    # Auxiliary files do not count as event data.
    if not event_entries:
        raise RuntimeError(
            f"Sample {sample_name} contains no valid event files "
            f"under {events_dir}"
        )

    created_new_hdf5 = False

    try:
        if output_path.exists() and not overwrite:
            # Handle interrupted runs where the HDF5 file was successfully
            # generated but the source directories were not deleted.
            #
            # The source directories may only be deleted after the existing
            # HDF5 file has been fully verified against the current source data.
            verify_hdf5(
                output_path,
                raw_entries,
                raw_auxiliary,
                event_entries,
                event_auxiliary,
            )

            result_status = (
                "verified-existing-kept"
                if keep_source
                else "verified-existing-deleted"
            )

        else:
            # Remove any stale temporary file left by a previous failed run.
            if temp_path.exists():
                temp_path.unlink()

            # Step 1: Create the temporary HDF5 file.
            create_hdf5(
                temp_path=temp_path,
                sample_path=sample_path,
                raw_entries=raw_entries,
                raw_auxiliary=raw_auxiliary,
                rgba_total_frames=rgba_total_frames,
                event_entries=event_entries,
                event_auxiliary=event_auxiliary,
                subsample_factor=subsample_factor,
                compression_level=compression_level,
            )

            # Step 2: Fully verify the temporary HDF5 file.
            verify_hdf5(
                temp_path,
                raw_entries,
                raw_auxiliary,
                event_entries,
                event_auxiliary,
            )

            # Step 3: Record the successful verification state.
            mark_verified(temp_path)

            # Step 4: Atomically replace the final HDF5 file.
            #
            # The existing HDF5 file remains untouched until the new
            # temporary file has been successfully created and verified.
            atomic_finalize(
                temp_path,
                output_path,
            )

            created_new_hdf5 = True

            result_status = (
                "converted-kept"
                if keep_source
                else "converted-deleted"
            )

        # Confirm that the final HDF5 file exists.
        if not output_path.is_file():
            raise RuntimeError(
                f"Final HDF5 file was not created: {output_path}"
            )

        # Confirm that the final HDF5 file is not empty.
        if output_path.stat().st_size <= 0:
            raise RuntimeError(
                f"Final HDF5 file is empty: {output_path}"
            )

        # Delete the source directories only after all of the following:
        #
        # 1. The HDF5 file has been generated.
        # 2. The HDF5 file has passed full verification.
        # 3. The temporary file has been atomically finalized.
        # 4. The final HDF5 file exists and is not empty.
        if not keep_source:
            delete_source_directories(
                raw_dir,
                events_dir,
                keep_empty_dirs,
            )

        hdf5_size = output_path.stat().st_size

        compression_factor = (
            original_size / hdf5_size
            if hdf5_size > 0
            else float("inf")
        )

        result = {
            "sample": sample_name,
            "status": result_status,
            "original_size": original_size,
            "hdf5_size": hdf5_size,
            "compression_factor": compression_factor,
            "created_new_hdf5": created_new_hdf5,
        }

        if verbose:
            print(
                f"[{sample_name}] {result_status}: "
                f"{original_size / 1024 / 1024:.2f} MiB -> "
                f"{hdf5_size / 1024 / 1024:.2f} MiB, "
                f"ratio={compression_factor:.2f}x"
            )

        return result

    except Exception:
        # If conversion or verification fails, remove only the temporary file.
        # The final HDF5 file and both source directories are preserved.
        if temp_path.exists() and not keep_temp:
            temp_path.unlink()

        raise


def process_sample_safe(
    sample_path: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    try:
        return process_sample(sample_path=sample_path, **kwargs)
    except Exception as error:
        return {
            "sample": sample_path.name,
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }


def print_result(result: dict[str, Any], verbose: bool) -> None:
    sample = result["sample"]
    status = result["status"]

    if status == "failed":
        print(
            f"\nERROR [{sample}] {result['error_type']}: {result['error']}",
            file=sys.stderr,
        )
        return

    if verbose and "original_size" in result:
        print(
            f"\n[{sample}] {status}\n"
            f"  source size: {human_size(int(result['original_size']))}\n"
            f"  HDF5 size:   {human_size(int(result['hdf5_size']))}\n"
            f"  ratio:       {result.get('compression_factor', 0.0):.3f}x"
        )


def append_failure_log(
    log_path: Path,
    result: dict[str, Any],
) -> None:
    record = {
        "time": time.time(),
        **result,
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def process_dataset(args: argparse.Namespace) -> int:
    dataset_root = args.dataset_root.resolve()
    if not dataset_root.is_dir():
        print(
            f"ERROR: Dataset root does not exist: {dataset_root}",
            file=sys.stderr,
        )
        return 2

    if args.subsample < 1:
        print("ERROR: --subsample must be at least 1.", file=sys.stderr)
        return 2
    if args.jobs < 1:
        print("ERROR: --jobs must be at least 1.", file=sys.stderr)
        return 2

    sample_paths = discover_sample_paths(
        dataset_root=dataset_root,
        output_name=args.output_name,
        start_sample=args.start_sample,
        end_sample=args.end_sample,
    )

    if args.limit is not None:
        sample_paths = sample_paths[:max(args.limit, 0)]

    delete_source = not args.keep_source
    print(f"Dataset root: {dataset_root}")
    print(f"Samples: {len(sample_paths)}")
    print(f"Workers: {args.jobs}")
    print(f"Subsample factor: {args.subsample}")
    print(f"Gzip level: {args.compression}")
    print(f"Delete raw/ and events/ after verification: {delete_source}")

    worker = partial(
        process_sample_safe,
        output_name=args.output_name,
        subsample_factor=args.subsample,
        compression_level=args.compression,
        keep_source=args.keep_source,
        keep_empty_dirs=args.keep_empty_dirs,
        overwrite=args.overwrite,
        keep_temp=args.keep_temp,
        verbose=args.verbose,
    )

    results: list[dict[str, Any]] = []
    failure_log = dataset_root / "hdf5_conversion_failures.jsonl"

    if args.jobs == 1:
        iterator: Iterable[dict[str, Any]] = (
            worker(sample_path=sample_path)
            for sample_path in sample_paths
        )
        for result in tqdm(
            iterator,
            total=len(sample_paths),
            desc="Converting samples",
        ):
            results.append(result)
            print_result(result, args.verbose)
            if result["status"] == "failed":
                append_failure_log(failure_log, result)
    else:
        # imap preserves input result order, although workers execute concurrently.
        with multiprocessing.Pool(processes=args.jobs) as pool:
            iterator = pool.imap(worker, sample_paths)
            for result in tqdm(
                iterator,
                total=len(sample_paths),
                desc="Converting samples",
            ):
                results.append(result)
                print_result(result, args.verbose)
                if result["status"] == "failed":
                    append_failure_log(failure_log, result)

    failed = [result for result in results if result["status"] == "failed"]
    converted = [
        result for result in results
        if result["status"].startswith("converted")
    ]
    verified_existing = [
        result for result in results
        if result["status"].startswith("verified-existing")
    ]
    skipped = [
        result for result in results
        if result["status"].startswith("skipped")
    ]

    print("\nConversion summary")
    print(f"  converted:         {len(converted)}")
    print(f"  verified existing: {len(verified_existing)}")
    print(f"  skipped:           {len(skipped)}")
    print(f"  failed:            {len(failed)}")

    if failed:
        print(f"  failure log:       {failure_log}")
        print("Failed samples:")
        for result in failed:
            print(f"  {result['sample']}: {result['error']}")
        return 1

    return 0


def main() -> int:
    args = parse_args()
    return process_dataset(args)


if __name__ == "__main__":
    raise SystemExit(main())
