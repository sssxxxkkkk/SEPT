import os

import h5py
import numpy as np

def is_valid_representation_h5(h5_path):
    """
    Check whether an output HDF5 file exists and contains a valid
    representations dataset.
    """
    if not os.path.isfile(h5_path):
        return False

    try:
        with h5py.File(h5_path, "r") as h5_file:
            if "representations" not in h5_file:
                return False

            dataset = h5_file["representations"]

            if not isinstance(dataset, h5py.Dataset):
                return False

            if dataset.ndim == 0 or dataset.shape[0] == 0:
                return False

        return True

    except (OSError, RuntimeError):
        return False


def event_chunk_sort_key(name):
    """
    Sort event chunk names numerically.

    Supports:
        0000000001.npz
        0000000001
    """
    basename = os.path.basename(name)
    stem = os.path.splitext(basename)[0]

    try:
        return 0, int(stem)
    except ValueError:
        return 1, stem


def validate_event_arrays(x, y, t, p, source_name):
    """Validate x/y/t/p event arrays."""
    arrays = {
        "x": np.asarray(x),
        "y": np.asarray(y),
        "t": np.asarray(t),
        "p": np.asarray(p),
    }

    for key, array in arrays.items():
        if array.ndim != 1:
            raise RuntimeError(
                f"Event array '{key}' in {source_name} must be 1D, "
                f"but got shape {array.shape}"
            )

    lengths = {
        key: len(array)
        for key, array in arrays.items()
    }

    if len(set(lengths.values())) != 1:
        raise RuntimeError(
            f"Inconsistent event array lengths in {source_name}: "
            f"{lengths}"
        )

    return arrays


def build_event_array(x, y, t, p, source_name):
    """
    Create the event array using the original column order:

        [y, x, t, p]
    """
    arrays = validate_event_arrays(
        x=x,
        y=y,
        t=t,
        p=p,
        source_name=source_name,
    )

    return np.stack(
        [
            arrays["y"],
            arrays["x"],
            arrays["t"],
            arrays["p"],
        ],
        axis=1,
    )


def load_events_from_npz_directory(event_root):
    """
    Load events from the original events/*.npz directory.

    This is the preferred event source.
    """
    event_paths = sorted(
        [
            file_name
            for file_name in os.listdir(event_root)
            if file_name.lower().endswith(".npz")
            and os.path.isfile(os.path.join(event_root, file_name))
        ],
        key=event_chunk_sort_key,
    )

    if not event_paths:
        raise RuntimeError(
            f"The events directory exists, but no NPZ event chunks "
            f"were found: {event_root}"
        )

    events = []

    for event_name in event_paths:
        full_event_path = os.path.join(event_root, event_name)

        try:
            with np.load(full_event_path, allow_pickle=False) as event_chunk:
                missing_keys = [
                    key
                    for key in ("x", "y", "t", "p")
                    if key not in event_chunk
                ]

                if missing_keys:
                    raise RuntimeError(
                        f"Missing event arrays: {missing_keys}"
                    )

                event_array = build_event_array(
                    x=event_chunk["x"],
                    y=event_chunk["y"],
                    t=event_chunk["t"],
                    p=event_chunk["p"],
                    source_name=full_event_path,
                )

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load event chunk: {full_event_path}. "
                f"Reason: {exc}"
            ) from exc

        events.append(event_array)

    return events, {
        "source_type": "npz",
        "source_path": event_root,
        "chunk_names": event_paths,
    }


def get_h5_event_array_group(chunk_group, chunk_name, h5_path):
    """
    Support both structures:

        events/files/<chunk>/arrays/{x,y,t,p}

    and:

        events/files/<chunk>/{x,y,t,p}
    """
    if "arrays" in chunk_group:
        arrays_group = chunk_group["arrays"]

        if not isinstance(arrays_group, h5py.Group):
            raise RuntimeError(
                f"'arrays' is not a group in event chunk "
                f"{chunk_name}: {h5_path}"
            )

        return arrays_group

    return chunk_group


def load_events_from_data_hdf5(data_h5_path):
    """Load event chunks from data.hdf5."""
    events = []

    try:
        with h5py.File(data_h5_path, "r") as h5_file:
            group_path = "events/files"

            if group_path not in h5_file:
                raise RuntimeError(
                    f"Event group '/{group_path}' does not exist "
                    f"in {data_h5_path}"
                )

            event_files_group = h5_file[group_path]

            chunk_names = sorted(
                [
                    name
                    for name in event_files_group.keys()
                    if isinstance(event_files_group[name], h5py.Group)
                ],
                key=event_chunk_sort_key,
            )

            if not chunk_names:
                raise RuntimeError(
                    f"No event chunks found in "
                    f"{data_h5_path}:/{group_path}"
                )

            for chunk_name in chunk_names:
                try:
                    chunk_group = event_files_group[chunk_name]

                    arrays_group = get_h5_event_array_group(
                        chunk_group=chunk_group,
                        chunk_name=chunk_name,
                        h5_path=data_h5_path,
                    )

                    missing_keys = [
                        key
                        for key in ("x", "y", "t", "p")
                        if key not in arrays_group
                    ]

                    if missing_keys:
                        raise RuntimeError(
                            f"Missing event arrays: {missing_keys}"
                        )

                    event_array = build_event_array(
                        x=arrays_group["x"][...],
                        y=arrays_group["y"][...],
                        t=arrays_group["t"][...],
                        p=arrays_group["p"][...],
                        source_name=(
                            f"{data_h5_path}:/events/files/"
                            f"{chunk_name}"
                        ),
                    )

                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to load HDF5 event chunk "
                        f"{chunk_name} from {data_h5_path}. "
                        f"Reason: {exc}"
                    ) from exc

                events.append(event_array)

    except OSError as exc:
        raise RuntimeError(
            f"Failed to open HDF5 file: {data_h5_path}. "
            f"Reason: {exc}"
        ) from exc

    return events, {
        "source_type": "hdf5",
        "source_path": data_h5_path,
        "chunk_names": chunk_names,
    }


def load_events_with_fallback(example_root):
    """
    Event source priority:

    1. events/*.npz
    2. data.hdf5, only when events/ does not exist
    """
    event_root = os.path.join(example_root, "events")
    data_h5_path = os.path.join(example_root, "data.hdf5")

    if os.path.isdir(event_root):
        return load_events_from_npz_directory(event_root)

    if os.path.isfile(data_h5_path):
        return load_events_from_data_hdf5(data_h5_path)

    raise RuntimeError(
        f"No event source found in {example_root}. "
        f"Expected either directory '{event_root}' "
        f"or file '{data_h5_path}'."
    )
