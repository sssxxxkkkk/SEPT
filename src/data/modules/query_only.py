from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils import EtapData


class QueryOnlyDataModule:
    """Load one unlabeled sequence for query-driven offline inference."""

    def __init__(self, data_path, dataset_name="query_only"):
        self.data_path = Path(data_path)
        self.dataset_name = dataset_name

    def prepare_data(self):
        if not self.data_path.is_file():
            raise FileNotFoundError(f"Query-only HDF5 sample not found: {self.data_path}")
        self.test_dataset = QueryOnlyDataset(self.data_path)


class QueryOnlyDataset(Dataset):
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        with h5py.File(self.data_path, "r") as sample:
            required = {"representations", "timestamps", "query_points"}
            missing = required.difference(sample.keys())
            if missing:
                raise ValueError(f"Missing query-only datasets: {sorted(missing)}")
            shape = sample["representations"].shape
            if len(shape) != 4 or shape[1] != 10:
                raise ValueError(f"Expected representations [T,10,H,W], got {shape}")
            if len(sample["timestamps"]) != shape[0]:
                raise ValueError("Timestamp count does not match event representation count")
            queries = sample["query_points"][:]
            if queries.ndim != 2 or queries.shape[1] != 3 or not len(queries):
                raise ValueError("query_points must be a non-empty [N,3] array of [frame,x,y]")
            if np.any(queries[:, 0] < 0) or np.any(queries[:, 0] >= shape[0]):
                raise ValueError("A query frame index falls outside the sequence")
            self.has_rgb = "rgb" in sample
            if self.has_rgb and sample["rgb"].shape != (shape[0], shape[2], shape[3], 3):
                raise ValueError("RGB image dimensions do not match event representations")

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        with h5py.File(self.data_path, "r") as sample:
            voxels = torch.from_numpy(sample["representations"][:].astype(np.float32, copy=False))
            timestamps = torch.from_numpy(sample["timestamps"][:].astype(np.float64, copy=False))
            queries = torch.from_numpy(sample["query_points"][:].astype(np.float32, copy=False))
            rgbs = None
            if self.has_rgb:
                rgb = sample["rgb"][:]
                rgbs = torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))).float()
        return EtapData(
            voxels=voxels,
            rgbs=rgbs,
            trajectory=None,
            visibility=None,
            query_points=queries,
            timestamps=timestamps,
            seq_name=self.data_path.stem,
            dataset_name="query_only",
        )
