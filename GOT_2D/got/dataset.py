from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .normalize import normalize_training_pair


class PTVFlow2DDataset(Dataset):
    """Cache full NPZ pairs in RAM and augment sampled matches at collate time."""

    def __init__(self, root="data/PTVflow2D_Dataset_index", partition="train",
                 num_points=512, birth_death_min=0.0, birth_death_max=0.15, radius_k=18):
        if partition not in {"train", "test"}:
            raise ValueError("partition must be 'train' or 'test'")
        if not 0 <= birth_death_min <= birth_death_max < 1:
            raise ValueError("Expected 0 <= birth_death_min <= birth_death_max < 1")
        if num_points < 2:
            raise ValueError("num_points must be at least two")

        pattern = f"{partition.upper()}*.npz"
        self.paths = sorted(Path(root).glob(pattern))
        if not self.paths:
            raise FileNotFoundError(f"No {pattern} files found in {root}")
        self.cache = {}
        # Bound the number of full frame pairs cached by each DataLoader worker.
        self.cache_size = 30_000
        self.num_points = num_points
        self.birth_death_min = birth_death_min
        self.birth_death_max = birth_death_max
        self.radius_k = radius_k

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index in self.cache:
            return self.cache[index]

        with np.load(self.paths[index]) as data:
            pos1 = self._xy(data["pos1"], "pos1")
            pos2 = self._xy(data["pos2"], "pos2")
            flow = self._xy(data["flow"], "flow")
            if "index" not in data:
                raise ValueError(f"{self.paths[index]}: required ground-truth field 'index' is missing")
            ground_truth = data["index"].astype("int64")

        sample = (pos1, pos2, flow, ground_truth)
        if len(self.cache) < self.cache_size:
            self.cache[index] = sample
        return sample

    @staticmethod
    def _xy(array, label):
        array = np.asarray(array, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < 2:
            raise ValueError(f"{label} must have shape (N, >=2), got {array.shape}")
        return array[:, :2].copy()

    def _sample(self, pos1_full, pos2_full, flow_full, idx_full, drop_count):
        valid = np.where((idx_full >= 0) & (idx_full < len(pos2_full)))[0]
        if len(valid) < self.num_points:
            raise ValueError(f"Expected at least {self.num_points} matched particles, found {len(valid)}")

        pc1_ids = np.random.choice(valid, size=self.num_points, replace=False)
        pc2_ids = idx_full[pc1_ids].astype("int64")
        pos1 = pos1_full[pc1_ids, :2].copy()
        pos2 = pos2_full[pc2_ids, :2].copy()
        flow = flow_full[pc1_ids, :2].copy()
        idx = np.arange(self.num_points, dtype=np.int64)

        if drop_count > 0:
            drop = np.random.choice(self.num_points, size=drop_count, replace=False)
            idx[drop] = -1
            bounds = np.concatenate((pos1, pos2), axis=0)
            pos2[drop] = np.random.uniform(
                low=bounds.min(axis=0), high=bounds.max(axis=0), size=(drop_count, 2)
            ).astype(np.float32)

        permutation = np.random.permutation(self.num_points)
        inverse = np.empty_like(permutation)
        inverse[permutation] = np.arange(self.num_points)
        pos2 = pos2[permutation]
        matched = idx >= 0
        idx[matched] = inverse[idx[matched]]

        pos1, pos2, flow = normalize_training_pair(pos1, pos2, flow, self.radius_k)
        return pos1, pos2, flow, idx

    def collate_fn(self, batch):
        rate = np.random.uniform(self.birth_death_min, self.birth_death_max)
        drop_count = int(round(rate * self.num_points))
        drop_count = min(max(drop_count, 0), self.num_points - 1)
        samples = [self._sample(*sample, drop_count) for sample in batch]
        return tuple(torch.from_numpy(np.stack(values, axis=0)) for values in zip(*samples))
