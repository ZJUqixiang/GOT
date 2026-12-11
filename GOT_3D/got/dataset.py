from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import DEFAULT_MULTI_SCALE_K
from .normalize import normalize_training_pair


def _take_xyz(array, name):
    array = np.asarray(array, dtype='float32')
    if array.ndim != 2 or array.shape[1] < 3:
        raise ValueError(f"{name} must have shape [N, >=3], got {array.shape}")
    return array[:, 0:3].copy()


def _load_3d_pair_npz(fn):
    with np.load(fn) as data:
        pos1 = _take_xyz(data['pos1'], 'pos1')
        pos2 = _take_xyz(data['pos2'], 'pos2')
        flow = _take_xyz(data['flow'], 'flow')
        if 'index' not in data:
            raise ValueError(
                f"{fn}: missing 'index' field in npz. "
                "Only npz files with explicit gt index are supported."
            )
        idx = data['index'].astype('int64')
    return pos1, pos2, flow, idx


class FluidFlow3DDataset(Dataset):
    """3D random birth/death augmentation for dustbin OT training."""
    def __init__(self, num_points=2048, root='data/FluidFlow3D_norm_idx',
                 partition='train',
                 birth_death_min=0.0, birth_death_max=0.15,
                 radius_k=max(DEFAULT_MULTI_SCALE_K)):
        self.num_points = num_points
        self.birth_death_min = birth_death_min
        self.birth_death_max = birth_death_max
        self.radius_k = radius_k

        if self.birth_death_min < 0 or self.birth_death_max < 0:
            raise ValueError("birth/death rates must be non-negative")
        if self.birth_death_min > self.birth_death_max:
            raise ValueError("birth_death_min must be <= birth_death_max")
        if self.birth_death_max >= 1:
            raise ValueError("birth_death_max must be < 1.0")

        if partition not in ("train", "test"):
            raise ValueError(f"Expected train or test partition, got {partition!r}")
        pattern = "TRAIN*.npz" if partition == "train" else "TEST*.npz"
        self.paths = sorted(Path(root).glob(pattern))
        if not self.paths:
            raise FileNotFoundError(f"No {pattern} files found in {root}")
        self.cache = {}
        # Persistent DataLoader workers each retain their own bounded cache.
        self.cache_size = 30_000

    def __getitem__(self, index):
        if index in self.cache:
            pos1, pos2, flow, idx = self.cache[index]
        else:
            pos1, pos2, flow, idx = _load_3d_pair_npz(
                self.paths[index])
            if len(self.cache) < self.cache_size:
                self.cache[index] = (pos1, pos2, flow, idx)
        return pos1, pos2, flow, idx

    def __len__(self):
        return len(self.paths)

    def _sample(self, pos1_full, pos2_full, flow_full, idx_full,
                         drop_count):
        valid_pc1 = np.where((idx_full >= 0) & (idx_full < pos2_full.shape[0]))[0]
        if valid_pc1.shape[0] < self.num_points:
            raise ValueError(
                "Random birth/death augmentation requires at least {} valid "
                "matched particles, got {}".format(self.num_points, valid_pc1.shape[0])
            )

        pc1_ids = np.random.choice(valid_pc1, size=self.num_points, replace=False)
        pc2_ids = idx_full[pc1_ids].astype('int64')

        pos1 = pos1_full[pc1_ids, 0:3].copy()
        pos2 = pos2_full[pc2_ids, 0:3].copy()
        flow = flow_full[pc1_ids, 0:3].copy()
        idx = np.arange(self.num_points, dtype='int64')

        if drop_count > 0:
            drop_pc1 = np.random.choice(self.num_points, size=drop_count, replace=False)
            idx[drop_pc1] = -1

            pc_ref = np.concatenate((pos1, pos2), axis=0)
            pc_min = pc_ref.min(axis=0)
            pc_max = pc_ref.max(axis=0)
            new_pc = np.random.uniform(
                low=pc_min, high=pc_max, size=(drop_count, 3)).astype('float32')
            pos2[drop_pc1] = new_pc

        pc2_perm = np.random.permutation(self.num_points)
        inv_perm = np.empty_like(pc2_perm)
        inv_perm[pc2_perm] = np.arange(self.num_points)
        pos2 = pos2[pc2_perm]
        matched = idx >= 0
        idx[matched] = inv_perm[idx[matched]]

        pos1, pos2, flow = normalize_training_pair(
            pos1, pos2, flow, radius_k=self.radius_k)

        return pos1, pos2, flow, idx

    def collate_fn(self, batch):
        birth_death_rate = np.random.uniform(
            self.birth_death_min, self.birth_death_max)
        drop_count = int(round(birth_death_rate * self.num_points))
        drop_count = min(max(drop_count, 0), self.num_points - 1)

        samples = [self._sample(*sample, drop_count) for sample in batch]
        return tuple(torch.from_numpy(np.stack(values, axis=0)) for values in zip(*samples))
