from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .normalize import normalize_pair_knn_radius


@dataclass
class TrackingResult:
    tracks: np.ndarray
    matched_per_pair: list[int]
    filter_stats_per_pair: list[dict[str, int]]


class SequenceTracker:
    """Assign one-based IDs and carry them forward using consecutive particle matches."""

    def __init__(self, first_frame, start_frame_id=1):
        self._next_id = 1
        self._frame_id = start_frame_id
        self._records = []
        self._ids = self._new_ids(len(first_frame))
        self._record(first_frame)

    def _new_ids(self, count):
        ids = np.arange(self._next_id, self._next_id + count, dtype=np.int64)
        self._next_id += count
        return ids

    def _record(self, coordinates):
        self._records.append(np.column_stack((
            np.asarray(coordinates, dtype=np.float64),
            self._ids,
            np.full(len(self._ids), self._frame_id, dtype=np.int64),
        )))

    def advance(self, frame, matches):
        """Propagate IDs using one-to-one target row indices, with -1 for unmatched sources."""
        if len(matches) != len(self._ids):
            raise ValueError("Each particle in the preceding frame must have one match index")
        valid = (matches >= 0) & (matches < len(frame))
        ids = np.zeros(len(frame), dtype=np.int64)
        ids[matches[valid]] = self._ids[valid]
        newborn = ids == 0
        ids[newborn] = self._new_ids(int(newborn.sum()))
        self._frame_id += 1
        self._ids = ids
        self._record(frame)
        return int(valid.sum())

    def tracks(self):
        tracks = np.concatenate(self._records, axis=0)
        return tracks[np.lexsort((tracks[:, 3], tracks[:, 2]))]


def _match_pair(model, source, target, device):
    if len(source) == 0 or len(target) == 0:
        return np.full(len(source), -1, dtype=np.int64), {}
    pc1 = torch.from_numpy(np.asarray(source, dtype=np.float32)).unsqueeze(0).to(device)
    pc2 = torch.from_numpy(np.asarray(target, dtype=np.float32)).unsqueeze(0).to(device)
    normalized = normalize_pair_knn_radius(pc1, pc2, radius_k=model.radius_k)
    output = model(normalized)
    matches = output["match_indices"].masked_fill(~output["valid_mask"], -1)
    return matches[0].cpu().numpy(), output["filter_stats"]


@torch.no_grad()
def track_sequence(model, frames, start_frame_id=1):
    """Track all adjacent pairs and write only original coordinates into trajectory rows."""
    if len(frames) < 2:
        raise ValueError(f"Expected at least two frames, got {len(frames)}")

    device = next(model.parameters()).device
    tracker = SequenceTracker(frames[0], start_frame_id)
    matched_per_pair = []
    filter_stats_per_pair = []
    for source, target in zip(frames, frames[1:]):
        matches, stats = _match_pair(model, source, target, device)
        matched_per_pair.append(tracker.advance(target, matches))
        filter_stats_per_pair.append(stats)
    return TrackingResult(tracker.tracks(), matched_per_pair, filter_stats_per_pair)
