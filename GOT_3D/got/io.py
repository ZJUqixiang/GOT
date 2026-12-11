from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.io import loadmat, savemat


CENTER_KEYS = ("centres", "centre", "center", "centers")


def _take_xyz(array: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(array, dtype=np.float64)
    if points.shape == (0, 0):
        return np.empty((0, 3), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"{name} must have shape (N, >=3), got {points.shape}")
    points = points[:, :3]
    return points[np.isfinite(points).all(axis=1)]


def _flatten_center_cell(center_data: np.ndarray) -> List[np.ndarray]:
    if center_data.dtype != object:
        if center_data.ndim == 3 and center_data.shape[0] >= 2 and center_data.shape[2] >= 3:
            cells = [center_data[i] for i in range(center_data.shape[0])]
        else:
            raise ValueError(
                f"Unsupported center data format: dtype={center_data.dtype}, "
                f"shape={center_data.shape}"
            )
    elif center_data.ndim == 2 and center_data.shape[0] == 1:
        cells = list(center_data[0])
    elif center_data.ndim == 2 and center_data.shape[1] == 1:
        cells = list(center_data[:, 0])
    else:
        cells = list(center_data.reshape(-1))

    return [_take_xyz(frame, f"Center frame {index}") for index, frame in enumerate(cells)]


def load_frame_mat(mat_path: Path) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    mat = loadmat(str(mat_path))
    center_key = next((key for key in CENTER_KEYS if key in mat), None)
    if center_key is None:
        available = [key for key in mat.keys() if not key.startswith("__")]
        raise KeyError(
            f"No center key found in {mat_path}. Expected one of {CENTER_KEYS}, got {available}"
        )

    frames = _flatten_center_cell(mat[center_key])
    if len(frames) < 2:
        raise ValueError(f"{mat_path} has {len(frames)} frame(s); expected at least two")
    if "tracks" not in mat:
        return frames, None
    gt_tracks = np.asarray(mat["tracks"], dtype=np.float64)
    if gt_tracks.size == 0:
        return frames, None
    if gt_tracks.ndim != 2 or gt_tracks.shape[1] < 5:
        raise ValueError(
            f"Invalid tracks shape in {mat_path}: {gt_tracks.shape}, expected (N, >=5)"
        )
    return frames, gt_tracks[:, :5]


def save_prediction_mat(path, frames, tracks):
    """Save frames in the centres cell array and track rows in the numeric tracks matrix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    centres = np.empty((1, len(frames)), dtype=object)
    for index, frame in enumerate(frames):
        centres[0, index] = np.asarray(frame, dtype=np.float64)
    savemat(str(path), {"centres": centres, "tracks": np.asarray(tracks, dtype=np.float64)})
