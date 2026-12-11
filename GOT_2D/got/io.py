from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.io import loadmat, savemat


CENTER_KEYS = ("centres", "centre", "center", "centers")


def _take_xy(array: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(array, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(f"{name} must have shape (N, >=2), got {points.shape}")
    points = points[:, :2]
    finite_mask = np.isfinite(points).all(axis=1)
    return points[finite_mask]


def _flatten_center_cell(center_data: np.ndarray) -> List[np.ndarray]:
    if center_data.dtype != object:
        if center_data.ndim == 3 and center_data.shape[2] >= 2:
            cells = [center_data[index] for index in range(center_data.shape[0])]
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

    frames = []
    for index, frame in enumerate(cells):
        frames.append(_take_xy(frame, f"center frame {index}"))
    return frames


def _load_gt_tracks(mat: dict, mat_path: Path) -> Optional[np.ndarray]:
    if "tracks" not in mat:
        return None
    tracks = np.asarray(mat["tracks"], dtype=np.float64)
    if tracks.size == 0 or tracks.shape[0] == 0:
        return None
    if tracks.ndim != 2 or tracks.shape[1] < 4:
        raise ValueError(
            f"Invalid tracks shape in {mat_path}: {tracks.shape}, expected (N, >=4)"
        )
    return tracks[:, :4]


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
    gt_tracks = _load_gt_tracks(mat, mat_path)
    return frames, gt_tracks


def save_prediction_mat(path: Path | str, frames: List[np.ndarray], tracks: np.ndarray) -> None:
    """Save frames in the centres cell array and track rows in the numeric tracks matrix."""
    path = Path(path)
    centres = np.empty((1, len(frames)), dtype=object)
    for index, frame in enumerate(frames):
        centres[0, index] = np.asarray(frame, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(path), {"centres": centres, "tracks": np.asarray(tracks, dtype=np.float64)})
