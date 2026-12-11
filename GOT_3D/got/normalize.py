import numpy as np
import torch
from scipy.spatial import cKDTree

from .model import DEFAULT_MULTI_SCALE_K


def _knn_radius_median_np(pos, radius_k):
    """Return the median distance to the k-th other point, using all available neighbors
    when fewer than k exist. Return 1.0 for an empty or singleton cloud.
    """
    n_points = pos.shape[0]
    if n_points <= 1:
        return 1.0
    k_query = min(int(radius_k) + 1, n_points)
    tree = cKDTree(pos)
    dd, _ = tree.query(pos, k=k_query)
    if dd.ndim == 1:
        kth = dd
    else:
        kth = dd[:, -1]
    return float(np.median(kth))


def normalize_training_pair(pos1, pos2, flow, radius_k=max(DEFAULT_MULTI_SCALE_K)):
    """Center both frames on the source mean. Scale coordinates and flow by the inverse
    median source KNN radius when it exceeds 1e-8.
    """
    pos1_center = np.mean(pos1, 0)
    pos1 = pos1 - pos1_center
    pos2 = pos2 - pos1_center

    frame_radius = _knn_radius_median_np(pos1, radius_k)
    if frame_radius > 1e-8:
        scale = 1.0 / frame_radius
        pos1 = pos1 * scale
        pos2 = pos2 * scale
        flow = flow * scale

    return pos1.astype('float32'), pos2.astype('float32'), flow.astype('float32')


def normalize_pair_knn_radius(
    pc1: torch.Tensor,
    pc2: torch.Tensor,
    radius_k: int = max(DEFAULT_MULTI_SCALE_K),
):
    """Center both frames at the first-frame mean and scale by its median KNN radius."""
    pos1_center = pc1.mean(dim=1, keepdim=True)
    pc1_centered = pc1 - pos1_center
    pc2_centered = pc2 - pos1_center

    n_points = pc1_centered.shape[1]
    k_query = min(int(radius_k) + 1, n_points)
    dists = torch.cdist(pc1_centered, pc1_centered)
    kth = torch.topk(dists, k=k_query, dim=-1, largest=False).values[..., -1]
    frame_radius = kth.median(dim=-1).values

    scale = (1.0 / frame_radius.clamp(min=1e-8)).to(torch.float32)
    return pc1_centered * scale.view(-1, 1, 1), pc2_centered * scale.view(-1, 1, 1)
