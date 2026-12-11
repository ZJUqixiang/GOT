import numpy as np
import torch
from scipy.spatial import cKDTree


def normalize_pair_knn_radius(pc1, pc2, radius_k=18):
    """Normalize inference tensors by the source centroid and median KNN radius."""
    center = pc1.mean(dim=1, keepdim=True)
    pc1_centered = pc1 - center
    pc2_centered = pc2 - center
    k = min(int(radius_k) + 1, pc1_centered.shape[1])
    distances = torch.cdist(pc1_centered, pc1_centered)
    kth = torch.topk(distances, k=k, dim=-1, largest=False).values[..., -1]
    radius = kth.median(dim=-1).values
    scale = (1.0 / radius.clamp(min=1e-8)).to(torch.float32).view(-1, 1, 1)
    return pc1_centered * scale, pc2_centered * scale


def normalize_training_pair(pos1, pos2, flow, radius_k=18):
    """Center both frames on the source mean. Scale coordinates and flow by the inverse
    median source KNN radius when it exceeds 1e-8.
    """
    center = np.mean(pos1, axis=0)
    pos1 = pos1 - center
    pos2 = pos2 - center
    if len(pos1) > 1:
        k = min(int(radius_k) + 1, len(pos1))
        distances, _ = cKDTree(pos1).query(pos1, k=k)
        kth = distances if distances.ndim == 1 else distances[:, -1]
        radius = float(np.median(kth))
        if radius > 1e-8:
            scale = 1.0 / radius
            pos1 = pos1 * scale
            pos2 = pos2 * scale
            flow = flow * scale

    return pos1.astype("float32"), pos2.astype("float32"), flow.astype("float32")
