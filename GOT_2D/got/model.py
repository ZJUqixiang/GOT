import inspect
from pathlib import Path

import torch
from torch import nn

from .backbone import GeoDGCNN
from .ot import decode_matches, knn_indices, sinkhorn_log_dustbin


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints/best_checkpoint.params"
DEFAULT_MULTI_SCALE_K = (3, 9, 18)
DEFAULT_NUM_CANDIDATES = 36
DEFAULT_NB_ITER = 8


class GOTMatcher(nn.Module):
    """Match two batches of normalized 2D particle clouds with graph optimal transport."""

    def __init__(self, multi_scale_k=DEFAULT_MULTI_SCALE_K,
                 num_candidates=DEFAULT_NUM_CANDIDATES, nb_iter=DEFAULT_NB_ITER):
        super().__init__()
        multi_scale_k = tuple(multi_scale_k)
        if not multi_scale_k or min(multi_scale_k) < 1:
            raise ValueError("multi_scale_k must include at least one positive neighbor count")
        if num_candidates < 1 or nb_iter < 1:
            raise ValueError("num_candidates and nb_iter must be positive")

        self.feature_extractor = GeoDGCNN(multi_scale_k)
        self.radius_k = max(multi_scale_k)
        self.epsilon = nn.Parameter(torch.zeros(1))
        self.bin_score = nn.Parameter(torch.tensor(1.0))
        self.num_candidates = num_candidates
        self.nb_iter = nb_iter

    def forward(self, points):
        pc1, pc2 = points
        if (pc1.ndim != 3 or pc2.ndim != 3 or pc1.shape[-1] != 2 or pc2.shape[-1] != 2
                or pc1.shape[0] != pc2.shape[0] or min(pc1.shape[1], pc2.shape[1]) < 1):
            raise ValueError("Expected nonempty point clouds of shape (B, N, 2) and (B, M, 2)")

        features1 = self.feature_extractor(pc1).transpose(1, -1)
        features2 = self.feature_extractor(pc2).transpose(1, -1)
        n, m = pc1.shape[1], pc2.shape[1]
        k = min(self.num_candidates, n, m)
        # Query k+1 before slicing, since ties may differ when querying only k.
        candidates = knn_indices(pc2, pc1, min(k + 1, m))[..., :k]
        # The temperature floor limits how sharply descriptor similarities are scaled.
        log_transport = sinkhorn_log_dustbin(
            features1, features2, candidates, torch.exp(self.epsilon) + 0.03,
            self.bin_score, self.nb_iter,
        )
        indices, valid, stats = decode_matches(log_transport, candidates)
        return {
            "match_indices": indices,
            "valid_mask": valid,
            "transport_cross": log_transport,
            "filter_stats": stats,
        }


def load_checkpoint(model, path, map_location="cpu"):
    """Load the model state strictly and return the full checkpoint dictionary."""
    load_options = {}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_options["weights_only"] = True
    checkpoint = torch.load(str(path), map_location=map_location, **load_options)
    state_dict = dict(checkpoint["state_dict"])
    model.load_state_dict(state_dict, strict=True)
    return checkpoint


def disable_tf32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_tracking_model(checkpoint=DEFAULT_CHECKPOINT, device=None,
                        multi_scale_k=DEFAULT_MULTI_SCALE_K,
                        num_candidates=DEFAULT_NUM_CANDIDATES, nb_iter=DEFAULT_NB_ITER):
    """Return the model in evaluation mode together with the full checkpoint dictionary."""
    disable_tf32()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = GOTMatcher(multi_scale_k, num_candidates, nb_iter)
    checkpoint = load_checkpoint(model, checkpoint)
    model.to(device).eval()
    return model, checkpoint
