from inspect import signature
from numbers import Integral
from pathlib import Path

import torch
from torch import nn

from .ot import decode_matches, knn_indices, sinkhorn_log_dustbin


DEFAULT_MULTI_SCALE_K = (4, 16, 32)
DEFAULT_NUM_CANDIDATES = 64
DEFAULT_NB_ITER = 8
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints/best_checkpoint.params"


def disable_tf32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class GOTMatcher(nn.Module):
    """Match two 3D point clouds using geometric descriptors and dustbin transport."""

    def __init__(self, multi_scale_k=DEFAULT_MULTI_SCALE_K,
                 num_candidates=DEFAULT_NUM_CANDIDATES, nb_iter=DEFAULT_NB_ITER):
        super().__init__()
        multi_scale_k = tuple(multi_scale_k)
        if not multi_scale_k or any(not isinstance(k, Integral) or k < 1 for k in multi_scale_k):
            raise ValueError("multi_scale_k must contain positive integer neighbor counts")
        if any(not isinstance(value, Integral) or value < 1 for value in (num_candidates, nb_iter)):
            raise ValueError("num_candidates and nb_iter must be positive integers")

        from .backbone import GeoDGCNN

        self.feature_extractor = GeoDGCNN(multi_scale_k)
        self.epsilon = nn.Parameter(torch.zeros(1))
        self.bin_score = nn.Parameter(torch.tensor(1.0))
        self.num_candidates = num_candidates
        self.nb_iter = nb_iter

    @property
    def radius_k(self):
        return max(self.feature_extractor.multi_scale_k)

    def forward(self, pair):
        pc1, pc2 = pair
        if (pc1.ndim != 3 or pc2.ndim != 3 or pc1.shape[-1] != 3 or pc2.shape[-1] != 3
                or pc1.shape[0] != pc2.shape[0] or min(pc1.shape[1], pc2.shape[1]) < 2):
            raise ValueError("Expected two (B, N, 3) clouds with equal batch sizes and at least two points each")

        feature1 = self.feature_extractor(pc1).transpose(1, -1)
        feature2 = self.feature_extractor(pc2).transpose(1, -1)
        count = min(self.num_candidates, pc1.shape[1], pc2.shape[1])
        # Requesting an extra neighbor can change which tied candidates fall in the first k.
        candidates = knn_indices(pc2, pc1, min(count + 1, pc2.shape[1]))[..., :count]
        # The temperature floor limits how sharply cosine scores are scaled.
        temperature = torch.exp(self.epsilon) + 0.03
        log_transport = sinkhorn_log_dustbin(
            feature1, feature2, candidates, temperature,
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
    options = {"weights_only": True} if "weights_only" in signature(torch.load).parameters else {}
    checkpoint = torch.load(Path(path).expanduser(), map_location=map_location, **options)
    state_dict = checkpoint["state_dict"].copy()
    model.load_state_dict(state_dict, strict=True)
    return checkpoint


def load_tracking_model(checkpoint=DEFAULT_CHECKPOINT, device=None, **model_options):
    """Build an evaluation model and return it with the loaded checkpoint."""
    disable_tf32()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = GOTMatcher(**model_options).to(device)
    metadata = load_checkpoint(model, checkpoint, map_location=device)
    return model.eval(), metadata
