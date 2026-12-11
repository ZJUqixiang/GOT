import warnings

import torch
import torch.nn.functional as F

CudaKNN = None
if torch.cuda.is_available():
    try:
        from knn_cuda import KNN as CudaKNN
    except (ImportError, AssertionError, OSError):
        pass


def sinkhorn_log_dustbin(feature1, feature2, candidate, temperature, bin_score, num_iters):
    """Balance cosine scores on KNN support with a learnable dustbin row and column."""
    B, N, _ = feature1.shape
    M = feature2.shape[1]
    device = feature1.device
    dtype = feature1.dtype

    support_bool = torch.zeros(B, N, M, device=device, dtype=torch.bool)
    support_bool.scatter_(-1, candidate, True)

    f1 = F.normalize(feature1, dim=-1)
    f2 = F.normalize(feature2, dim=-1)
    S = torch.bmm(f1, f2.transpose(1, 2))

    scores_scaled = S / temperature
    neginf = torch.tensor(float('-inf'), device=device, dtype=dtype)
    real_block = torch.where(support_bool, scores_scaled, neginf)

    Z_top = torch.cat([real_block, bin_score.expand(B, N, 1)], dim=2)
    Z_bot = torch.cat([bin_score.expand(B, 1, M), bin_score.expand(B, 1, 1)], dim=2)
    Z = torch.cat([Z_top, Z_bot], dim=1)

    norm = -torch.tensor(float(N + M), device=device, dtype=dtype).log()
    log_mu = torch.cat([
        norm.expand(N),
        (torch.tensor(float(M), device=device, dtype=dtype).log() + norm).unsqueeze(0)
    ])
    log_nu = torch.cat([
        norm.expand(M),
        (torch.tensor(float(N), device=device, dtype=dtype).log() + norm).unsqueeze(0)
    ])
    log_mu = log_mu[None].expand(B, -1)
    log_nu = log_nu[None].expand(B, -1)

    u = torch.zeros_like(log_mu)
    v = torch.zeros_like(log_nu)

    for _ in range(num_iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)

    log_T = Z + u.unsqueeze(2) + v.unsqueeze(1)
    # Undo unit-mass normalization to recover unit real-point marginals.
    log_T = log_T - norm

    return log_T


def knn_indices(reference, query, k):
    """Return the k nearest reference indices per query, falling back to torch.cdist
    when CUDA KNN is unavailable or raises a runtime error.
    """
    if CudaKNN is not None and reference.is_cuda:
        try:
            with torch.cuda.device(reference.device):
                knn = CudaKNN(k=k, transpose_mode=True)
                _, indices = knn(reference.contiguous(), query.contiguous())
            return indices
        except RuntimeError as exc:
            reason = " ".join(str(exc).splitlines())
            warnings.warn(
                f"knn_cuda failed on {reference.device} ({reason}). Falling back to torch.cdist.",
                RuntimeWarning, stacklevel=2,
            )
    distances = torch.cdist(query, reference)
    return distances.topk(k, dim=-1, largest=False).indices


def _best_indices(scores, dim):
    # With tied scores, topk(2) can return a different first index than topk(1).
    return scores.topk(min(2, scores.size(dim)), dim=dim).indices.select(dim, 0)


@torch.no_grad()
def decode_matches(log_transport, candidates):
    """Gate the real block with both dustbins, then check MNN and KNN support."""
    batch_size, num_points, _ = candidates.shape
    real = log_transport[:, :-1, :-1]
    vanished = log_transport[:, :-1, -1] > real.max(dim=-1).values
    newborn = log_transport[:, -1, :-1] > real.max(dim=-2).values

    scores = real.exp()
    scores[vanished] = 0
    scores[newborn.unsqueeze(1).expand_as(scores)] = 0
    row_choice = _best_indices(scores, -1)
    column_choice = _best_indices(scores, -2)
    source_index = torch.arange(num_points, device=scores.device).unsqueeze(0)
    mutual = source_index == column_choice.gather(1, row_choice)
    supported = (candidates == row_choice.unsqueeze(-1)).any(dim=-1)
    valid = mutual & supported
    n_vanished = int(vanished.sum().item())
    n_mutual = int(mutual.sum().item())
    stats = {
        "dustbin_filtered": n_vanished,
        "mnn_filtered": batch_size * num_points - n_vanished - n_mutual,
        "candidate_filtered": n_mutual - int(valid.sum().item()),
    }
    return row_choice, valid, stats
