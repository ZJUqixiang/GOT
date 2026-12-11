import torch
import torch.nn.functional as F

CudaKNN = None
if torch.cuda.is_available():
    try:
        from knn_cuda import KNN as CudaKNN
    except (ImportError, AssertionError, OSError):
        pass


@torch.no_grad()
def knn_indices(reference, query, k):
    """Return the indices of the k nearest reference particles for each query."""
    if CudaKNN is not None and reference.is_cuda and query.is_cuda:
        with torch.cuda.device(reference.device):
            _, indices = CudaKNN(k=k, transpose_mode=True)(reference, query)
        return indices
    return torch.cdist(query, reference).topk(k=k, dim=-1, largest=False).indices


def sinkhorn_log_dustbin(features1, features2, candidates, temperature, bin_score, num_iters):
    """Compute a dustbin-augmented log transport plan of shape (B, N+1, M+1)."""
    batch, n, _ = features1.shape
    m = features2.shape[1]

    support = torch.zeros(batch, n, m, device=features1.device, dtype=torch.bool)
    support.scatter_(-1, candidates, True)
    f1 = F.normalize(features1, dim=-1)
    f2 = F.normalize(features2, dim=-1)
    similarity = torch.bmm(f1, f2.transpose(1, 2))
    negative_infinity = features1.new_tensor(float("-inf"))
    real_scores = torch.where(support, similarity / temperature, negative_infinity)

    top = torch.cat((real_scores, bin_score.expand(batch, n, 1)), dim=2)
    bottom = torch.cat((bin_score.expand(batch, 1, m), bin_score.expand(batch, 1, 1)), dim=2)
    scores = torch.cat((top, bottom), dim=1)

    norm = -features1.new_tensor(float(n + m)).log()
    log_mu = torch.cat((norm.expand(n), (features1.new_tensor(float(m)).log() + norm).unsqueeze(0)))
    log_nu = torch.cat((norm.expand(m), (features1.new_tensor(float(n)).log() + norm).unsqueeze(0)))
    log_mu = log_mu[None].expand(batch, -1)
    log_nu = log_nu[None].expand(batch, -1)

    u = torch.zeros_like(log_mu)
    v = torch.zeros_like(log_nu)
    for _ in range(num_iters):
        u = log_mu - torch.logsumexp(scores + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(scores + u.unsqueeze(2), dim=1)
    # Rescale from unit total mass to unit mass per real row and column.
    return scores + u.unsqueeze(2) + v.unsqueeze(1) - norm


@torch.no_grad()
def decode_matches(log_transport, candidates):
    """Apply dustbin masking, mutual nearest neighbors and candidate membership."""
    batch, n, _ = candidates.shape
    m = log_transport.shape[2] - 1
    log_real = log_transport[:, :n, :m]
    vanished_mask = log_transport[:, :n, m] > log_real.max(dim=-1).values
    newborn_mask = log_transport[:, n, :m] > log_real.max(dim=-2).values

    real_transport = log_real.exp()
    real_transport[vanished_mask] = 0
    real_transport[newborn_mask.unsqueeze(1).expand_as(real_transport)] = 0

    # After dustbin masking, topk(2) and topk(1) can select different first indices at ties.
    row_best = real_transport.topk(k=min(2, m), dim=-1).indices[..., 0]
    col_best = real_transport.topk(k=min(2, n), dim=-2).indices[:, 0, :]
    rows = torch.arange(n, device=log_transport.device).unsqueeze(0)
    mutual_mask = rows == col_best.gather(1, row_best)
    is_candidate = (candidates == row_best.unsqueeze(-1)).any(dim=-1)
    valid_mask = mutual_mask & is_candidate

    after_mnn = int(mutual_mask.sum().item())
    vanished = int(vanished_mask.sum().item())
    stats = {
        "dustbin_filtered": vanished,
        "mnn_filtered": batch * n - vanished - after_mnn,
        "candidate_filtered": after_mnn - int(valid_mask.sum().item()),
    }
    return row_best, valid_mask, stats
