import torch


def dustbin_nll_loss(log_T, gt_idx):
    """Average the negative log transport scores for matched and unmatched particles.

    With log_T of shape (B, N+1, M+1), each source uses its target index
    from gt_idx or the last column for an out-of-range index (usually -1).
    Each target with no incoming match uses the last row.
    """
    B = log_T.shape[0]
    N = log_T.shape[1] - 1
    M = log_T.shape[2] - 1

    gt_idx = gt_idx.to(device=log_T.device, dtype=torch.long)

    # Cap the loss for targets with zero or near-zero transport mass.
    log_T = log_T.clamp(min=-20.0)

    matched_mask = (gt_idx >= 0) & (gt_idx < M)
    gt_safe = gt_idx.clone()
    gt_safe[~matched_mask] = 0
    log_p_match = log_T[:, :N, :M].gather(2, gt_safe.unsqueeze(-1)).squeeze(-1)
    loss_match = -torch.where(matched_mask, log_p_match, torch.zeros_like(log_p_match)).sum()

    disappear_mask = ~matched_mask
    log_p_dustcol = log_T[:, :N, M]
    loss_disappear = -torch.where(disappear_mask, log_p_dustcol, torch.zeros_like(log_p_dustcol)).sum()

    safe_idx = torch.where(matched_mask, gt_idx, torch.zeros_like(gt_idx))
    occupied_count = torch.zeros(B, M, dtype=torch.long, device=log_T.device)
    occupied_count.scatter_add_(1, safe_idx, matched_mask.long())
    new_mask = occupied_count == 0
    log_p_dustrow = log_T[:, N, :M]
    loss_new = -torch.where(new_mask, log_p_dustrow, torch.zeros_like(log_p_dustrow)).sum()

    total_count = matched_mask.float().sum() + disappear_mask.float().sum() + new_mask.float().sum()
    total_count = total_count.clamp(min=1.0)

    return (loss_match + loss_disappear + loss_new) / total_count
