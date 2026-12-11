import numpy as np
import torch


@torch.no_grad()
def compute_batch_metrics(pc1, pc2, true_flow, gt_idx, match_indices, valid_mask):
    """Summarize displacement errors and assignment accuracy on a training batch."""
    predicted_idx = match_indices.masked_fill(~valid_mask, -1)
    predicted_pc2 = pc2.gather(1, match_indices.unsqueeze(-1).expand(-1, -1, pc2.shape[-1]))
    predicted_flow = predicted_pc2 - pc1
    predicted_flow[~valid_mask] = 0

    matched = gt_idx >= 0
    correct = predicted_idx == gt_idx
    errors = predicted_flow - true_flow
    squared_error = torch.sum(torch.pow(errors, 2.0), dim=-1)
    squared_error = torch.where(matched, squared_error, torch.zeros_like(squared_error))
    valid_count = matched.sum(dim=1).clamp(min=1).float()
    rmse = torch.sqrt(squared_error.sum(dim=1) / valid_count).mean()

    mask = matched.cpu().numpy()
    gt_np = true_flow.cpu().numpy()[mask]
    predicted_np = predicted_flow.cpu().numpy()[mask]
    absolute_error = np.linalg.norm(gt_np - predicted_np, axis=-1)
    relative_error = absolute_error / (np.linalg.norm(gt_np, axis=-1) + 1e-12)
    epe = absolute_error.mean() if absolute_error.size else np.float32(0)
    outliers = np.logical_or(absolute_error > 0.3, relative_error > 0.1)
    unmatched = ~matched

    return {
        "epe": epe,
        "rmse": np.float32(rmse.item()),
        "outlier": outliers.mean() if outliers.size else 0.0,
        "match_acc": np.float32(correct.float().mean().item()),
        "should_match_prob": np.float32(((correct & matched).sum().float() / (matched.sum().float() + 1e-12)).item()),
        "should_not_match_prob": np.float32(
            ((correct & unmatched).sum().float() / (unmatched.sum().float() + 1e-12)).item()
        ),
    }
