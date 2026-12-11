import numpy as np
import torch


def flow_metrics(estimated_flow, target_flow, matched):
    """Return endpoint error, RMSE and outlier fraction over matched targets."""
    true = target_flow[matched].cpu().numpy()
    predicted = estimated_flow[matched].cpu().numpy()
    errors = np.linalg.norm(true - predicted, axis=-1)
    relative = errors / (np.linalg.norm(true, axis=-1) + 1e-12)
    outliers = np.logical_or(errors > 0.3, relative > 0.1).astype(float)

    squared = torch.sum(torch.pow(estimated_flow - target_flow, 2.0), dim=-1)
    squared = torch.where(matched, squared, torch.zeros_like(squared))
    counts = matched.sum(dim=1).clamp(min=1).float()
    rmse = torch.sqrt(squared.sum(dim=1) / counts).mean().item()
    return errors.mean(), rmse, outliers.mean()


def match_accuracy(predicted, target):
    """Return overall, link, and no-link accuracy for zero-based target indices."""
    correct = predicted == target
    matched = target != -1
    unmatched = ~matched
    link_correct = (correct & matched).sum().float()
    no_link_correct = (correct & unmatched).sum().float()
    return (
        correct.float().mean(),
        link_correct / (matched.sum().float() + 1e-12),
        no_link_correct / (unmatched.sum().float() + 1e-12),
    )
