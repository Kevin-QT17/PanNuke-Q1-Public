"""Masked regression for sampled interval bounds in log-distance space."""

import torch
from torch.nn import functional as F


def interval_radial_loss(outputs, minimum, maximum):
    """Average interval violations over supervised rays and keep an open upper bound."""
    if outputs.shape != minimum.shape or minimum.shape != maximum.shape:
        raise ValueError("Radial output and bound shapes differ.")
    valid = torch.isfinite(minimum) & (minimum >= 0) & (maximum >= minimum)
    predicted = outputs[valid]
    low = minimum[valid].log1p()
    high = maximum[valid].log1p()
    violations = torch.maximum(F.relu(low - predicted), F.relu(predicted - high))
    return violations.sum() / max(1, predicted.numel())
