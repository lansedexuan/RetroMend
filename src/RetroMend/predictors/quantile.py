"""Quantile utilities for probabilistic forecasting."""
from __future__ import annotations

from typing import Sequence

import torch


DEFAULT_QUANTILES = (0.1, 0.5, 0.9)


def pinball_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> torch.Tensor:
    """Pinball (quantile) loss.

    pred   : [B, H, C, Q]
    target : [B, H, C]
    """
    q = torch.as_tensor(quantiles, device=pred.device, dtype=pred.dtype)
    q = q.view(1, 1, 1, -1)
    err = target.unsqueeze(-1) - pred
    loss = torch.maximum(q * err, (q - 1.0) * err)
    return loss.mean()


def sort_quantiles(pred: torch.Tensor) -> torch.Tensor:
    """Enforce non-crossing quantiles by sorting along the last dim."""
    return torch.sort(pred, dim=-1).values


def median_index(quantiles: Sequence[float] = DEFAULT_QUANTILES) -> int:
    """Index of the 0.5 quantile (falls back to the middle element)."""
    for i, q in enumerate(quantiles):
        if abs(float(q) - 0.5) < 1e-9:
            return i
    return len(quantiles) // 2
