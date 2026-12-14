"""Per-agent state predictor for multi-intersection RetroMend (CoTV).

TL agents use 43-d observations + D binary switch actions.
CAV agents use 9-d observations + D continuous acceleration actions.
The model predicts the *current* state from a stale observation at t-D and
the actions executed in between; the policy remains frozen.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AgentStatePredictor(nn.Module):
    def __init__(self, obs_dim: int, delay: int, hidden: int = 128) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.delay = int(delay)
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim + self.delay, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.obs_dim),
        )

    def forward(self, stale: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        # Predict residual; return absolute current observation.
        delta = self.net(torch.cat([stale, actions], dim=-1))
        return stale + delta
