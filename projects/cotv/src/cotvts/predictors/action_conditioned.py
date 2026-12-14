"""Action conditioning blocks for GA-ACP."""
from __future__ import annotations

import torch
import torch.nn as nn


class ActionEncoder(nn.Module):
    """Encode a future action sequence [B, H, A] into [B, H, d_model]."""

    def __init__(self, n_actions: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_actions, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        return self.net(actions)


class HorizonActionQueries(nn.Module):
    """Combine learnable horizon embeddings with action embeddings."""

    def __init__(self, horizon: int, d_model: int):
        super().__init__()
        self.horizon_embed = nn.Parameter(torch.zeros(1, horizon, d_model))
        nn.init.trunc_normal_(self.horizon_embed, std=0.02)

    def forward(self, action_emb: torch.Tensor) -> torch.Tensor:
        # action_emb: [B, H, d]
        return self.horizon_embed + action_emb
