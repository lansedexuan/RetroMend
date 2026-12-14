"""GAT feature extractor for the single-intersection TG-MADDPG adaptation (T38).

The original TG-MADDPG uses GAT over intersections and MADDPG over agents.
For our single intersection we put GAT nodes on movements/approaches and
degenerate MADDPG to a single PPO actor-critic (documented adaptation, not a
claim of reproducing the 9-intersection paper).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from RetroMend.tsc_delaylight.full_models import phase_masks


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.lin = nn.Linear(in_dim, out_dim * heads)
        self.att = nn.Linear(2 * out_dim, 1)
        self.out = nn.Linear(out_dim * heads, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, N, in_dim]; adj: [N, N] with 0/1
        b, n, _ = x.shape
        h = self.lin(x).view(b, n, self.heads, self.out_dim)
        hi = h.unsqueeze(2).expand(-1, -1, n, -1, -1)
        hj = h.unsqueeze(1).expand(-1, n, -1, -1, -1)
        e = self.att(torch.cat([hi, hj], dim=-1)).squeeze(-1)  # [B,N,N,H]
        e = F.leaky_relu(e, negative_slope=0.2)
        mask = adj.bool().view(1, n, n, 1)
        e = e.masked_fill(~mask, -1e9)
        alpha = torch.softmax(e, dim=2)
        out = torch.einsum("bnmh,bmhd->bnhd", alpha, h)
        out = F.relu(out).reshape(b, n, self.heads * self.out_dim)
        return self.norm(self.out(out))


class GATExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 64,
                 n_actions: int = 4) -> None:
        super().__init__(observation_space, features_dim)
        # observation is [K, movements, features]; use the latest frame.
        self.n_mov = int(observation_space.shape[1])
        self.n_feat = int(observation_space.shape[2])
        self.embed = nn.Linear(self.n_feat, 32)
        self.gat1 = GATLayer(32, 32, heads=2)
        self.gat2 = GATLayer(32, 32, heads=2)
        self.pool = nn.Linear(64, features_dim)
        masks = phase_masks(int(n_actions))  # [P, n_mov]
        # The observation is padded to the fixed 8-movement layout, while the
        # 3-phase T-junction only defines 4 movements.  Pad the mask columns so
        # the GAT adjacency always matches the observation's movement axis.
        if masks.shape[1] < self.n_mov:
            masks = np.pad(
                masks, ((0, 0), (0, self.n_mov - masks.shape[1])), mode="constant"
            )
        elif masks.shape[1] > self.n_mov:
            masks = masks[:, : self.n_mov]
        adj = masks.T @ masks
        adj = adj + np.eye(self.n_mov, dtype=adj.dtype)
        adj = adj / np.maximum(adj.sum(axis=1, keepdims=True), 1e-6)
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 4:
            x = obs[:, -1]  # [B,N,F]
        else:
            x = obs
        h = F.relu(self.embed(x))
        h = self.gat1(h, self.adj)
        h = self.gat2(h, self.adj)
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return F.relu(self.pool(pooled))
