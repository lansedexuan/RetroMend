"""Lightweight graph mixing over traffic-light (intersection) nodes.

The iTransformer treats every variable as a token. GA-ACP additionally groups
tokens by traffic light and lets neighbouring intersections exchange context.
This module is deliberately small and testable; it does not depend on Flow.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def chain_adjacency(n: int, self_loops: bool = True) -> torch.Tensor:
    """Adjacency for a 1-D chain of ``n`` intersections."""
    adj = torch.zeros(n, n, dtype=torch.float32)
    for i in range(n - 1):
        adj[i, i + 1] = 1.0
        adj[i + 1, i] = 1.0
    if self_loops:
        adj = adj + torch.eye(n, dtype=torch.float32)
    return adj


class GraphAttentionLayer(nn.Module):
    """Multi-head attention restricted to graph neighbours."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: Optional[torch.Tensor] = None):
        # x: [B, N, d]
        b, n, d = x.shape
        q = self.q(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if adj is not None:
            mask = adj.to(device=x.device, dtype=torch.bool)
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,N,N]
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, n, d)
        return self.out(out)


class GraphMixer(nn.Module):
    """Pool variables per TL, mix across TLs, broadcast back to variables."""

    def __init__(self, d_model: int, n_tl: int, c_per_tl: int,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_tl = n_tl
        self.c_per_tl = c_per_tl
        self.layer = GraphAttentionLayer(d_model, n_heads, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, adj: Optional[torch.Tensor] = None):
        # tokens: [B, C, d] with C = n_tl * c_per_tl
        b, c, d = tokens.shape
        if c != self.n_tl * self.c_per_tl:
            raise ValueError(
                f"token count {c} != n_tl*c_per_tl "
                f"({self.n_tl}*{self.c_per_tl})"
            )
        grouped = tokens.view(b, self.n_tl, self.c_per_tl, d).mean(dim=2)
        mixed = grouped + self.layer(grouped, adj)
        mixed = self.norm(mixed)
        context = (
            mixed.unsqueeze(2)
            .expand(-1, -1, self.c_per_tl, -1)
            .reshape(b, c, d)
        )
        # Residual mixing: keep each variable's own token, add neighbour
        # context.  Replacing tokens with the broadcast pooled vector would
        # make every token identical (token collapse), which in turn makes
        # cross-attention query-independent and kills action conditioning.
        return tokens + context
