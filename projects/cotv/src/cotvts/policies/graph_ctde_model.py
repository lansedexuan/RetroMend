"""A1 policy: parameter-shared graph attention actor + centralized critic.

Observation layout (see ``cotvts.control.graph_ctde``):

    [self 25][K neighbours x 25][K mask][max_tl x 7 global]

The actor projects self and neighbour tokens, attends from self to its K
one-hop neighbours, and emits the TL action logits.  The critic concatenates
the actor embedding with the global scene summary, so value estimation is
centralized (CTDE) while the actor remains local/neighbourhood-based.

All TL agents share this one policy (RLlib policy id ``tl``), so parameters are
shared across intersections by construction.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2


class GraphCTDEModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config,
                 name, **kwargs):
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)
        cfg = dict(model_config.get("custom_model_config", {}) or {})
        cfg.update(kwargs)

        self.node_dim = int(cfg.get("node_dim", 25))
        self.k = int(cfg.get("k_neighbors", 4))
        self.global_dim = int(cfg.get("global_dim", 70))
        self.hidden = int(cfg.get("hidden", 64))
        self.heads = int(cfg.get("heads", 4))
        self.layers = int(cfg.get("layers", 2))
        if self.hidden % self.heads != 0:
            raise ValueError(
                f"hidden={self.hidden} must be divisible by heads={self.heads}"
            )
        self.head_dim = self.hidden // self.heads
        self.obs_dim = (
            self.node_dim + self.k * self.node_dim + self.k + self.global_dim
        )

        self.self_in = nn.Linear(self.node_dim, self.hidden)
        self.nbr_in = nn.Linear(self.node_dim, self.hidden)
        self.q = nn.ModuleList(
            [nn.Linear(self.hidden, self.hidden) for _ in range(self.layers)]
        )
        self.kp = nn.ModuleList(
            [nn.Linear(self.hidden, self.hidden) for _ in range(self.layers)]
        )
        self.v = nn.ModuleList(
            [nn.Linear(self.hidden, self.hidden) for _ in range(self.layers)]
        )
        self.norm = nn.ModuleList(
            [nn.LayerNorm(self.hidden) for _ in range(self.layers)]
        )

        self.actor = nn.Sequential(
            nn.Linear(self.hidden, self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, num_outputs),
        )
        self.critic = nn.Sequential(
            nn.Linear(self.hidden + self.global_dim, self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, 1),
        )
        self._value_out = None
        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.self_in, self.nbr_in, *self.q, *self.kp, *self.v):
            nn.init.orthogonal_(m.weight, gain=1.0)
            nn.init.constant_(m.bias, 0.0)
        for seq in (self.actor, self.critic):
            for m in seq:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=1.0)
                    nn.init.constant_(m.bias, 0.0)
            nn.init.orthogonal_(seq[-1].weight, gain=0.01)
            nn.init.constant_(seq[-1].bias, 0.0)

    def forward(self, input_dict, state, seq_lens):
        x = input_dict["obs_flat"].float()
        if x.shape[1] != self.obs_dim:
            raise ValueError(
                f"GraphCTDEModel expected obs_dim={self.obs_dim}, "
                f"got {x.shape[1]}"
            )
        b = x.shape[0]
        end_self = self.node_dim
        end_nbr = end_self + self.k * self.node_dim
        end_mask = end_nbr + self.k

        x_self = x[:, :end_self]
        x_nbr = x[:, end_self:end_nbr].view(b, self.k, self.node_dim)
        mask = x[:, end_nbr:end_mask]
        if self.global_dim > 0:
            x_global = x[:, end_mask:end_mask + self.global_dim]
        else:
            x_global = x.new_zeros((b, 0))

        h_self = self.self_in(x_self)
        h_nbr = self.nbr_in(x_nbr)
        any_valid = (mask.sum(dim=1, keepdim=True) > 0).float()

        for layer in range(self.layers):
            q = self.q[layer](h_self).view(
                b, 1, self.heads, self.head_dim
            ).transpose(1, 2)
            k = self.kp[layer](h_nbr).view(
                b, self.k, self.heads, self.head_dim
            ).transpose(1, 2)
            v = self.v[layer](h_nbr).view(
                b, self.k, self.heads, self.head_dim
            ).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-1, -2))
            scores = scores / math.sqrt(self.head_dim)
            scores = scores.masked_fill(
                mask.view(b, 1, 1, self.k) == 0, -1e9
            )
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v)  # [B, heads, 1, head_dim]
            ctx = ctx.transpose(1, 2).reshape(b, 1, self.hidden).squeeze(1)
            ctx = ctx * any_valid
            h_self = self.norm[layer](h_self + ctx)

        logits = self.actor(h_self)
        self._value_out = self.critic(
            torch.cat([h_self, x_global], dim=-1)
        ).squeeze(-1)
        return logits, state

    def value_function(self):
        return self._value_out
