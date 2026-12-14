"""GA-ACP: graph-enhanced action-conditioned probabilistic forecaster.

Inputs
------
x       : [B, L, C]      history; C = n_tl * c_per_tl
actions : [B, H, A]      future actions (TL phase flags + CAV aggregate)
adj     : [N, N] or None graph over traffic lights (default: chain)

Outputs
-------
ForecastOutput(mean=[B,H,C], quantiles=[B,H,C,Q])

The architecture is intentionally small:
  1. iTransformer-style variable tokens (Linear over time + variable embedding)
  2. Transformer encoder over variable tokens
  3. graph mixing over traffic-light nodes (neighbour context)
  4. action-conditioned horizon queries + cross-attention decoder
  5. quantile head (sorted to avoid crossing)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .action_conditioned import ActionEncoder, HorizonActionQueries
from .base import ForecastOutput
from .graph import GraphMixer, chain_adjacency
from .quantile import DEFAULT_QUANTILES, median_index, sort_quantiles


@dataclass
class GAACPConfig:
    input_dim: int
    past_len: int
    horizon: int
    n_tl: int
    c_per_tl: int = 16
    n_actions: int = 7
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    quantiles: Sequence[float] = DEFAULT_QUANTILES
    use_graph: bool = True
    use_action: bool = True
    causal_action: bool = True
    residual: bool = False
    # Optional pressure head: predicts [B,H,n_tl] pressure (out-in)/w_max.
    pressure_dim: int = 0

    def __post_init__(self):
        self.quantiles = tuple(float(q) for q in self.quantiles)
        if self.input_dim != self.n_tl * self.c_per_tl:
            raise ValueError(
                f"input_dim={self.input_dim} != n_tl*c_per_tl="
                f"{self.n_tl}*{self.c_per_tl}"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")


def config_from_payload(payload: dict) -> GAACPConfig:
    """Build a config and infer legacy checkpoints without the causal GRU."""
    cfg = dict(payload["config"])
    state = payload.get("state_dict", {})
    if "action_seq.weight_ih_l0" not in state:
        cfg["causal_action"] = False
    return GAACPConfig(**cfg)


class PressureHead(nn.Module):
    """Per-TL pressure-change head.

    The decoder ctx is shared across TLs, so a linear head on it cannot know
    which intersection's action changed.  This head combines each TL's state
    summary, its own action scalar, and the horizon context, then emits one
    pressure delta per TL.
    """

    def __init__(self, d_model: int, n_tl: int, c_per_tl: int,
                 hidden: int = 64):
        super().__init__()
        self.n_tl = int(n_tl)
        self.c_per_tl = int(c_per_tl)
        self.tl_proj = nn.Linear(d_model, hidden)
        self.act_proj = nn.Linear(1, hidden)
        self.ctx_proj = nn.Linear(d_model, hidden)
        self.out = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens, ctx, actions):
        b, c, d = tokens.shape
        if c != self.n_tl * self.c_per_tl:
            raise ValueError(
                f"tokens C={c} != n_tl*c_per_tl="
                f"{self.n_tl}*{self.c_per_tl}"
            )
        h = ctx.shape[1]
        tl_state = tokens.view(
            b, self.n_tl, self.c_per_tl, d
        ).mean(dim=2)                                   # [B,N,d]
        tl_act = actions[:, :, :self.n_tl].permute(0, 2, 1).unsqueeze(-1)
        # tl_act: [B,N,H,1] -> project -> [B,N,H,hidden]
        act = self.act_proj(tl_act)
        state = self.tl_proj(tl_state).unsqueeze(2).expand(-1, -1, h, -1)
        ctx_ = self.ctx_proj(ctx).unsqueeze(2).expand(-1, -1, self.n_tl, -1)
        x = torch.cat([
            state.permute(0, 2, 1, 3), act.permute(0, 2, 1, 3), ctx_,
        ], dim=-1)
        return self.out(x).squeeze(-1)                  # [B,H,N]


class GAACP(nn.Module):
    def __init__(self, config: GAACPConfig):
        super().__init__()
        self.config = config
        c = config
        self.proj_time = nn.Linear(c.past_len, c.d_model)
        self.var_embed = nn.Parameter(torch.zeros(1, c.input_dim, c.d_model))
        nn.init.trunc_normal_(self.var_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=4 * c.d_model,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=c.num_layers, enable_nested_tensor=False
        )
        self.graph = (
            GraphMixer(c.d_model, c.n_tl, c.c_per_tl, c.n_heads, c.dropout)
            if c.use_graph else None
        )
        if c.use_action:
            self.act_encoder = ActionEncoder(c.n_actions, c.d_model, c.dropout)
            self.queries = HorizonActionQueries(c.horizon, c.d_model)
            # A causal action encoder lets horizon h see actions 0..h.  Without
            # it each query only sees its own action, so a switch at t cannot
            # affect predictions at t+1..t+H (the central PFCC use case).
            self.action_seq = (
                nn.GRU(c.d_model, c.d_model, batch_first=True)
                if c.causal_action else None
            )
        else:
            self.static_queries = nn.Parameter(
                torch.zeros(1, c.horizon, c.d_model)
            )
        self.decoder = nn.MultiheadAttention(
            c.d_model, c.n_heads, dropout=c.dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(c.d_model)
        self.out = nn.Linear(
            c.d_model, c.input_dim * len(c.quantiles)
        )
        if c.pressure_dim > 0:
            if not c.use_action:
                raise ValueError("pressure head requires use_action=True")
            if c.pressure_dim != c.n_tl:
                raise ValueError(
                    f"pressure_dim={c.pressure_dim} must equal n_tl={c.n_tl}"
                )
            self.pressure_head = PressureHead(
                c.d_model, c.n_tl, c.c_per_tl
            )
        else:
            self.pressure_head = None
        if c.residual:
            # Start from exact persistence; the network only learns the delta.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.register_buffer(
            "default_adj", chain_adjacency(c.n_tl), persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        adj: Optional[torch.Tensor] = None,
    ) -> ForecastOutput:
        c = self.config
        if x.dim() != 3:
            raise ValueError(f"x must be [B,L,C], got {tuple(x.shape)}")
        b, l, n_vars = x.shape
        if l != c.past_len or n_vars != c.input_dim:
            raise ValueError(
                f"x shape {tuple(x.shape)} != [B,{c.past_len},{c.input_dim}]"
            )

        # 1) variable tokens: [B, C, L] -> [B, C, d]
        tokens = self.proj_time(x.transpose(1, 2)) + self.var_embed
        tokens = self.encoder(tokens)

        # 2) graph mixing across TL nodes (ablatable)
        if c.use_graph:
            if adj is None:
                adj = self.default_adj
            tokens = self.graph(tokens, adj)

        # 3) action-conditioned horizon queries (ablatable)
        if c.use_action:
            if actions is None:
                actions = torch.zeros(
                    b, c.horizon, c.n_actions, device=x.device, dtype=x.dtype
                )
            if actions.shape[1] != c.horizon:
                raise ValueError(
                    f"actions horizon {actions.shape[1]} != {c.horizon}"
                )
            act_emb = self.act_encoder(actions)
            if self.action_seq is not None:
                act_emb = self.action_seq(act_emb)[0]
            queries = self.queries(act_emb)
        else:
            queries = self.static_queries.expand(b, -1, -1)

        # 4) cross-attention decoder
        ctx, _ = self.decoder(queries, tokens, tokens)
        ctx = self.norm(ctx)

        # 5) quantile head
        raw = self.out(ctx).view(b, c.horizon, c.input_dim, len(c.quantiles))
        quantiles = sort_quantiles(raw)
        if c.residual:
            # x is normalized by the caller; adding the last observed frame
            # makes the zero-output model exactly persistence.
            base = x[:, -1, :].unsqueeze(1).unsqueeze(-1)  # [B,1,C,1]
            quantiles = quantiles + base
        mean = quantiles[..., median_index(c.quantiles)]
        aux = None
        if self.pressure_head is not None:
            pressure = self.pressure_head(tokens, ctx, actions)
            aux = {"pressure": pressure}
        return ForecastOutput(mean=mean, quantiles=quantiles, aux=aux)

    def save(self, path: str) -> None:
        torch.save(
            {"config": asdict(self.config), "state_dict": self.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "GAACP":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(config_from_payload(payload))
        model.load_state_dict(payload["state_dict"], strict=True)
        return model

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
