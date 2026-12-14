"""PFCC controller: frozen GA-ACP + top-k signal lookahead + PBRS potential."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import os

import numpy as np

from .ga_acp_runtime import GAACPRuntime
from .lookahead import LookaheadConfig, select_tl_action


@dataclass
class PFCCConfig:
    risk_lambda: float = 0.5
    horizon_weights: Optional[Sequence[float]] = None
    gamma: float = 0.999
    lookahead_margin: float = 0.0
    queue_agg: str = "max"
    potential_agg: str = "mean"
    potential_variable: str = "queue"


class PFCCController:
    """Thin controller around a frozen GA-ACP runtime.

    The action vector layout is the collector layout:
    ``[TL_0_switch, ..., TL_{N-1}_switch, mean_CAV_acceleration]``.
    """

    def __init__(self, runtime: GAACPRuntime,
                 config: Optional[PFCCConfig] = None):
        self.runtime = runtime
        self.config = config or PFCCConfig()
        self.lookahead = LookaheadConfig(
            risk_lambda=self.config.risk_lambda,
            horizon_weights=self.config.horizon_weights,
            margin=self.config.lookahead_margin,
            queue_agg=self.config.queue_agg,
        )
        self.queue_indices = runtime.queue_indices()

    def select_signal_actions(
        self,
        history: np.ndarray,
        base_action: np.ndarray,
        n_tl: Optional[int] = None,
        candidates: Sequence[int] = (0, 1),
    ) -> np.ndarray:
        """One coordinate-descent pass over TL agents; returns a new vector."""
        vec = np.asarray(base_action, dtype=np.float32).copy().reshape(-1)
        n = int(n_tl if n_tl is not None else self.runtime.config.n_tl)
        if n > len(vec):
            raise ValueError(f"n_tl={n} exceeds action dim {len(vec)}")
        for tl in range(n):
            best, _, scores = select_tl_action(
                self.runtime.predict,
                history,
                vec,
                tl_index=tl,
                candidates=candidates,
                queue_indices=self.queue_indices,
                quantile_levels=self.runtime.config.quantiles,
                horizon=self.runtime.config.horizon,
                config=self.lookahead,
            )
            if os.getenv("PFCC_DEBUG") == "1":
                print(f"[PFCC][score] tl={tl} base={vec[tl]} "
                      f"candidates={list(candidates)} "
                      f"scores={np.round(scores, 5).tolist()} best={best}",
                      flush=True)
            vec[tl] = float(best)
        return vec

    def potential(self, history: np.ndarray,
                  action: Optional[np.ndarray] = None) -> float:
        x = np.asarray(history, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        if action is not None:
            a = np.asarray(action, dtype=np.float32).reshape(-1)
            action = np.repeat(
                a[None, None, :], self.runtime.config.horizon, axis=1
            )
        values = self.runtime.congestion_potential(
            x, action, horizon_weights=self.config.horizon_weights,
            queue_agg=self.config.potential_agg,
            variable=self.config.potential_variable,
        )
        return float(values[0])
