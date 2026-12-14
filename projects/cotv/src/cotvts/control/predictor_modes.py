"""Predictor ablations for PFCC mechanism diagnostics.

The production path is ``mode='real'``.  The other modes are controls used by
D2 to answer whether closed-loop gains actually come from the learned
action-conditioned forecaster:

  real        : frozen GA-ACP
  zero        : zero forecast -> zero potential, lookahead has no signal
  persistence : repeat the last observed frame over the horizon
  shuffle     : real forecast with a fixed channel permutation (same
                distribution, state/action relation destroyed)
  current     : potential uses only the current measured queue; lookahead
                scores all candidates equally
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..predictors.train import _variable_indices


class PredictorModeRuntime:
    def __init__(self, runtime, mode: str = "real", seed: int = 0):
        if mode not in {"real", "zero", "persistence", "shuffle", "current"}:
            raise ValueError(f"unknown PFCC_PRED_MODE={mode}")
        self.runtime = runtime
        self.mode = mode
        self.config = runtime.config
        c = int(self.config.c_per_tl) * int(self.config.n_tl)
        rng = np.random.default_rng(int(seed))
        self._channel_perm = rng.permutation(c) if mode == "shuffle" else None

    def queue_indices(self):
        return self.runtime.queue_indices()

    def _persistence(self, x: np.ndarray):
        b = x.shape[0]
        base = x[:, -1, :]
        h = int(self.config.horizon)
        mean = np.repeat(base[:, None, :], h, axis=1)
        quant = mean[..., None]
        q = int(len(self.config.quantiles))
        quant = np.repeat(quant, q, axis=-1)
        return mean, quant

    def predict(self, x: np.ndarray, actions: Optional[np.ndarray] = None):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        if self.mode == "real":
            return self.runtime.predict(x, actions)
        if self.mode == "zero":
            b = x.shape[0]
            h = int(self.config.horizon)
            c = x.shape[-1]
            q = int(len(self.config.quantiles))
            return (
                np.zeros((b, h, c), dtype=np.float32),
                np.zeros((b, h, c, q), dtype=np.float32),
            )
        if self.mode in ("persistence", "current"):
            return self._persistence(x)
        # shuffle
        mean, quant = self.runtime.predict(x, actions)
        perm = self._channel_perm
        return mean[:, :, perm], quant[:, :, perm, :]

    def _queue_series(self, mean: np.ndarray,
                      queue_agg: str = "mean") -> np.ndarray:
        return self.runtime._queue_series(mean, queue_agg=queue_agg)

    def congestion_potential_per_tl(
        self,
        x: np.ndarray,
        actions: Optional[np.ndarray] = None,
        horizon_weights: Optional[np.ndarray] = None,
        queue_agg: str = "mean",
        variable: str = "queue",
    ) -> np.ndarray:
        sign = 1.0 if variable == "speed" else -1.0
        if self.mode == "current":
            x = np.asarray(x, dtype=np.float32)
            if x.ndim == 2:
                x = x[None]
            names = {"density": 0, "speed": 1, "queue": 2, "dist": 3}
            idx = _variable_indices(
                x.shape[-1], int(self.config.c_per_tl)
            )[names[variable]]
            q = x[:, -1, :][:, idx]
            n_tl = int(self.config.n_tl)
            n_edges = max(1, int(self.config.c_per_tl) // 4)
            q = q.reshape(q.shape[0], n_tl, n_edges).mean(axis=-1)
            return (sign * q).astype(np.float32)
        mean, _ = self.predict(x, actions)
        if variable == "queue":
            q = self.runtime._queue_series(mean, queue_agg=queue_agg)
        else:
            q = self.runtime._variable_series(
                mean, variable, queue_agg=queue_agg
            )  # [B,H,n_tl]
        if horizon_weights is None:
            score = q.mean(axis=1)
        else:
            w = np.asarray(horizon_weights, dtype=np.float32)
            w = w / max(float(w.sum()), 1e-12)
            score = (q * w[None, :, None]).sum(axis=1)
        return (sign * score).astype(np.float32)

    def congestion_potential(
        self,
        x: np.ndarray,
        actions: Optional[np.ndarray] = None,
        horizon_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        per_tl = self.congestion_potential_per_tl(
            x, actions, horizon_weights
        )
        return per_tl.mean(axis=1).astype(np.float32)
