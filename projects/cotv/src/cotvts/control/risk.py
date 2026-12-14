"""Scenario-agnostic risk mask for PFCC.

Idea (docs/17_FRONTIER_2025_26_IDEAS.md, I17):
  * use the frozen GA-ACP's upper queue quantile under a hold action;
  * calibrate that upper bound with split conformal residuals on validation
    episodes (no test leakage);
  * per-TL threshold = a quantile of calibrated upper bounds, so the rule is
    relative and does not need scenario-specific absolute queue levels;
  * block a policy switch when predicted congestion risk is below threshold
    (unnecessary switching), while max-green keeps the signal live.

This module is deliberately independent from SUMO/Flow; the wrapper supplies
the history matrix and applies the mask to the action dict.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..predictors.train import load_npz


@dataclass
class RiskMaskConfig:
    alpha: float = 0.2          # target upper-tail miss rate (80% upper bound)
    threshold_quantile: float = 0.6
    val_frac: float = 0.2
    max_green_steps: int = 30


def _queue_upper(quantiles: np.ndarray, runtime) -> np.ndarray:
    """[N,H,C,Q] -> calibrated target quantity [N,n_tl] (q_upper, horizon mean)."""
    q = np.asarray(quantiles, dtype=np.float32)
    idx = runtime.queue_indices()
    q = q[:, :, idx, :]  # [N,H,n_tl*n_edges,Q]
    n_tl = int(runtime.config.n_tl)
    n_edges = max(1, int(runtime.config.c_per_tl) // 4)
    q = q.reshape(q.shape[0], q.shape[1], n_tl, n_edges,
                  q.shape[-1])
    upper = q[..., -1].mean(axis=-1)  # edges
    return upper.mean(axis=1)        # horizon


def _queue_target(target: np.ndarray, runtime) -> np.ndarray:
    idx = runtime.queue_indices()
    q = np.asarray(target, dtype=np.float32)[:, :, idx]
    n_tl = int(runtime.config.n_tl)
    n_edges = max(1, int(runtime.config.c_per_tl) // 4)
    q = q.reshape(q.shape[0], q.shape[1], n_tl, n_edges)
    return q.mean(axis=-1).mean(axis=1)  # [N,n_tl]


def _current_queue(history: np.ndarray, runtime) -> np.ndarray:
    """Mean current queue per TL from the last observed frame, [N,n_tl]."""
    x = np.asarray(history, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    idx = runtime.queue_indices()
    q = x[:, -1, :][:, idx]
    n_tl = int(runtime.config.n_tl)
    n_edges = max(1, int(runtime.config.c_per_tl) // 4)
    return q.reshape(q.shape[0], n_tl, n_edges).mean(axis=-1)


class RiskMask:
    """Calibrated per-TL upper-risk thresholds."""

    def __init__(self, offsets: np.ndarray, thresholds: np.ndarray):
        self.offsets = np.asarray(offsets, dtype=np.float32).reshape(-1)
        self.thresholds = np.asarray(thresholds, dtype=np.float32).reshape(-1)
        if self.offsets.shape != self.thresholds.shape:
            raise ValueError("offsets/thresholds shape mismatch")

    @classmethod
    def from_stats(cls, offsets, thresholds) -> "RiskMask":
        return cls(offsets, thresholds)

    @classmethod
    def from_npz(cls, runtime, data_path: str,
                 config: Optional[RiskMaskConfig] = None) -> "RiskMask":
        cfg = config or RiskMaskConfig()
        X, Y, _A, meta = load_npz(str(data_path))
        n_tl = int(runtime.config.n_tl)
        # Validation episodes only: last val_frac of unique episode ids.
        ep = meta.get("episode_ids")
        if ep is not None:
            uniq = np.unique(np.asarray(ep))
            n_val = max(1, int(round(len(uniq) * cfg.val_frac)))
            val_ids = set(uniq[-n_val:].tolist())
            mask = np.array([int(e) in val_ids for e in ep])
            if mask.any():
                X, Y = X[mask], Y[mask]
        h = int(runtime.config.horizon)
        actions = np.zeros(
            (len(X), h, int(runtime.config.n_actions)), dtype=np.float32
        )
        _, quant = runtime.predict(X, actions)
        upper = _queue_upper(quant, runtime)
        # Do not let a low forecast hide an already-large current queue:
        # the mask must remain able to switch out of congestion.
        upper = np.maximum(upper, _current_queue(X, runtime))
        target = _queue_target(Y, runtime)
        if upper.shape[1] != n_tl:
            raise ValueError(
                f"calibration n_tl {upper.shape[1]} != runtime {n_tl}"
            )
        # Split-conformal upper offset; clip at zero to avoid undercoverage.
        residuals = target - upper
        offsets = np.maximum(
            np.quantile(residuals, 1.0 - cfg.alpha, axis=0), 0.0
        )
        calibrated = upper + offsets[None, :]
        thresholds = np.quantile(
            calibrated, cfg.threshold_quantile, axis=0
        )
        return cls(offsets, thresholds)

    def risk_upper(self, runtime, history: np.ndarray) -> np.ndarray:
        """Upper queue risk per TL for the current hold action."""
        x = np.asarray(history, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        h = int(runtime.config.horizon)
        actions = np.zeros((1, h, int(runtime.config.n_actions)),
                           dtype=np.float32)
        _, quant = runtime.predict(x, actions)
        upper = _queue_upper(quant, runtime)[0]
        upper = upper + self.offsets
        return np.maximum(upper, _current_queue(x, runtime)[0])

    def should_block_switch(self, tl: int, risk: float) -> bool:
        if tl >= len(self.thresholds):
            return False
        return float(risk) < float(self.thresholds[tl])
