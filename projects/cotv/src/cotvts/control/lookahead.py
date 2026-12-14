"""Top-k action lookahead with a frozen probabilistic forecaster.

PFCC scores candidate signal actions by predicted queue (lower is better) plus
an uncertainty penalty derived from the upper quantiles.  The forecaster is
queried with the candidate action repeated over the forecast horizon; all other
agents keep their current action.  This is a one-step, model-based lookahead,
not a full SUMO rollout.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import os

import numpy as np

from ..predictors.quantile import median_index


@dataclass
class LookaheadConfig:
    risk_lambda: float = 0.5
    horizon_weights: Optional[Sequence[float]] = None
    margin: float = 0.0
    # How to pool queue channels (edges) into one score.  "mean" cancels
    # opposite-direction queues; "max" targets the most starved approach and
    # was the only aggregation whose per-sample action effect correlated
    # positively with realised outcomes (r=+0.35 vs -0.15 for mean).
    queue_agg: str = "mean"


def _aggregate(x: np.ndarray, how: str) -> np.ndarray:
    if how == "mean":
        return x.mean(axis=-1)
    if how == "max":
        return x.max(axis=-1)
    if how == "min":
        return x.min(axis=-1)
    raise ValueError(f"unknown queue_agg: {how}")


def _weighted_horizon(x: np.ndarray,
                      weights: Optional[Sequence[float]]) -> np.ndarray:
    # x: [B,H,...] -> [B,...]
    if weights is None:
        return x.mean(axis=1)
    w = np.asarray(weights, dtype=np.float32)
    if w.shape != (x.shape[1],):
        raise ValueError(f"horizon_weights shape {w.shape} != ({x.shape[1]},)")
    w = w / max(float(w.sum()), 1e-12)
    return (x * w.reshape(1, -1, *([1] * (x.ndim - 2)))).sum(axis=1)


def score_forecast(
    mean: np.ndarray,
    quantiles: np.ndarray,
    queue_indices: Sequence[int],
    quantile_levels: Sequence[float],
    config: Optional[LookaheadConfig] = None,
) -> np.ndarray:
    """Return a per-sample score; lower means a better candidate.

    mean      : [B,H,C]
    quantiles : [B,H,C,Q] (sorted)
    """
    cfg = config or LookaheadConfig()
    mean = np.asarray(mean, dtype=np.float32)
    quantiles = np.asarray(quantiles, dtype=np.float32)
    idx = list(queue_indices)
    q_mean = mean[:, :, idx]  # [B,H,nq]
    q_mean = _aggregate(
        _weighted_horizon(q_mean, cfg.horizon_weights), cfg.queue_agg
    )

    levels = np.asarray(quantile_levels, dtype=np.float32)
    med = median_index(tuple(float(q) for q in levels))
    upper_idx = np.where(levels >= 0.5)[0]
    if len(upper_idx) == 0:
        upper_idx = np.array([med])
    q = quantiles[:, :, idx, :]  # [B,H,nq,Q]
    q_med = q[..., med]
    q_upper = q[..., upper_idx].mean(axis=-1)
    spread = np.maximum(q_upper - q_med, 0.0)
    risk = _aggregate(
        _weighted_horizon(spread, cfg.horizon_weights), cfg.queue_agg
    )
    return q_mean + float(cfg.risk_lambda) * risk


def select_tl_action(
    predict_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    history: np.ndarray,
    base_action: np.ndarray,
    tl_index: int,
    candidates: Sequence[int],
    queue_indices: Sequence[int],
    quantile_levels: Sequence[float],
    horizon: int,
    config: Optional[LookaheadConfig] = None,
):
    """Choose the best candidate for one TL.

    predict_fn(x [B,L,C], a [B,H,A]) -> (mean [B,H,C], quantiles [B,H,C,Q]).
    Returns ``(best_action, best_score, all_scores)``.
    """
    x = np.asarray(history, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    base = np.asarray(base_action, dtype=np.float32).reshape(-1)
    cand = [int(c) for c in candidates]
    if not cand:
        raise ValueError("candidates must be non-empty")
    h = int(horizon)
    if h <= 0:
        raise ValueError("horizon must be positive")
    # One intervention at the current step, then hold (action 0). Repeating
    # "switch=1" over the whole horizon is physically wrong: a signal cannot
    # switch again during yellow, and it made lookahead toggle every 2 s.
    acts = np.zeros((len(cand), h, base.shape[0]), dtype=np.float32)
    acts[:, 0, :] = base[None, :]
    acts[:, 0, tl_index] = np.asarray(cand, dtype=np.float32)
    # The counterfactual dataset fixes CAV acceleration at zero to isolate the
    # TL intervention.  Querying the predictor with the policy's (nonzero)
    # CAV acceleration is out of distribution and flips action rankings.
    if base.shape[0] > 0:
        acts[:, :, -1] = 0.0
    xs = np.repeat(x, len(cand), axis=0)
    mean, quant = predict_fn(xs, acts)
    scores = score_forecast(
        mean, quant, queue_indices, quantile_levels, config
    )
    best = int(np.argmin(scores))
    # Hysteresis: do not override the policy unless the predicted improvement
    # exceeds a margin.  Without this, tiny score differences cause constant
    # hold/switch churn (the planner can otherwise freeze the signal).
    cfg = config or LookaheadConfig()
    base_val = int(round(float(base[tl_index]))) if base.size else 0
    if os.getenv("PFCC_DEBUG") == "1":
        print(f"[PFCC][margin] base_val={base_val} margin={cfg.margin} "
              f"scores={np.round(scores, 5).tolist()} best={cand[best]}",
              flush=True)
    if base_val in cand and float(cfg.margin) > 0.0:
        base_idx = cand.index(base_val)
        if scores[best] + float(cfg.margin) >= scores[base_idx]:
            best = base_idx
    return cand[best], float(scores[best]), scores
