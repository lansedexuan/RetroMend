"""Prediction metrics for GA-ACP.

Canonical definitions and acceptance thresholds live in
``docs/15_PREDICTION_METRICS.md``.  This module keeps the formulas pure and
testable so training/evaluation scripts cannot diverge from the protocol.

All functions operate in the original scale and return Python floats.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

EPS = 1e-6


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_pred - y_true)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(y_true) + np.abs(y_pred) + EPS
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)


def skill_score(y_true: np.ndarray, y_pred: np.ndarray,
                persistence: np.ndarray) -> float:
    """1 - MAE(model) / MAE(persistence); positive means better than naive."""
    base = mae(y_true, persistence)
    return float(1.0 - mae(y_true, y_pred) / (base + 1e-12))


def pinball_loss(y_true: np.ndarray, quantile_pred: np.ndarray,
                 level: float) -> float:
    """Quantile (pinball) loss at one level; lower is better."""
    y_true = np.asarray(y_true, dtype=np.float64)
    q = np.asarray(quantile_pred, dtype=np.float64)
    d = y_true - q
    return float(np.mean(np.maximum(level * d, (level - 1.0) * d)))


def pinball_by_level(y_true: np.ndarray, quantiles: np.ndarray,
                     levels: Sequence[float]) -> dict:
    """Pinball loss for each quantile level (quantiles sorted along last axis)."""
    levels = tuple(float(v) for v in levels)
    return {
        f"{level:.2f}": pinball_loss(y_true, quantiles[..., i], level)
        for i, level in enumerate(levels)
    }


def picp(y_true: np.ndarray, lower: np.ndarray,
         upper: np.ndarray) -> float:
    """Prediction interval coverage probability."""
    y_true = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return float(np.mean((y_true >= lo) & (y_true <= hi)))


def mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean prediction interval width (sharpness)."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return float(np.mean(hi - lo))


def interval_score(y_true: np.ndarray, lower: np.ndarray,
                   upper: np.ndarray, alpha: float) -> float:
    """Winkler/interval score for a central (1-alpha) interval."""
    y_true = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    penalty = (2.0 / float(alpha)) * (
        np.maximum(lo - y_true, 0.0) + np.maximum(y_true - hi, 0.0)
    )
    return float(np.mean(width + penalty))


def crps_quantile_approx(y_true: np.ndarray, quantiles: np.ndarray,
                         levels: Sequence[float]) -> float:
    """Quantile approximation of CRPS: ``2 * mean(pinball)``.

    WARNING: this is only reliable for a dense, uniform quantile grid (e.g.
    19 levels).  With the current three levels (0.1/0.5/0.9) it is reported
    as an approximation, not as CRPS in the thesis main table.  See
    ``docs/15_PREDICTION_METRICS.md`` §3.3.
    """
    levels = np.asarray(list(levels), dtype=np.float64)
    if len(levels) < 5:
        raise ValueError(
            "crps_quantile_approx needs a dense quantile grid (>=5 levels); "
            "do not report 3-quantile CRPS as the main metric"
        )
    losses = [pinball_loss(y_true, quantiles[..., i], float(level))
              for i, level in enumerate(levels)]
    return float(2.0 * np.mean(losses))


def metric_summary(y_true: np.ndarray, y_pred: np.ndarray,
                   persistence: np.ndarray,
                   quantiles: Optional[np.ndarray] = None,
                   levels: Sequence[float] = (0.1, 0.5, 0.9)) -> Mapping:
    """Convenience bundle used by report scripts (not by training)."""
    out = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "skill": skill_score(y_true, y_pred, persistence),
    }
    if quantiles is not None:
        levels = tuple(float(v) for v in levels)
        lo, hi = quantiles[..., 0], quantiles[..., -1]
        out["pinball"] = pinball_by_level(y_true, quantiles, levels)
        out["pinball_mean"] = float(np.mean(list(out["pinball"].values())))
        out["picp"] = picp(y_true, lo, hi)
        out["mpiw"] = mpiw(lo, hi)
        out["interval_score"] = interval_score(
            y_true, lo, hi, alpha=levels[0] * 2.0
        )
    return out
