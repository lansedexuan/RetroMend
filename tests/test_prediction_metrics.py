"""Tests for the canonical prediction metrics (docs/15_PREDICTION_METRICS.md)."""
import numpy as np
import pytest

from RetroMend.predictors.metrics import (
    crps_quantile_approx,
    interval_score,
    mae,
    metric_summary,
    mpiw,
    picp,
    pinball_loss,
    rmse,
    skill_score,
    smape,
)


def test_point_metrics_known_values():
    y = np.zeros(4, dtype=np.float32)
    p = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    assert mae(y, p) == 1.0
    assert rmse(y, p) == 1.0
    assert smape(y, p) == pytest.approx(200.0)


def test_skill_score_perfect_and_persistence():
    y = np.array([1.0, 2.0], dtype=np.float32)
    assert skill_score(y, y, y) == pytest.approx(1.0)
    persistence = np.zeros(2, dtype=np.float32)
    assert skill_score(y, persistence, persistence) == pytest.approx(0.0)


def test_pinball_loss_directions():
    assert pinball_loss(np.array([0.0]), np.array([0.0]), 0.9) == 0.0
    # y above q at tau=0.9: penalise by tau
    assert pinball_loss(np.array([1.0]), np.array([0.0]), 0.9) == pytest.approx(0.9)
    # y below q at tau=0.9: penalise by 1-tau
    assert pinball_loss(np.array([-1.0]), np.array([0.0]), 0.9) == pytest.approx(0.1)


def test_picp_mpiw_and_interval_score():
    y = np.array([1.0, 3.0], dtype=np.float32)
    lo = np.zeros(2, dtype=np.float32)
    hi = np.full(2, 2.0, dtype=np.float32)
    assert picp(y, lo, hi) == pytest.approx(0.5)
    assert mpiw(lo, hi) == pytest.approx(2.0)
    # second sample misses by 1: width 2 + (2/0.2)*1 = 12; mean = 14/2
    assert interval_score(y, lo, hi, alpha=0.2) == pytest.approx(7.0)


def test_crps_requires_dense_quantiles():
    y = np.zeros(1, dtype=np.float32)
    q3 = np.zeros((1, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        crps_quantile_approx(y, q3, (0.1, 0.5, 0.9))
    q5 = np.zeros((1, 5), dtype=np.float32)
    assert crps_quantile_approx(y, q5, (0.1, 0.3, 0.5, 0.7, 0.9)) == 0.0


def test_metric_summary_bundle():
    y = np.zeros((2, 3, 4), dtype=np.float32)
    p = np.zeros_like(y)
    q = np.zeros((2, 3, 4, 3), dtype=np.float32)
    out = metric_summary(y, p, y, quantiles=q)
    assert out["mae"] == 0.0
    assert out["skill"] == pytest.approx(1.0)
    assert out["picp"] == pytest.approx(1.0)
    assert out["pinball_mean"] == 0.0
