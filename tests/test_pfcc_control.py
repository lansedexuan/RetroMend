"""Unit tests for PFCC building blocks: PBRS and lookahead scoring."""
import numpy as np

from cotvts.control.lookahead import (
    LookaheadConfig,
    score_forecast,
    select_tl_action,
)
from cotvts.control.pbrs import PBRSState, potential_shaping


def test_potential_shaping_telescopes():
    assert potential_shaping(0.0, 1.0, 1.0) == 1.0
    state = PBRSState(gamma=1.0)
    fs = [state.shaping(p) for p in (0.0, 1.0, 2.0)]
    assert fs == [0.0, 1.0, 1.0]
    assert sum(fs) == 2.0  # -Phi(s0) + Phi(sT)


def _fake_predict(mean_by_candidate, upper_by_candidate):
    def predict(x, actions):
        b = actions.shape[0]
        h = actions.shape[1]
        c = 8
        cand = actions[:, 0, 0].astype(np.int64)
        mean = np.zeros((b, h, c), dtype=np.float32)
        mean[:, :, [2, 6]] = np.asarray(mean_by_candidate, np.float32)[cand, None, None]
        q = np.repeat(mean[..., None], 3, axis=-1)
        q[:, :, [2, 6], 2] = np.asarray(upper_by_candidate, np.float32)[cand, None, None]
        return mean, q
    return predict


def test_score_forecast_prefers_low_queue():
    mean = np.zeros((2, 3, 8), dtype=np.float32)
    mean[1, :, [2, 6]] = 2.0
    q = np.repeat(mean[..., None], 3, axis=-1)
    s = score_forecast(mean, q, [2, 6], (0.1, 0.5, 0.9))
    assert s[0] < s[1]


def test_score_forecast_max_agg_tracks_starved_edge():
    # Candidate 0: [6, 0] (mean 3, max 6); candidate 1: [4, 4] (mean 4,
    # max 4).  Mean prefers 0, max prefers 1: the aggregation matters.
    mean = np.zeros((2, 1, 8), dtype=np.float32)
    mean[0, 0, [2, 6]] = [6.0, 0.0]
    mean[1, 0, [2, 6]] = [4.0, 4.0]
    q = np.repeat(mean[..., None], 3, axis=-1)
    s_mean = score_forecast(
        mean, q, [2, 6], (0.1, 0.5, 0.9),
        LookaheadConfig(risk_lambda=0.0, queue_agg="mean"),
    )
    s_max = score_forecast(
        mean, q, [2, 6], (0.1, 0.5, 0.9),
        LookaheadConfig(risk_lambda=0.0, queue_agg="max"),
    )
    assert s_mean[0] < s_mean[1]  # mean: 3 < 4
    assert s_max[1] < s_max[0]    # max: 4 < 6


def test_select_tl_action_uses_candidate_queue():
    pred = _fake_predict([2.0, 1.0], [2.0, 1.0])
    best, score, scores = select_tl_action(
        pred, np.zeros((6, 8), np.float32), np.zeros(3, np.float32),
        tl_index=0, candidates=[0, 1], queue_indices=[2, 6],
        quantile_levels=(0.1, 0.5, 0.9), horizon=3,
    )
    assert best == 1
    assert scores.shape == (2,)
    assert score == float(scores[1])


def test_select_tl_action_margin_keeps_policy_on_small_gain():
    pred = _fake_predict([2.0, 1.0], [2.0, 1.0])
    best, _, _ = select_tl_action(
        pred, np.zeros((6, 8), np.float32), np.zeros(3, np.float32),
        tl_index=0, candidates=[0, 1], queue_indices=[2, 6],
        quantile_levels=(0.1, 0.5, 0.9), horizon=3,
        config=LookaheadConfig(margin=1.5),
    )
    assert best == 0


def test_select_tl_action_penalizes_uncertainty():
    # Same mean, but candidate 0 has a much wider upper tail.
    pred = _fake_predict([1.0, 1.0], [5.0, 1.5])
    best, _, _ = select_tl_action(
        pred, np.zeros((6, 8), np.float32), np.zeros(3, np.float32),
        tl_index=0, candidates=[0, 1], queue_indices=[2, 6],
        quantile_levels=(0.1, 0.5, 0.9), horizon=3,
        config=LookaheadConfig(risk_lambda=1.0),
    )
    assert best == 1
