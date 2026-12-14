"""Tests for PFCC predictor-ablation modes used by D2."""
from types import SimpleNamespace

import numpy as np

from cotvts.control.predictor_modes import PredictorModeRuntime


class _Runtime:
    def __init__(self):
        self.config = SimpleNamespace(
            n_tl=2, c_per_tl=4, horizon=3, quantiles=(0.1, 0.5, 0.9),
        )

    def predict(self, x, actions=None):
        b = x.shape[0]
        mean = np.ones((b, 3, 8), dtype=np.float32)
        quant = np.ones((b, 3, 8, 3), dtype=np.float32)
        return mean, quant

    def queue_indices(self):
        return [2, 6]

    def _queue_series(self, mean, queue_agg="mean"):
        return mean[:, :, [2, 6]]


def test_zero_prediction_has_zero_potential():
    rt = PredictorModeRuntime(_Runtime(), mode="zero")
    x = np.zeros((2, 6, 8), np.float32)
    mean, quant = rt.predict(x)
    assert np.allclose(mean, 0) and np.allclose(quant, 0)
    assert np.allclose(rt.congestion_potential_per_tl(x), 0)


def test_persistence_repeats_last_frame():
    rt = PredictorModeRuntime(_Runtime(), mode="persistence")
    x = np.arange(2 * 6 * 8, dtype=np.float32).reshape(2, 6, 8)
    mean, quant = rt.predict(x)
    assert np.allclose(mean, x[:, -1, :][:, None, :])
    assert quant.shape == (2, 3, 8, 3)


def test_current_uses_current_queue():
    rt = PredictorModeRuntime(_Runtime(), mode="current")
    x = np.zeros((1, 6, 8), np.float32)
    x[:, -1, [2, 6]] = [4.0, 8.0]  # two TLs, one queue feature each
    pot = rt.congestion_potential_per_tl(x)
    assert np.allclose(pot, [[-4.0, -8.0]])
