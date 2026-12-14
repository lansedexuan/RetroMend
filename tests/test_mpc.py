"""Tests for the duration-level MPC planner (I19)."""
from types import SimpleNamespace

import numpy as np

from cotvts.control.mpc import MPCConfig, MPCPlanner


class _Runtime:
    def __init__(self, switch_queue=1.0, hold_queue=5.0):
        self.config = SimpleNamespace(
            n_tl=1, c_per_tl=4, horizon=12, n_actions=2,
            quantiles=(0.1, 0.5, 0.9),
        )
        self.switch_queue = switch_queue
        self.hold_queue = hold_queue

    def queue_indices(self):
        return [2]

    def predict(self, x, actions):
        b, h, _ = x.shape
        mean = np.zeros((b, h, 4), dtype=np.float32)
        switched = actions[:, :, 0].max(axis=1) > 0
        mean[:, :, 2] = np.where(switched, self.switch_queue,
                                 self.hold_queue)[:, None]
        quant = np.repeat(mean[..., None], 3, axis=-1)
        return mean, quant


def test_mpc_chooses_switch_when_it_lowers_queue():
    planner = MPCPlanner(_Runtime(switch_queue=1.0, hold_queue=5.0),
                         MPCConfig(horizon=12, switch_frames=(0, 3, 6, 9)))
    x = np.zeros((24, 4), dtype=np.float32)
    best, scores = planner.score_tl(x, 0, n_actions=2)
    assert best == 0
    assert scores[0] == 1.0 and scores[12] == 5.0


def test_mpc_holds_when_switch_does_not_help():
    planner = MPCPlanner(_Runtime(switch_queue=5.0, hold_queue=5.0),
                         MPCConfig(horizon=12, switch_frames=(0, 3, 6, 9)))
    x = np.zeros((24, 4), dtype=np.float32)
    best, _ = planner.score_tl(x, 0, n_actions=2)
    assert best == 12  # "hold for whole horizon"


def test_mpc_margin_rejects_small_gain():
    planner = MPCPlanner(
        _Runtime(switch_queue=4.9, hold_queue=5.0),
        MPCConfig(horizon=12, switch_frames=(0,), margin=1.0),
    )
    x = np.zeros((24, 4), dtype=np.float32)
    best, _ = planner.score_tl(x, 0, n_actions=2)
    assert best == 12


def test_mpc_horizon_must_match_runtime():
    try:
        MPCPlanner(_Runtime(), MPCConfig(horizon=6))
    except ValueError:
        pass
    else:
        raise AssertionError("horizon mismatch must raise")
