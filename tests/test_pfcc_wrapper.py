"""PFCCWrapper smoke test with a fake SUMO-like env and fake runtime."""
from types import SimpleNamespace

import numpy as np
import pytest

from cotvts.control.pfcc_wrapper import PFCCWrapper
from cotvts.control.risk import RiskMask


class _FakeRuntime:
    def __init__(self):
        self.config = SimpleNamespace(
            n_tl=1, c_per_tl=4, horizon=3, n_actions=2,
            quantiles=(0.1, 0.5, 0.9),
        )

    def predict(self, x, actions):
        b = x.shape[0]
        return (
            np.zeros((b, 3, 4), dtype=np.float32),
            np.zeros((b, 3, 4, 3), dtype=np.float32),
        )

    def queue_indices(self):
        return [2]

    def congestion_potential_per_tl(self, x, actions, horizon_weights=None,
                                    queue_agg="mean", variable="queue"):
        return np.zeros((x.shape[0], 1), dtype=np.float32)


class _FakeNetwork:
    node_mapping = [("center0", ["e0"])]

    def __init__(self):
        self._edges = ["e0"]

    def get_edge_list(self):
        return list(self._edges)

    def edge_length(self, edge):
        return 100.0


class _FakeKernel:
    def __init__(self):
        self.network = _FakeNetwork()
        self.vehicle = self
        self.traffic_light = SimpleNamespace(get_ids=lambda: ["center0"])

    def get_ids_by_edge(self, edge):
        return []


class _FakeEnv:
    num_observed = 1
    num_local_edges = 1

    def __init__(self):
        self.k = _FakeKernel()
        self.mapping_inc = {"center0": ["e0"]}
        self.last_actions = None

    def reset(self, **kwargs):
        return {"center0": np.zeros(1, np.float32)}, {}

    def step(self, action):
        self.last_actions = dict(action)
        obs = {"center0": np.zeros(1, np.float32)}
        return obs, {"center0": 1.0}, {"center0": False}, \
            {"center0": False}, {}


def test_wrapper_uses_lookahead_and_returns_five_tuple():
    env = _FakeEnv()
    w = PFCCWrapper(env, runtime=_FakeRuntime(), lookahead=True, history_len=4)
    out = w.reset()
    assert isinstance(out, tuple)
    ret = w.step({"center0": 0})
    assert len(ret) == 5
    assert env.last_actions["center0"] in (0, 1)
    assert ret[1]["center0"] == 1.0  # zero potential -> zero shaping


def test_wrapper_forwards_potential_agg():
    # Regression: the registered env factory used to construct PFCCWrapper
    # without PFCC_PHI_AGG, silently ignoring the configured potential.
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_FakeRuntime(), lookahead=False, pbrs=True,
        history_len=4, potential_agg="range", queue_agg="max",
    )
    assert w.controller.config.potential_agg == "range"
    assert w.controller.config.queue_agg == "max"


def test_wrapper_can_disable_pbrs():
    env = _FakeEnv()
    w = PFCCWrapper(env, runtime=_FakeRuntime(), lookahead=False,
                    pbrs=False, history_len=4)
    w.reset()
    ret = w.step({"center0": 0})
    assert ret[1]["center0"] == 1.0


def test_wrapper_can_disable_lookahead():
    env = _FakeEnv()
    w = PFCCWrapper(env, runtime=_FakeRuntime(), lookahead=False, history_len=4)
    w.reset()
    w.step({"center0": 1})
    assert env.last_actions["center0"] == 1


class _RampRuntime(_FakeRuntime):
    """Potential returns 0 at reset, then 1 on every later query."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def congestion_potential_per_tl(self, x, actions, horizon_weights=None,
                                    queue_agg="mean", variable="queue"):
        value = self.calls
        self.calls += 1
        return np.full((x.shape[0], 1), float(value), dtype=np.float32)


def test_max_green_forces_switch_when_planner_holds():
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_FakeRuntime(), lookahead=True, pbrs=False,
        history_len=4, frame_skip=1, min_green_steps=0,
        max_green_steps=1,
    )
    w.reset()
    # Planner always chooses 0 with the zero-score fake runtime; after the
    # max-green interval the wrapper must force a switch.
    w.step({"center0": 0})
    w.step({"center0": 0})
    assert env.last_actions["center0"] == 1
    assert w.get_stats()["max_green_forced"] >= 1


class _ActionRuntime(_FakeRuntime):
    """Potential depends on the candidate switch flag: hold=-5, switch=-2."""

    def congestion_potential_per_tl(self, x, actions, horizon_weights=None,
                                    queue_agg="mean", variable="queue"):
        a = np.asarray(actions)[:, 0, 0]
        return (-(5.0 - 3.0 * a))[:, None].astype(np.float32)


def test_cf_action_value_phi_takes_best_candidate():
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_ActionRuntime(), lookahead=False, pbrs=True,
        history_len=4, phi_mode="cf_action_value",
    )
    w.reset()
    phi = w._potentials(w._history_matrix())
    # max(-queue(hold)= -5, -queue(switch)= -2)
    assert abs(float(phi[0]) + 2.0) < 1e-6


def test_reference_phi_uses_hold_action():
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_ActionRuntime(), lookahead=False, pbrs=True,
        history_len=4, phi_mode="reference",
    )
    w.reset()
    phi = w._potentials(w._history_matrix())
    assert abs(float(phi[0]) + 5.0) < 1e-6


def test_cf_action_value_candidates_shape():
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_ActionRuntime(), lookahead=False, pbrs=False,
        history_len=4, phi_mode="cf_action_value",
    )
    w.reset()
    cand = w._candidate_actions()
    assert cand.shape == (2, 2)  # hold/switch x [TL, CAV]
    assert cand[:, 0].tolist() == [0.0, 1.0]
    assert cand[:, 1].tolist() == [0.0, 0.0]


class _VariableRuntime(_FakeRuntime):
    def congestion_potential_per_tl(self, x, actions, horizon_weights=None,
                                    queue_agg="mean", variable="queue"):
        val = 2.0 if variable == "speed" else -3.0
        return np.full((x.shape[0], 1), val, dtype=np.float32)


def test_cf_phi_forwards_variable_and_sign():
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_VariableRuntime(), lookahead=False, pbrs=True,
        history_len=4, phi_mode="cf_action_value", phi_variable="speed",
    )
    w.reset()
    phi = w._potentials(w._history_matrix())
    # speed is a benefit, so the best candidate is +2, not -3.
    assert abs(float(phi[0]) - 2.0) < 1e-6
    assert w.phi_variable == "speed"


def _write_risk_calib(path):
    # One TL, 1 edge, 4 features; queue channel = 2.  Y queue=1 gives a
    # positive calibrated threshold, while the fake predictor returns 0.
    X = np.zeros((2, 4, 4), dtype=np.float32)
    Y = np.zeros((2, 3, 4), dtype=np.float32)
    Y[:, :, 2] = 1.0
    A = np.zeros((2, 3, 2), dtype=np.float32)
    np.savez_compressed(
        path, X=X, Y=Y, A=A, L=4, H=3, C=4, C_per_agent=4,
        episode_ids=np.array([0, 1], dtype=np.int32),
    )
    return path


def test_risk_mask_blocks_low_risk_switch(tmp_path):
    calib = _write_risk_calib(tmp_path / "calib.npz")
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_FakeRuntime(), lookahead=False, pbrs=False,
        history_len=4, risk_mask=True, risk_calib=str(calib),
        risk_threshold_quantile=0.5, risk_alpha=0.2,
    )
    # FakeRuntime returns zero quantiles, so force a deterministic threshold
    # above the zero risk for the mask-direction test.
    w.risk = RiskMask.from_stats([0.0], [1.0])
    w.reset()
    ret = w.step({"center0": 1})
    assert ret[1]["center0"] == 1.0  # no PBRS
    assert env.last_actions["center0"] == 0
    assert w.get_stats()["risk_blocked"] == 1


def test_risk_mask_cannot_combine_with_lookahead(tmp_path):
    calib = _write_risk_calib(tmp_path / "calib.npz")
    with pytest.raises(ValueError):
        PFCCWrapper(
            _FakeEnv(), runtime=_FakeRuntime(), lookahead=True, pbrs=False,
            history_len=4, risk_mask=True, risk_calib=str(calib),
        )


def test_risk_mask_from_stats_direction():
    mask = RiskMask.from_stats([0.0], [1.0])
    assert mask.should_block_switch(0, 0.5)
    assert not mask.should_block_switch(0, 1.5)


def test_mpc_wrapper_runs_and_plans():
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_FakeRuntime(), lookahead=False, pbrs=False,
        history_len=4, mpc=True, mpc_switch_frames="0,1",
        mpc_plan_every=1, mpc_margin=0.0,
    )
    w.reset()
    w.step({"center0": 1})
    assert w.get_stats()["mpc_plans"] >= 1
    assert env.last_actions["center0"] in (0, 1)


def test_pbrs_uses_gamma_pow_frame_skip():
    env = _FakeEnv()
    w = PFCCWrapper(
        env, runtime=_RampRuntime(), lookahead=False, pbrs=True,
        gamma=0.999, history_len=4, frame_skip=2,
    )
    w.reset()
    w.step({"center0": 0})          # off frame: no shaping
    ret = w.step({"center0": 0})    # frame: phi_after=1, phi_before=0
    expected = 1.0 + (0.999 ** 2) * 1.0
    assert abs(ret[1]["center0"] - expected) < 1e-6
