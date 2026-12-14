"""A2 plumbing: VDN joint-Q model and frozen-CAV wrapper."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from gymnasium.spaces import Box, Discrete

from cotvts.control.frozen_cav import FrozenCAVJointWrapper
from cotvts.policies.vdn_joint_model import VDNJointQModel


def test_vdn_model_shapes_and_sum():
    cfg = {"custom_model_config": {
        "n_tl": 3, "tl_obs_dim": 4, "hidden": 16,
    }}
    model = VDNJointQModel(
        Box(-1, 1, (12,), np.float32), Discrete(8), 8, cfg, "vdn"
    )
    x = torch.randn(5, 12)
    q, _ = model({"obs": x, "obs_flat": x}, [], None)
    assert q.shape == (5, 8)
    assert torch.isfinite(q).all()
    # Q_tot must equal the sum of the selected local Q values.
    h = model.trunk(x.view(5, 3, 4))
    local = model.q_head(h)  # [5,3,2]
    for j in range(8):
        bits = [(j >> i) & 1 for i in range(3)]
        expected = sum(local[:, i, bits[i]] for i in range(3))
        assert torch.allclose(q[:, j], expected, atol=1e-5)


class _DummyCAVPolicy:
    def compute_single_action(self, obs, explore=False):
        return np.zeros(1, np.float32), [], {}


class _FakeEnv:
    def __init__(self):
        self.observation_space_tl = Box(-1, 1, (4,), np.float32)
        self.k = SimpleNamespace(
            traffic_light=SimpleNamespace(get_ids=lambda: ["tl0", "tl1"])
        )
        self._t = 0

    def _obs(self):
        return {
            "tl0": np.full(4, 1.0, np.float32),
            "tl1": np.full(4, 2.0, np.float32),
            "cav0": np.full(3, 3.0, np.float32),
        }

    def reset(self, **kwargs):
        return self._obs(), {}

    def step(self, actions):
        self._t += 1
        obs = self._obs()
        rewards = {"tl0": 1.0, "tl1": 3.0, "cav0": -99.0}
        terminateds = {"__all__": self._t >= 2}
        truncateds = {"__all__": False}
        return obs, rewards, terminateds, truncateds, {}

    def close(self):
        pass


def test_frozen_cav_wrapper_joint_action_and_reward():
    with patch.object(
        FrozenCAVJointWrapper, "_load_cav_policy",
        return_value=_DummyCAVPolicy(),
    ):
        env = FrozenCAVJointWrapper(
            _FakeEnv(), cav_checkpoint="unused", n_tl=2, tl_obs_dim=4
        )
    obs, info = env.reset()
    assert obs.shape == (8,)
    assert env.action_space.n == 4
    # joint action bits: tl0 switch=1, tl1 hold=0 -> action index 1.
    out = env.step(1)
    obs2, reward, done, trunc, info = out
    assert obs2.shape == (8,)
    assert reward == 2.0  # mean(1,3); CAV reward ignored
    assert done is False
    out = env.step(0)
    assert out[2] is True
