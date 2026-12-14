"""Cooperative pressure reward for CoTV TL agents.

CoTV gives each TL its own pressure reward ``-(in - out)``.  On a line of
intersections this lets a TL reduce its local pressure by pushing congestion
downstream.  This wrapper keeps observation, action and dynamics untouched and
blends each TL reward with the network-wide mean:

    r_i' = (1 - lambda) * r_i + lambda * mean_j r_j

CAV rewards pass through unchanged.  Evaluation metrics are unaffected by the
reward wrapper; it is used only during training.
"""
from __future__ import annotations

import numpy as np
from ray.rllib.env import MultiAgentEnv

from .features import resolve_tl_ids


def _unpack_step(ret):
    if len(ret) == 5:
        return ret
    if len(ret) == 4:
        obs, rewards, dones, infos = ret
        return obs, rewards, dones, dones, infos
    raise RuntimeError(f"Unexpected env.step return length: {len(ret)}")


class CooperativeRewardWrapper(MultiAgentEnv):
    def __init__(self, env, lambda_: float = 0.5):
        object.__setattr__(self, "env", env)
        super().__init__()
        self.lambda_ = float(np.clip(lambda_, 0.0, 1.0))
        self._tl_ids = []

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError("CooperativeRewardWrapper.env not set yet")
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return getattr(self.env, "unwrapped", self.env)

    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._tl_ids = resolve_tl_ids(self.env, obs)
        return ret

    def step(self, action_dict):
        ret = self.env.step(action_dict)
        obs, rewards, terminateds, truncateds, infos = _unpack_step(ret)
        if isinstance(rewards, dict) and self._tl_ids:
            vals = [float(rewards[a]) for a in self._tl_ids
                    if a in rewards]
            if vals:
                gm = float(np.mean(vals))
                for a in self._tl_ids:
                    if a in rewards:
                        rewards[a] = ((1.0 - self.lambda_) * float(rewards[a])
                                      + self.lambda_ * gm)
        return obs, rewards, terminateds, truncateds, infos
