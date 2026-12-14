"""Single-agent wrapper: joint TL action, frozen CoTV CAV policy.

A2/VDN trains one joint traffic-light Q over ``Discrete(2**n_tl)``.  CAV
actions are computed by a frozen CoTV CAV policy loaded from a checkpoint, so
the value-based TL learner does not need continuous-action support.  The
wrapper exposes only the joint TL agent and returns the mean TL pressure
reward (team reward used by VDN).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from gymnasium.spaces import Box, Discrete

from .features import resolve_tl_ids


def _strip_action(ret):
    if isinstance(ret, tuple):
        ret = ret[0]
    arr = np.asarray(ret, dtype=np.float32).ravel()
    return arr


class FrozenCAVJointWrapper:
    """Gym-style single-agent view of CoTV with frozen CAV actions.

    Parameters
    ----------
    env : Flow/CoTV MultiAgentEnv
    cav_checkpoint : str
        Ray checkpoint directory containing ``policies/cav``.  Loaded with
        ``Policy.from_checkpoint`` in each worker.
    n_tl : int
        Fixed number of controlled TLs (6 for 1x6, 1 for 1x1).
    tl_obs_dim : int
        Per-TL observation dimension (27 for the CoTV grids).
    """

    def __init__(self, env, cav_checkpoint: str, n_tl: int = 6,
                 tl_obs_dim: int = 27):
        self.env = env
        self.n_tl = int(n_tl)
        self.tl_obs_dim = int(tl_obs_dim)
        self.n_actions = 2 ** self.n_tl
        self.observation_space = Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_tl * self.tl_obs_dim,), dtype=np.float32,
        )
        self.action_space = Discrete(self.n_actions)
        self._tl_ids = []
        self._cav_ids = []
        self._policy_cav = self._load_cav_policy(cav_checkpoint)

    def __getattr__(self, name):
        if name in {"env", "_policy_cav", "observation_space", "action_space"}:
            raise AttributeError(name)
        return getattr(self.env, name)

    @staticmethod
    def _load_cav_policy(checkpoint: str):
        # Import the scene config so the checkpoint's policy_spec can be
        # unpickled (it references exp_configs symbols).
        from ray.rllib.policy.policy import Policy
        policies = Policy.from_checkpoint(
            str(checkpoint), policy_ids=["tl", "cav"]
        )
        return policies["cav"]

    def _obs(self, obs) -> np.ndarray:
        out = np.zeros((self.n_tl, self.tl_obs_dim), np.float32)
        for i, aid in enumerate(self._tl_ids[:self.n_tl]):
            if isinstance(obs, dict) and aid in obs:
                v = np.asarray(obs[aid], np.float32).ravel()
                n = min(v.size, self.tl_obs_dim)
                out[i, :n] = v[:n]
        return out.ravel()

    def _cav_actions(self, obs) -> dict:
        actions = {}
        for aid in self._cav_ids:
            if aid not in obs:
                continue
            a = self._policy_cav.compute_single_action(
                np.asarray(obs[aid], np.float32), explore=False
            )
            actions[aid] = _strip_action(a)
        return actions

    def _split_ids(self, obs):
        self._tl_ids = resolve_tl_ids(self.env, obs)
        if not self._tl_ids:
            raise RuntimeError("FrozenCAVJointWrapper found no TLs")
        if len(self._tl_ids) > self.n_tl:
            raise RuntimeError(
                f"n_tl={len(self._tl_ids)} > fixed n_tl={self.n_tl}"
            )
        tl_set = set(self._tl_ids)
        self._cav_ids = [
            str(k) for k in obs
            if k != "__all__" and str(k) not in tl_set
        ]

    def reset(self, seed: Optional[int] = None, **kwargs):
        ret = self.env.reset(seed=seed, **kwargs) if seed is not None \
            else self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._split_ids(obs)
        self._last_obs = obs
        info = ret[1] if isinstance(ret, tuple) and len(ret) > 1 else {}
        return self._obs(obs), info

    def step(self, action):
        joint = int(action)
        actions = self._cav_actions(
            self._last_obs if hasattr(self, "_last_obs") else {}
        )
        # The caller's current obs is not stored by RLlib; recompute CAV
        # observations from the base env's latest state via the previous obs
        # stored at reset/step.  RLlib calls step immediately after reset or
        # a previous step, so ``_last_obs`` is valid.
        for i, aid in enumerate(self._tl_ids[:self.n_tl]):
            actions[aid] = int((joint >> i) & 1)
        ret = self.env.step(actions)
        obs, rewards, terminateds, truncateds, infos = ret
        self._last_obs = obs
        tl_rewards = [
            float(rewards[a]) for a in self._tl_ids if a in rewards
        ]
        reward = float(np.mean(tl_rewards)) if tl_rewards else 0.0
        done = bool(terminateds.get("__all__", False)) if isinstance(
            terminateds, dict) else bool(terminateds)
        trunc = bool(truncateds.get("__all__", False)) if isinstance(
            truncateds, dict) else bool(truncateds)
        return self._obs(obs), reward, done, trunc, infos

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass
