"""CTDE wrapper: decentralized TL actors + a centralized critic input.

CoTV trains each TL with a local observation and a local value function.  This
wrapper keeps every TL agent, action and reward exactly as CoTV, but appends a
scene-level summary to each TL observation.  The companion model
(``cotvts.policies.ctde_model``) feeds only the original local part to the
actor and the full vector to the critic, i.e. MAPPO-style centralized training
with decentralized execution.

The per-TL summary is read from the CoTV TL observation layout itself:

    [4*E*M vehicle features][E in-edge counts][E out-edge counts]
    [last_change, direction, yellow]

where ``E=num_local_edges`` and ``M=num_observed``.  For every padded TL slot
the global vector stores 7 values:
``[pressure, in_sum, out_sum, last_change, direction, yellow, mask]``.
"""
from __future__ import annotations

import numpy as np
from gymnasium.spaces import Box
from ray.rllib.env import MultiAgentEnv

from .features import resolve_tl_ids

PER_TL = 7


def _unpack_step(ret):
    if len(ret) == 5:
        return ret
    if len(ret) == 4:
        obs, rewards, dones, infos = ret
        return obs, rewards, dones, dones, infos
    raise RuntimeError(f"Unexpected env.step return length: {len(ret)}")


class GlobalStateCTDEWrapper(MultiAgentEnv):
    def __init__(self, env, max_tl: int = 10):
        object.__setattr__(self, "env", env)
        super().__init__()
        self.max_tl = int(max_tl)
        self._tl_ids = []
        base = env.observation_space_tl
        low = np.asarray(base.low, np.float32).ravel()
        high = np.asarray(base.high, np.float32).ravel()
        g = self.max_tl * PER_TL
        self._obs_space_tl = Box(
            low=np.concatenate([low, np.full(g, -np.inf, np.float32)]),
            high=np.concatenate([high, np.full(g, np.inf, np.float32)]),
            dtype=np.float32,
        )

    @property
    def observation_space_tl(self):
        return self._obs_space_tl

    @property
    def action_space_tl(self):
        return self.env.action_space_tl

    @property
    def unwrapped(self):
        return getattr(self.env, "unwrapped", self.env)

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError("GlobalStateCTDEWrapper.env not set yet")
        return getattr(self.env, name)

    def _global_vector(self, obs) -> np.ndarray:
        g = np.zeros(self.max_tl * PER_TL, np.float32)
        if not isinstance(obs, dict):
            return g
        e = int(getattr(self.env, "num_local_edges", 4))
        m = int(getattr(self.env, "num_observed", 1))
        start = 4 * e * m
        need = start + 2 * e + 3
        for i, aid in enumerate(self._tl_ids[:self.max_tl]):
            v = np.asarray(obs.get(aid, []), np.float32).ravel()
            if v.size < need:
                continue
            inc = float(v[start:start + e].sum())
            out = float(v[start + e:start + 2 * e].sum())
            g[i * PER_TL:(i + 1) * PER_TL] = [
                out - inc,
                inc,
                out,
                float(v[-3]),
                float(v[-2]),
                float(v[-1]),
                1.0,
            ]
        return g

    def _augment(self, obs):
        out = dict(obs)
        g = self._global_vector(obs)
        for aid in self._tl_ids:
            if aid in out:
                local = np.asarray(out[aid], np.float32).ravel()
                out[aid] = np.concatenate([local, g]).astype(np.float32)
        return out

    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._tl_ids = resolve_tl_ids(self.env, obs)
        if not self._tl_ids:
            raise RuntimeError("GlobalStateCTDEWrapper found no TL agents")
        if len(self._tl_ids) > self.max_tl:
            raise RuntimeError(
                f"n_tl={len(self._tl_ids)} > max_tl={self.max_tl}"
            )
        out = self._augment(obs)
        if isinstance(ret, tuple):
            return (out,) + tuple(ret[1:])
        return out

    def step(self, action_dict):
        ret = self.env.step(action_dict)
        obs, rewards, terminateds, truncateds, infos = _unpack_step(ret)
        out = self._augment(obs)
        return out, rewards, terminateds, truncateds, infos
