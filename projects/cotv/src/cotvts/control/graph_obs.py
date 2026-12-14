"""Scene-general graph observation wrapper for CoTV traffic-light policies.

The base CoTV TL policy observes only its own intersection.  This wrapper
appends a fixed-size summary of *neighbouring* TLs (pressure, queue, phase,
yellow, green elapsed) to each TL observation.  The feature dimension is fixed
while the number of neighbours is topology-dependent, so the same policy can
be trained on 1x1, 1x6 and (with an adjacency map) Dublin without changing the
action space.  It is a cheap alternative to a full centralized GNN policy and
does not modify the environment's reward or actions.
"""
from __future__ import annotations

import numpy as np
from gymnasium.spaces import Box
from ray.rllib.env import MultiAgentEnv

from .features import (
    build_tl_edge_map,
    build_tl_out_edge_map,
    resolve_tl_ids,
)


def _unpack_step(ret):
    if len(ret) == 5:
        return ret
    if len(ret) == 4:
        obs, rewards, dones, infos = ret
        return obs, rewards, dones, dones, infos
    raise RuntimeError(f"Unexpected env.step return length: {len(ret)}")


class GraphObsWrapper(MultiAgentEnv):
    """Append a fixed-size neighbour summary to every TL observation."""

    def __init__(self, env, n_features: int = 7):
        object.__setattr__(self, "env", env)
        super().__init__()
        self.n_features = int(n_features)
        self._aids = []
        self._edge_map = {}
        self._out_map = {}
        self._adj = {}
        self._w_max = 1.0

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError("GraphObsWrapper.env not set yet")
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return getattr(self.env, "unwrapped", self.env)

    @property
    def observation_space_tl(self):
        base = self.env.observation_space_tl
        shape = tuple(getattr(base, "shape", ()))
        low = np.concatenate([
            np.broadcast_to(np.asarray(base.low, np.float32), shape).ravel(),
            np.full(self.n_features, -np.inf, np.float32),
        ])
        high = np.concatenate([
            np.broadcast_to(np.asarray(base.high, np.float32), shape).ravel(),
            np.full(self.n_features, np.inf, np.float32),
        ])
        return Box(low=low, high=high, dtype=np.float32)

    def _build_adjacency(self, obs) -> None:
        self._aids = resolve_tl_ids(self.env, obs)
        if not self._aids:
            raise RuntimeError("GraphObsWrapper found no TL agents")
        self._edge_map = build_tl_edge_map(self.env, self._aids)
        self._out_map = build_tl_out_edge_map(
            self.env, self._aids, self._edge_map
        )
        # w_max = longest edge / minimum gap (same scale as CoTV pressure).
        lengths = []
        for edges in list(self._edge_map.values()) + list(
            self._out_map.values()
        ):
            for e in edges:
                try:
                    lengths.append(float(self.env.k.network.edge_length(e)))
                except Exception:
                    pass
        self._w_max = max(1.0, (max(lengths) if lengths else 7.5) / 7.5)
        # Directed adjacency: A -> B if one of A's out-edges is one of B's
        # in-edges.  Make it symmetric so both TLs exchange messages.
        by_in = {}
        for aid, ins in self._edge_map.items():
            by_in[aid] = set(ins)
        adj = {aid: set() for aid in self._aids}
        for a, outs in self._out_map.items():
            for b, ins in by_in.items():
                if a == b:
                    continue
                if set(outs) & ins:
                    adj[a].add(b)
                    adj[b].add(a)
        # Fallback for a single TL / failed name matching: no neighbours.
        self._adj = {k: sorted(v) for k, v in adj.items()}

    def _tl_metrics(self, aid: str) -> tuple:
        ins = self._edge_map.get(aid, [])
        outs = self._out_map.get(aid, [])
        try:
            in_ids = [v for e in ins for v in self.env.k.vehicle.get_ids_by_edge(e)]
        except Exception:
            in_ids = []
        try:
            out_ids = [v for e in outs for v in self.env.k.vehicle.get_ids_by_edge(e)]
        except Exception:
            out_ids = []
        pressure = (len(out_ids) - len(in_ids)) / self._w_max
        queue = 0.0
        for vid in in_ids:
            try:
                if float(self.env.k.vehicle.get_speed(vid)) < 0.1:
                    queue += 1.0
            except Exception:
                pass
        try:
            i = self._aids.index(aid)
        except ValueError:
            i = 0
        try:
            phase = float(np.asarray(self.env.direction[i]).ravel()[0])
        except Exception:
            phase = 0.0
        try:
            yellow = float(
                np.asarray(self.env.currently_yellow[i]).ravel()[0]
            )
        except Exception:
            yellow = 0.0
        try:
            green = float(getattr(self.env, "_green_elapsed", [0.0] * 8)[i])
        except Exception:
            green = 0.0
        return pressure, queue / 10.0, phase, yellow, min(green, 20.0) / 20.0

    def _neighbour_features(self) -> dict:
        metrics = {aid: self._tl_metrics(aid) for aid in self._aids}
        out = {}
        for aid in self._aids:
            nbrs = self._adj.get(aid, [])
            if not nbrs:
                out[aid] = np.zeros(self.n_features, dtype=np.float32)
                continue
            m = np.asarray([metrics[b] for b in nbrs], dtype=np.float32)
            # pressure, queue, phase, yellow, green + neighbour count
            feat = np.array([
                m[:, 0].mean(),
                m[:, 0].max(),
                m[:, 1].mean(),
                m[:, 2].mean(),
                m[:, 3].mean(),
                m[:, 4].mean(),
                min(len(nbrs), 8) / 8.0,
            ], dtype=np.float32)
            out[aid] = feat[:self.n_features]
        return out

    def _augment(self, obs):
        if not isinstance(obs, dict):
            return obs
        feats = self._neighbour_features()
        out = dict(obs)
        for aid in self._aids:
            if aid not in out:
                continue
            base = np.asarray(out[aid], np.float32).ravel()
            out[aid] = np.concatenate([base, feats[aid]]).astype(np.float32)
        return out

    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._build_adjacency(obs)
        obs = self._augment(obs)
        if isinstance(ret, tuple):
            ret = (obs,) + tuple(ret[1:])
        else:
            ret = obs
        return ret

    def step(self, action_dict):
        ret = self.env.step(action_dict)
        obs, rewards, terminateds, truncateds, infos = _unpack_step(ret)
        obs = self._augment(obs)
        return obs, rewards, terminateds, truncateds, infos
