"""A1 observations: parameter-shared graph policy + centralized critic state.

Every traffic-light (TL) agent shares one policy.  Its observation contains

    [self      : 25 canonical TL features]
    [neighbours: K x 25 features, zero-padded]
    [mask      : K values, 1 = valid neighbour]
    [global    : max_tl x 7 scene summary, consumed only by the critic]

The actor (``cotvts.policies.graph_ctde_model``) attends over self + the K
one-hop neighbours, so execution needs only local/neighbour information.  The
global block is read only by the centralized value head (CTDE).  Rewards,
actions and the underlying CoTV environment are untouched.

The 25 canonical features match ``CentralizedTLWrapper._tl_features``:
4 incoming-edge slots x [density, speed, queue, dist, present] + [pressure,
queue_total, phase, yellow, green].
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

NODE_FEATURES = 25
GLOBAL_PER_TL = 7


def _unpack_step(ret):
    if len(ret) == 5:
        return ret
    if len(ret) == 4:
        obs, rewards, dones, infos = ret
        return obs, rewards, dones, dones, infos
    raise RuntimeError(f"Unexpected env.step return length: {len(ret)}")


class GraphCTDEWrapper(MultiAgentEnv):
    """Per-TL graph observation (local actor) + global summary (critic)."""

    def __init__(self, env, max_tl: int = 10, k_neighbors: int = 4,
                 node_features: int = NODE_FEATURES,
                 use_base_obs: bool = False, base_dim: int = 29,
                 global_per_tl: int = GLOBAL_PER_TL):
        object.__setattr__(self, "env", env)
        super().__init__()
        self.max_tl = int(max_tl)
        self.k = int(k_neighbors)
        self.canonical_dim = int(node_features)
        self.use_base_obs = bool(use_base_obs)
        self.base_dim = int(base_dim)
        # A1: 25 canonical features. A1.1: + CoTV's raw TL observation
        # (27 for 1x6, 29 for 1x1), padded/truncated to base_dim.
        self.node_dim = self.canonical_dim + (
            self.base_dim if self.use_base_obs else 0
        )
        self.global_per_tl = int(global_per_tl)
        if self.global_per_tl != GLOBAL_PER_TL:
            raise ValueError(
                f"global_per_tl must be {GLOBAL_PER_TL}, got {self.global_per_tl}"
            )
        self.global_dim = self.max_tl * self.global_per_tl
        self.obs_dim = (
            self.node_dim + self.k * self.node_dim + self.k + self.global_dim
        )
        self._obs_space_tl = Box(
            low=-np.inf, high=np.inf,
            shape=(self.obs_dim,), dtype=np.float32,
        )

        self._tl_ids = []
        self._edge_map = {}
        self._out_map = {}
        self._adj = {}
        self._w_max = 1.0
        self._max_edge_len = 1.0
        self._target_speed = 15.0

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
            raise AttributeError("GraphCTDEWrapper.env not set yet")
        return getattr(self.env, name)

    # ------------------------------------------------------------------ topology
    def _build_topology(self, obs) -> None:
        self._tl_ids = resolve_tl_ids(self.env, obs)
        if not self._tl_ids:
            raise RuntimeError("GraphCTDEWrapper found no TL agents")
        if len(self._tl_ids) > self.max_tl:
            raise RuntimeError(
                f"n_tl={len(self._tl_ids)} > max_tl={self.max_tl}"
            )
        self._edge_map = build_tl_edge_map(self.env, self._tl_ids)
        self._out_map = build_tl_out_edge_map(
            self.env, self._tl_ids, self._edge_map
        )
        if not self._out_map and hasattr(self.env, "mapping_out"):
            try:
                self._out_map = {
                    str(k): list(v) for k, v in self.env.mapping_out.items()
                }
            except Exception:
                self._out_map = {}

        lengths = []
        for edges in list(self._edge_map.values()) + list(
            self._out_map.values()
        ):
            for e in edges:
                try:
                    lengths.append(float(self.env.k.network.edge_length(e)))
                except Exception:
                    pass
        self._max_edge_len = max(1.0, max(lengths) if lengths else 7.5)
        # CoTV pressure scale: longest edge / minimum gap.
        self._w_max = max(1.0, self._max_edge_len / 7.5)
        try:
            self._target_speed = float(
                self.env.env_params.additional_params.get(
                    "target_velocity", 15
                )
            )
        except Exception:
            self._target_speed = 15.0

        by_in = {aid: set(ins) for aid, ins in self._edge_map.items()}
        adj = {aid: set() for aid in self._tl_ids}
        for a, outs in self._out_map.items():
            if a not in adj:
                continue
            for b, ins in by_in.items():
                if a == b or b not in adj:
                    continue
                if set(outs) & ins:
                    adj[a].add(b)
                    adj[b].add(a)
        self._adj = {k: sorted(v) for k, v in adj.items()}

    # ------------------------------------------------------------------ features
    def _tl_features(self, aid: str):
        """Return (25-d node features, (pressure, in, out, phase, yellow, green))."""
        ins = self._edge_map.get(aid, [])[:4]
        outs = self._out_map.get(aid, [])
        feats = []
        total_queue = 0.0
        total_in = 0.0

        # Per-edge slots (up to 4), each 5 dims: 4 stats + present mask.
        for k in range(4):
            if k >= len(ins):
                feats.extend([0.0, 0.0, 0.0, 0.0, 0.0])
                continue
            edge = ins[k]
            try:
                vehs = list(self.env.k.vehicle.get_ids_by_edge(edge))
            except Exception:
                vehs = []
            try:
                edge_len = float(self.env.k.network.edge_length(edge))
            except Exception:
                edge_len = 0.0
            dens = len(vehs) / self._w_max
            speeds = []
            queue = 0.0
            dists = []
            for vid in vehs:
                try:
                    sp = float(self.env.k.vehicle.get_speed(vid))
                    speeds.append(sp)
                    if sp < 0.1:
                        queue += 1.0
                    pos = float(self.env.k.vehicle.get_position(vid))
                    dists.append((edge_len - pos) / self._max_edge_len)
                except Exception:
                    pass
            speed = (
                float(np.mean(speeds)) / self._target_speed
                if speeds else 0.0
            )
            dist = float(np.mean(dists)) if dists else 1.0
            feats.extend([
                dens, speed, queue / 10.0,
                min(max(dist, 0.0), 1.0), 1.0,
            ])
            total_queue += queue
            total_in += len(vehs)

        try:
            out_ids = [
                v for e in outs
                for v in self.env.k.vehicle.get_ids_by_edge(e)
            ]
        except Exception:
            out_ids = []
        pressure = (len(out_ids) - total_in) / self._w_max

        try:
            i = self._tl_ids.index(aid)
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
            green = float(getattr(self.env, "_green_elapsed", [0.0] * 16)[i])
        except Exception:
            green = 0.0

        feats.extend([
            pressure, total_queue / 10.0, phase, yellow,
            min(green, 20.0) / 20.0,
        ])
        node = np.asarray(feats, np.float32)[:self.node_dim]
        return node, (
            pressure, total_in, len(out_ids), phase, yellow, green,
        )

    def _augment(self, obs):
        if not isinstance(obs, dict):
            return obs
        feats = {}
        stats = {}
        for aid in self._tl_ids:
            canonical, stats[aid] = self._tl_features(aid)
            if self.use_base_obs:
                raw = np.asarray(obs.get(aid, []), np.float32).ravel()
                base = np.zeros(self.base_dim, np.float32)
                n = min(raw.size, self.base_dim)
                base[:n] = raw[:n]
                feats[aid] = np.concatenate([canonical, base])
            else:
                feats[aid] = canonical

        glob = np.zeros(self.global_dim, np.float32)
        for i, aid in enumerate(self._tl_ids[:self.max_tl]):
            p, in_sum, out_sum, phase, yellow, green = stats[aid]
            glob[i * GLOBAL_PER_TL:(i + 1) * GLOBAL_PER_TL] = [
                p, in_sum, out_sum, phase, yellow, green, 1.0,
            ]

        out = dict(obs)
        for aid in self._tl_ids:
            if aid not in out:
                continue
            nbrs = self._adj.get(aid, [])[:self.k]
            nbr = np.zeros((self.k, self.node_dim), np.float32)
            mask = np.zeros(self.k, np.float32)
            for j, b in enumerate(nbrs):
                if b in feats:
                    nbr[j] = feats[b]
                    mask[j] = 1.0
            out[aid] = np.concatenate([
                feats[aid], nbr.ravel(), mask, glob,
            ]).astype(np.float32)
        return out

    # ------------------------------------------------------------------ env API
    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._build_topology(obs)
        out = self._augment(obs)
        if isinstance(ret, tuple):
            return (out,) + tuple(ret[1:])
        return out

    def step(self, action_dict):
        ret = self.env.step(action_dict)
        obs, rewards, terminateds, truncateds, infos = _unpack_step(ret)
        out = self._augment(obs)
        return out, rewards, terminateds, truncateds, infos
