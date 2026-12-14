"""Centralized, scene-general TL actor for CoTV.

Instead of one RL agent per intersection, this wrapper exposes a *single*
multi-discrete TL agent that controls up to ``max_tl`` intersections.  Its
observation is built from scene-independent canonical TL features (pressure,
queue, density, speed, distance, phase, yellow, green elapsed), a padded
adjacency matrix and a node mask.  The same policy shape therefore works for
1x1, 1x6 and Dublin (<= max_tl intersections); CAV agents remain unchanged.

Action: MultiDiscrete([2] * max_tl) - binary switch request per TL.  Padded
nodes are masked and ignored.  Reward: sum of the controlled TL rewards (mean
over active TLs), CAV rewards pass through unchanged.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from gymnasium.spaces import Box, MultiDiscrete
from ray.rllib.env import MultiAgentEnv

from .features import (
    build_tl_edge_map,
    build_tl_out_edge_map,
    resolve_tl_ids,
)

TL_AGENT_ID = "tl_global"
# Per-TL canonical features:
#   4 edge slots * [density, speed, queue, dist, present] = 20
#   + pressure, queue_total, phase, yellow, green           = 5
N_FEATURES = 25


def _unpack_step(ret):
    if len(ret) == 5:
        return ret
    if len(ret) == 4:
        obs, rewards, dones, infos = ret
        return obs, rewards, dones, dones, infos
    raise RuntimeError(f"Unexpected env.step return length: {len(ret)}")


class CentralizedTLWrapper(MultiAgentEnv):
    def __init__(self, env, max_tl: int = 10, n_features: int = N_FEATURES,
                 completion_bonus: float = 0.0,
                 unserved_lambda: float = 0.0,
                 terminal_active_penalty: float = 0.0,
                 obs_mode: str = "canonical", raw_dim: int = 64):
        object.__setattr__(self, "env", env)
        super().__init__()
        self.max_tl = int(max_tl)
        self.n_features = int(n_features)
        self.obs_mode = str(obs_mode).strip().lower()
        if self.obs_mode not in {"canonical", "raw"}:
            raise ValueError(f"unknown obs_mode={self.obs_mode}")
        self.raw_dim = int(raw_dim)
        self.completion_bonus = float(completion_bonus)
        self.unserved_lambda = float(unserved_lambda)
        self.terminal_active_penalty = float(terminal_active_penalty)
        self._arrived_seen = set()
        try:
            self._total_veh = int(
                self.env.env_params.additional_params.get("total_veh", 0)
            )
        except Exception:
            self._total_veh = 0
        self._tl_ids = []
        self._edge_map = {}
        self._out_map = {}
        self._adj = np.zeros((self.max_tl, self.max_tl), np.float32)
        self._mask = np.zeros(self.max_tl, np.float32)
        self._w_max = 1.0
        self._target_speed = 15.0
        self._max_edge_len = 1.0

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError("CentralizedTLWrapper.env not set yet")
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return getattr(self.env, "unwrapped", self.env)

    @property
    def observation_space_tl(self):
        per_tl = self.raw_dim if self.obs_mode == "raw" else self.n_features
        dim = self.max_tl * per_tl + self.max_tl * self.max_tl + self.max_tl
        return Box(low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32)

    @property
    def action_space_tl(self):
        return MultiDiscrete([2] * self.max_tl)

    def _build_topology(self, obs) -> None:
        self._tl_ids = resolve_tl_ids(self.env, obs)
        if not self._tl_ids:
            raise RuntimeError("CentralizedTLWrapper found no TL agents")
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
        adj = np.zeros((self.max_tl, self.max_tl), np.float32)
        for a, outs in self._out_map.items():
            if a not in self._tl_ids:
                continue
            ia = self._tl_ids.index(a)
            for b, ins in by_in.items():
                if a == b or b not in self._tl_ids:
                    continue
                if set(outs) & ins:
                    ib = self._tl_ids.index(b)
                    adj[ia, ib] = 1.0
                    adj[ib, ia] = 1.0
        self._adj = adj
        mask = np.zeros(self.max_tl, np.float32)
        mask[:len(self._tl_ids)] = 1.0
        self._mask = mask

    def _tl_features(self, aid: str) -> np.ndarray:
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
            speed = (float(np.mean(speeds)) / self._target_speed
                     if speeds else 0.0)
            dist = (float(np.mean(dists)) if dists else 1.0)
            feats.extend([
                dens, speed, queue / 10.0,
                min(max(dist, 0.0), 1.0), 1.0,
            ])
            total_queue += queue
            total_in += len(vehs)
        try:
            out_ids = [v for e in outs
                       for v in self.env.k.vehicle.get_ids_by_edge(e)]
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
        return np.asarray(feats, np.float32)[:self.n_features]

    def _obs(self, base_obs) -> np.ndarray:
        if self.obs_mode == "raw":
            feats = np.zeros((self.max_tl, self.raw_dim), np.float32)
            for i, aid in enumerate(self._tl_ids[:self.max_tl]):
                if not isinstance(base_obs, dict) or aid not in base_obs:
                    continue
                v = np.asarray(base_obs[aid], np.float32).ravel()
                n = min(v.size, self.raw_dim)
                feats[i, :n] = v[:n]
            return np.concatenate([
                feats.ravel(), self._adj.ravel(), self._mask,
            ]).astype(np.float32)
        return self._canonical_obs()

    def _canonical_obs(self) -> np.ndarray:
        feats = np.zeros((self.max_tl, self.n_features), np.float32)
        for i, aid in enumerate(self._tl_ids[:self.max_tl]):
            feats[i] = self._tl_features(aid)
        return np.concatenate([
            feats.ravel(),
            self._adj.ravel(),
            self._mask,
        ]).astype(np.float32)

    def _tl_action_map(self, action_dict) -> dict:
        action = action_dict.get(TL_AGENT_ID)
        if action is None:
            vals = [0] * self.max_tl
        else:
            vals = list(np.asarray(action).ravel())
        mapped = {}
        for i, aid in enumerate(self._tl_ids[:self.max_tl]):
            mapped[aid] = int(vals[i]) if i < len(vals) else 0
        for k, v in action_dict.items():
            if k != TL_AGENT_ID:
                mapped[k] = v
        return mapped

    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._build_topology(obs)
        self._arrived_seen = set()
        out = {k: v for k, v in obs.items() if k not in self._tl_ids}
        out[TL_AGENT_ID] = self._obs(obs)
        if isinstance(ret, tuple):
            ret = (out,) + tuple(ret[1:])
        else:
            ret = out
        return ret

    def step(self, action_dict):
        mapped = self._tl_action_map(action_dict)
        ret = self.env.step(mapped)
        obs, rewards, terminateds, truncateds, infos = _unpack_step(ret)
        tl_rewards = [float(rewards[a]) for a in self._tl_ids
                      if isinstance(rewards, dict) and a in rewards]
        out_rewards = {
            k: v for k, v in rewards.items() if k not in self._tl_ids
        } if isinstance(rewards, dict) else {}
        out_rewards[TL_AGENT_ID] = (
            float(np.mean(tl_rewards)) if tl_rewards else 0.0
        )
        if self.completion_bonus > 0:
            try:
                arrived = set(
                    str(v) for v in self.env.k.vehicle.get_arrived_ids()
                )
            except Exception:
                arrived = set()
            new_arrivals = len(arrived - self._arrived_seen)
            self._arrived_seen |= arrived
            out_rewards[TL_AGENT_ID] += (
                self.completion_bonus * float(new_arrivals)
            )
            if self.unserved_lambda > 0 and self._total_veh > 0:
                # Pressure reward cannot see vehicles that never entered the
                # network; penalise unserved demand explicitly.
                try:
                    active = len(self.env.k.vehicle.get_ids())
                except Exception:
                    active = 0
                unserved = max(
                    0, self._total_veh - active - len(arrived)
                )
                out_rewards[TL_AGENT_ID] -= (
                    self.unserved_lambda * unserved / float(self._total_veh)
                )
            if (self.terminal_active_penalty > 0
                    and isinstance(terminateds, dict)
                    and terminateds.get("__all__", False)
                    and self._total_veh > 0):
                try:
                    active_now = len(self.env.k.vehicle.get_ids())
                except Exception:
                    active_now = 0
                out_rewards[TL_AGENT_ID] -= (
                    self.terminal_active_penalty
                    * active_now / float(self._total_veh)
                )
        done_all = bool(
            isinstance(terminateds, dict)
            and terminateds.get("__all__", False)
        )
        trunc_all = bool(
            isinstance(truncateds, dict)
            and truncateds.get("__all__", False)
        )
        out_term = {
            k: v for k, v in terminateds.items()
            if k not in self._tl_ids and k != "__all__"
        } if isinstance(terminateds, dict) else {}
        out_trunc = {
            k: v for k, v in truncateds.items()
            if k not in self._tl_ids and k != "__all__"
        } if isinstance(truncateds, dict) else {}
        out_term["__all__"] = done_all
        out_trunc["__all__"] = trunc_all
        out_term[TL_AGENT_ID] = done_all
        out_trunc[TL_AGENT_ID] = trunc_all
        out_obs = {k: v for k, v in obs.items() if k not in self._tl_ids}
        out_obs[TL_AGENT_ID] = self._obs(obs)
        out_infos = {
            k: v for k, v in infos.items() if k not in self._tl_ids
        } if isinstance(infos, dict) else {}
        return out_obs, out_rewards, out_term, out_trunc, out_infos
