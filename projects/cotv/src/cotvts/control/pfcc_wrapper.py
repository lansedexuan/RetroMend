"""PFCC environment wrapper: frozen GA-ACP lookahead + PBRS.

It wraps the plain CoTV environment, so the RL policy/observation structure is
unchanged.  Only TL actions (optional lookahead) and TL rewards (PBRS) differ.

Env vars consumed by ``train_ppo1.py``:
  PFCC=1
  PFCC_CKPT=/abs/path/ga_acp.pt
  PFCC_LOOKAHEAD=1|0
  PFCC_GAMMA=0.999
  PFCC_RISK_LAMBDA=0.5
  PFCC_HISTORY=24
  PFCC_PHI_MODE=reference|cf_action_value
  PFCC_PHI_MAX_COMBOS=64

  # 2026-12-09: training-time prediction augmentation (E3-PredObs).
  PFCC_OBS_AUG=0|1
  PFCC_OBS_AUG_VARIABLE=queue
  PFCC_OBS_AUG_AGG=max
"""
from __future__ import annotations

import os
from collections import deque
from typing import Optional

import numpy as np
from gymnasium.spaces import Box
from ray.rllib.env import MultiAgentEnv

from .features import (
    build_tl_edge_map,
    build_tl_out_edge_map,
    get_real_features,
    resolve_tl_ids,
)
from .ga_acp_runtime import GAACPRuntime
from .mpc import MPCConfig, MPCPlanner
from .pbrs import PBRSState
from .pfcc import PFCCConfig, PFCCController
from .predictor_modes import PredictorModeRuntime
from .risk import RiskMask, RiskMaskConfig


def _unpack_step(ret):
    if len(ret) == 5:
        return ret, 5
    if len(ret) == 4:
        obs, rewards, dones, infos = ret
        return (obs, rewards, dones, dones, infos), 4
    raise RuntimeError(f"Unexpected env.step return length: {len(ret)}")


class PFCCWrapper(MultiAgentEnv):
    def __init__(
        self,
        env,
        ckpt_path: Optional[str] = None,
        runtime: Optional[GAACPRuntime] = None,
        lookahead: bool = True,
        pbrs: bool = True,
        gamma: float = 0.999,
        risk_lambda: float = 0.5,
        history_len: int = 24,
        frame_skip: int = 2,
        min_green_steps: int = 10,
        max_green_steps: int = 30,
        lookahead_margin: float = 0.0,
        queue_agg: str = "max",
        potential_agg: str = "mean",
        queue_calibration: str = "calibrated",
        phi_scale: float = 1.0,
        phi_mode: str = "reference",
        phi_variable: str = "queue",
        phi_max_combos: int = 64,
        risk_mask: bool = False,
        risk_calib: Optional[str] = None,
        risk_threshold_quantile: float = 0.6,
        risk_alpha: float = 0.2,
        num_observed: Optional[int] = None,
        mpc: bool = False,
        mpc_margin: float = 0.0,
        mpc_risk_lambda: float = 0.0,
        mpc_plan_every: int = 6,
        mpc_switch_frames: str = "0,3,6,9",
        obs_aug: bool = False,
        obs_aug_variable: str = "queue",
        obs_aug_agg: str = "max",
        obs_aug_action: str = "policy",
        reward_delay_lambda: float = 0.0,
    ):
        object.__setattr__(self, "env", env)
        super().__init__()
        if runtime is None:
            ckpt_path = ckpt_path or os.getenv("PFCC_CKPT")
            if not ckpt_path:
                raise ValueError("PFCCWrapper needs ckpt_path/PFCC_CKPT")
            runtime = GAACPRuntime(
                ckpt_path,
                device=os.getenv("PFCC_DEVICE") or None,
                calibrate_queue=(str(queue_calibration).lower() != "raw"),
            )
        pred_mode = os.getenv("PFCC_PRED_MODE", "real").strip().lower()
        if pred_mode != "real":
            runtime = PredictorModeRuntime(runtime, mode=pred_mode)
        self.runtime = runtime
        self.controller = PFCCController(
            runtime, PFCCConfig(
                risk_lambda=float(risk_lambda), gamma=float(gamma),
                lookahead_margin=float(lookahead_margin),
                queue_agg=str(queue_agg),
                potential_agg=str(potential_agg),
            )
        )
        self.lookahead = bool(lookahead)
        self.pbrs = bool(pbrs)
        self.risk_mask = bool(risk_mask)
        if self.risk_mask and self.lookahead:
            raise ValueError(
                "PFCC_RISK_MASK=1 cannot be combined with PFCC_LOOKAHEAD=1; "
                "run the mask-only ablation"
            )
        self.risk = None
        if self.risk_mask:
            if not risk_calib:
                raise ValueError(
                    "PFCC_RISK_MASK=1 requires PFCC_RISK_CALIB=<train npz>"
                )
            self.risk = RiskMask.from_npz(
                self.runtime, str(risk_calib),
                RiskMaskConfig(
                    alpha=float(risk_alpha),
                    threshold_quantile=float(risk_threshold_quantile),
                    max_green_steps=int(max_green_steps),
                ),
            )
        self.mpc = None
        if mpc:
            if self.lookahead or self.risk_mask:
                raise ValueError(
                    "PFCC_MPC=1 is exclusive with LOOKAHEAD/RISK_MASK"
                )
            frames = tuple(
                int(x) for x in str(mpc_switch_frames).split(",") if
                str(x).strip()
            )
            self.mpc = MPCPlanner(
                self.runtime,
                MPCConfig(
                    horizon=int(self.runtime.config.horizon),
                    switch_frames=frames,
                    plan_every=max(1, int(mpc_plan_every)),
                    margin=float(mpc_margin),
                    risk_lambda=float(mpc_risk_lambda),
                ),
            )
        self.phi_mode = str(phi_mode).strip().lower()
        if self.phi_mode not in {"reference", "cf_action_value"}:
            raise ValueError(f"unknown PFCC_PHI_MODE={phi_mode}")
        self.phi_variable = str(phi_variable).strip().lower()
        if self.phi_variable not in {"queue", "speed", "density", "pressure"}:
            raise ValueError(f"unknown PFCC_PHI_VARIABLE={phi_variable}")
        self.phi_max_combos = max(2, int(phi_max_combos))
        if os.getenv("PFCC_DEBUG") == "1":
            print(f"[PFCCWrapper] lookahead={self.lookahead} pbrs={self.pbrs} "
                  f"queue_agg={queue_agg} potential_agg={potential_agg} "
                  f"phi_scale={phi_scale} phi_mode={self.phi_mode} "
                  f"phi_var={self.phi_variable} "
                  f"env_phi={os.getenv('PFCC_PHI_AGG')} "
                  f"env_ckpt={os.getenv('PFCC_CKPT')}", flush=True)
        self.gamma = float(gamma)
        self.history_len = int(history_len)
        self.frame_skip = max(1, int(frame_skip))
        self.min_green_steps = max(0, int(min_green_steps))
        self.max_green_steps = max(self.min_green_steps, int(max_green_steps))
        self.phi_scale = float(phi_scale)
        self._step_count = 0
        self._last_switch: dict = {}
        self._aids: list[str] = []
        self._hist: dict = {}
        self._pbrs: list[PBRSState] = []
        self._stats = {
            "decisions": 0,
            "overrides": 0,
            "switch_overrides": 0,
            "policy_switches": 0,
            "add_switch": 0,
            "block_switch": 0,
            "min_green_blocked": 0,
            "max_green_forced": 0,
            "risk_blocked": 0,
            "risk_forced": 0,
            "risk_mean": 0.0,
            "mpc_plans": 0,
            "mpc_switches": 0,
            "mpc_holds": 0,
            "mpc_forced": 0,
        }
        self._edge_map: dict = {}
        self._num_local_edges = 0
        self._c_per_agent = int(runtime.config.c_per_tl)
        self.num_observed = int(
            num_observed if num_observed is not None
            else getattr(env, "num_observed", 1)
        )
        self.obs_aug = bool(obs_aug)
        self.obs_aug_variable = str(obs_aug_variable).strip().lower()
        self.obs_aug_agg = str(obs_aug_agg).strip().lower()
        self.obs_aug_action = str(obs_aug_action).strip().lower()
        if self.obs_aug and self.obs_aug_variable not in {
            "queue", "density", "speed", "dist"
        }:
            raise ValueError(
                f"unknown PFCC_OBS_AUG_VARIABLE={self.obs_aug_variable}"
            )
        if self.obs_aug_action not in {"policy", "reference"}:
            raise ValueError(
                f"unknown PFCC_OBS_AUG_ACTION={self.obs_aug_action}"
            )
        self._obs_aug_cache: Optional[np.ndarray] = None
        self.reward_delay_lambda = float(reward_delay_lambda)

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError("PFCCWrapper.env not set yet")
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return getattr(self.env, "unwrapped", self.env)

    @property
    def observation_space_tl(self):
        base = self.env.observation_space_tl
        if not self.obs_aug:
            return base
        n_aug = int(self.runtime.config.horizon)
        base_shape = tuple(getattr(base, "shape", ()))
        base_low = np.broadcast_to(
            np.asarray(base.low, dtype=np.float32), base_shape
        ).ravel()
        base_high = np.broadcast_to(
            np.asarray(base.high, dtype=np.float32), base_shape
        ).ravel()
        low = np.concatenate(
            [base_low, np.full(n_aug, -np.inf, dtype=np.float32)]
        )
        high = np.concatenate(
            [base_high, np.full(n_aug, np.inf, dtype=np.float32)]
        )
        return Box(low=low, high=high, dtype=np.float32)

    def _init_state(self, obs) -> None:
        self._aids = resolve_tl_ids(self.env, obs)
        if not self._aids:
            raise RuntimeError("PFCCWrapper found no TL agents")
        if len(self._aids) != self.runtime.config.n_tl:
            raise ValueError(
                f"TL count {len(self._aids)} != GA-ACP n_tl="
                f"{self.runtime.config.n_tl}"
            )
        self._edge_map = build_tl_edge_map(self.env, self._aids)
        self._edge_map_out = build_tl_out_edge_map(
            self.env, self._aids, self._edge_map
        )
        self._num_local_edges = int(
            getattr(self.env, "num_local_edges", 0)
            or max(len(v) for v in self._edge_map.values())
        )
        if self.phi_variable == "pressure" and not self._edge_map_out:
            raise ValueError(
                "PFCC_PHI_VARIABLE=pressure requires a grid TL out-edge map; "
                "this network does not provide one"
            )
        feat = self._features()
        self._assert_feature_contract(feat)
        cpa = self._c_per_agent
        self._hist = {
            aid: deque(
                [feat[i * cpa:(i + 1) * cpa].copy()
                 for _ in range(self.history_len)],
                maxlen=self.history_len,
            )
            for i, aid in enumerate(self._aids)
        }
        self._pbrs = [PBRSState(self.gamma) for _ in self._aids]
        self._mpc_pending = {aid: None for aid in self._aids}
        self._mpc_last_plan = -10**9
        self._stats = {
            "decisions": 0,
            "overrides": 0,
            "switch_overrides": 0,
            "policy_switches": 0,
            "add_switch": 0,
            "block_switch": 0,
            "min_green_blocked": 0,
            "max_green_forced": 0,
            "risk_blocked": 0,
            "risk_forced": 0,
            "risk_mean": 0.0,
            "mpc_plans": 0,
            "mpc_switches": 0,
            "mpc_holds": 0,
            "mpc_forced": 0,
        }
        self._step_count = 0
        self._last_switch = {
            aid: -self.min_green_steps for aid in self._aids
        }
        self._phi_prev = (
            self._potentials(self._history_matrix()) if self.pbrs else None
        )

    def _features(self) -> np.ndarray:
        return get_real_features(
            self.env, self._aids, self._edge_map,
            self._num_local_edges, self._c_per_agent,
            num_observed=self.num_observed,
        )

    def _assert_feature_contract(self, feat: np.ndarray) -> None:
        """Fail fast if the runtime layout differs from the ckpt contract."""
        n_tl = len(self._aids)
        if int(feat.size) != self._c_per_agent * n_tl:
            raise ValueError(
                f"feature size {feat.size} != c_per_agent "
                f"{self._c_per_agent} * n_tl {n_tl}"
            )
        meta = getattr(self.runtime, "meta", {}) or {}
        if not meta.get("feature_version"):
            print("[PFCCWrapper][WARN] legacy ckpt without feature contract; "
                  "layout is only checked by shape.", flush=True)
            return
        if int(meta.get("C", feat.size)) != int(feat.size):
            raise ValueError(
                f"feature C {feat.size} != ckpt C {meta.get('C')}"
            )
        if meta.get("tl_ids"):
            expected = [x for x in str(meta["tl_ids"]).split(",") if x]
            if expected and expected != list(self._aids):
                raise ValueError(
                    f"TL order mismatch: runtime={self._aids} "
                    f"ckpt={expected}"
                )
        if (meta.get("num_local_edges") is not None
                and int(meta["num_local_edges"]) != self._num_local_edges):
            raise ValueError(
                f"num_local_edges runtime={self._num_local_edges} "
                f"ckpt={meta['num_local_edges']}"
            )
        if (meta.get("num_observed") is not None
                and int(meta["num_observed"]) != self.num_observed):
            raise ValueError(
                f"num_observed runtime={self.num_observed} "
                f"ckpt={meta['num_observed']}"
            )
        if meta.get("phase") is not None:
            expected_c = 4 * self._num_local_edges + int(bool(meta["phase"]))
            if expected_c != self._c_per_agent:
                raise ValueError(
                    f"c_per_agent {self._c_per_agent} != layout "
                    f"4*edges+phase={expected_c}"
                )

    def _history_matrix(self) -> np.ndarray:
        rows = []
        for t in range(self.history_len):
            rows.append(np.concatenate(
                [self._hist[aid][t] for aid in self._aids]
            ))
        return np.stack(rows, axis=0).astype(np.float32)

    def _compute_obs_aug(self, action_dict) -> np.ndarray:
        """Predict future queue/density/speed series for obs augmentation.

        Returns ``[H, n_tl]`` (one value per horizon and TL), scaled by 1/10
        so it stays in the same order of magnitude as the base features.
        """
        hist = self._history_matrix()
        h = int(self.runtime.config.horizon)
        acts = np.zeros(
            (1, h, int(self.runtime.config.n_actions)), dtype=np.float32
        )
        if self.obs_aug_action == "policy":
            vec = self._action_vector(action_dict)
            acts[0, 0, :] = vec
        # The CF predictor was trained with CAV acceleration fixed at zero.
        acts[:, :, -1] = 0.0
        mean, _ = self.runtime.predict(hist[None], acts)
        series = self.runtime._variable_series(
            mean, self.obs_aug_variable, queue_agg=self.obs_aug_agg
        )[0]  # [H, n_tl]
        return (series / 10.0).astype(np.float32)

    def _augment_obs(self, obs):
        if not self.obs_aug or self._obs_aug_cache is None:
            return obs
        if not isinstance(obs, dict):
            return obs
        out = dict(obs)
        for i, aid in enumerate(self._aids):
            if aid not in out:
                continue
            base = np.asarray(out[aid], dtype=np.float32).ravel()
            out[aid] = np.concatenate(
                [base, self._obs_aug_cache[:, i]]
            ).astype(np.float32)
        return out

    def _action_vector(self, action_dict) -> np.ndarray:
        tl_set = set(self._aids)
        vec = []
        for aid in self._aids:
            a = action_dict.get(aid, 0)
            try:
                flag = 1.0 if float(np.asarray(a).ravel()[0]) > 0.0 else 0.0
            except Exception:
                flag = 0.0
            vec.append(flag)
        cav = []
        for k, a in action_dict.items():
            if k in tl_set:
                continue
            try:
                cav.append(float(np.asarray(a).ravel()[0]))
            except Exception:
                continue
        vec.append(float(np.mean(cav)) if cav else 0.0)
        vec = np.asarray(vec, dtype=np.float32)
        if len(vec) != self.runtime.config.n_actions:
            raise ValueError(
                f"action vector dim {len(vec)} != GA-ACP n_actions="
                f"{self.runtime.config.n_actions}"
            )
        return vec

    def _switch_allowed(self, aid: str, idx: int) -> bool:
        try:
            yellow = getattr(self.env, "currently_yellow", None)
            if yellow is not None and int(yellow[idx]) == 1:
                return False
        except Exception:
            pass
        return (self._step_count - self._last_switch.get(aid, -10**9)
                >= self.min_green_steps)

    def _reference_action(self) -> np.ndarray:
        # State-only reference: hold every TL phase, zero CAV acceleration.
        return np.zeros(self.runtime.config.n_actions, dtype=np.float32)

    def _candidate_actions(self) -> np.ndarray:
        """Candidate TL action vectors for the state-only CF potential.

        Enumerates all joint hold/switch combinations while the CAV dimension
        stays at zero.  If the joint space exceeds ``phi_max_combos`` (e.g.
        Dublin's 10 TLs), fall back to coordinate-wise counterfactuals: one
        hold and one switch variant per TL, with the other TLs held.
        """
        n_tl = len(self._aids)
        n_act = int(self.runtime.config.n_actions)
        total = 1 << n_tl
        if total <= self.phi_max_combos:
            idx = np.arange(total, dtype=np.int64)[:, None]
            bits = (idx >> np.arange(n_tl, dtype=np.int64)[None, :]) & 1
        else:
            bits = np.zeros((2 * n_tl, n_tl), dtype=np.int64)
            ii = np.arange(n_tl)
            bits[2 * ii + 1, ii] = 1
        vec = np.zeros((bits.shape[0], n_act), dtype=np.float32)
        vec[:, :n_tl] = bits.astype(np.float32)
        return vec

    def _reward_w_max(self) -> float:
        """Normalization used by CoTV's TL reward (counts / w_max)."""
        net_params = getattr(self.env, "net_params", None)
        try:
            ga = net_params.additional_params["grid_array"]
            max_dist = max(
                float(ga["short_length"]),
                float(ga["long_length"]),
                float(ga["inner_length"]),
            )
        except Exception as exc:
            raise RuntimeError(
                "PFCC_PHI_VARIABLE=pressure requires the CoTV grid_array "
                "parameters to reproduce the reward normalization"
            ) from exc
        return max_dist / 7.5

    def _current_pressure(self) -> np.ndarray:
        """CoTV TL reward per intersection: out_traffic - in_traffic.

        Vehicle counts are normalized by ``w_max`` exactly as in
        ``CoTV.compute_reward``, so the potential is in the same units as the
        reward it shapes (the earlier queue proxy was not).
        """
        w_max = self._reward_w_max()
        vals = []
        for aid in self._aids:
            ins = self._edge_map.get(aid, [])
            outs = self._edge_map_out.get(aid, [])
            if not outs:
                raise RuntimeError(f"no out-edge map for TL {aid}")
            inc = sum(
                len(self.env.k.vehicle.get_ids_by_edge(e)) for e in ins
            ) / w_max
            out = sum(
                len(self.env.k.vehicle.get_ids_by_edge(e)) for e in outs
            ) / w_max
            vals.append(float(out - inc))
        return np.asarray(vals, dtype=np.float32)

    def _potentials(self, hist: np.ndarray,
                    action: Optional[np.ndarray] = None) -> np.ndarray:
        agg = self.controller.config.potential_agg
        if self.phi_variable == "pressure":
            # CoTV reward is negative pressure; the potential is the same
            # quantity, so PBRS no longer optimises a queue proxy.
            return self.phi_scale * self._current_pressure()
        if self.phi_mode == "cf_action_value":
            # Phi_i(s) = max_a -queue_i(s, a) = -min_a queue_i(s, a).
            # The candidate set is fixed, so Phi depends on state only and the
            # PBRS policy-invariance guarantee is preserved.
            cand = self._candidate_actions()
            b = cand.shape[0]
            x = np.repeat(
                np.asarray(hist, dtype=np.float32)[None], b, axis=0
            )
            # Counterfactual protocol: intervene at the current step, then
            # hold.  Repeating "switch" over the horizon is physically wrong
            # and out of distribution for the paired CF data.
            actions = np.zeros(
                (b, self.runtime.config.horizon,
                 self.runtime.config.n_actions),
                dtype=np.float32,
            )
            actions[:, 0, :] = cand
            per_tl = self.runtime.congestion_potential_per_tl(
                x, actions, queue_agg=agg, variable=self.phi_variable
            )
            return (self.phi_scale * per_tl.max(axis=0)).astype(np.float32)
        if action is None:
            action = self._reference_action()
        actions = np.repeat(
            action[None, None, :], self.runtime.config.horizon, axis=1
        )
        return self.phi_scale * self.runtime.congestion_potential_per_tl(
            hist[None], actions, queue_agg=agg,
            variable=self.phi_variable,
        )[0]

    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        obs = ret[0] if isinstance(ret, tuple) else ret
        self._init_state(obs)
        if self.obs_aug:
            self._obs_aug_cache = self._compute_obs_aug({})
            obs = self._augment_obs(obs)
            if isinstance(ret, tuple):
                ret = (obs,) + tuple(ret[1:])
            else:
                ret = obs
        return ret

    def get_stats(self) -> dict:
        """Return lookahead counters for the current episode."""
        return dict(self._stats)

    def step(self, action_dict):
        action_dict = dict(action_dict)
        hist = self._history_matrix()
        base_vec = self._action_vector(action_dict)
        if os.getenv("PFCC_DEBUG") == "1" and self._step_count < 20:
            print(f"[PFCC][debug] step={self._step_count} "
                  f"base_vec={base_vec.tolist()} action_dict={action_dict} "
                  f"direction={getattr(self.env, 'direction', None)} "
                  f"yellow={getattr(self.env, 'currently_yellow', None)}")

        if self.mpc is not None:
            plan_frame = self._step_count // max(1, self.frame_skip)
            if (plan_frame - self._mpc_last_plan
                    >= self.mpc.config.plan_every):
                frames = self.mpc.plan_all(hist, len(self._aids))
                h = int(self.runtime.config.horizon)
                for aid, k in zip(self._aids, frames):
                    self._mpc_pending[aid] = (
                        None if int(k) >= h
                        else int(k) * self.frame_skip
                    )
                self._mpc_last_plan = plan_frame
                self._stats["mpc_plans"] += 1
            for i, aid in enumerate(self._aids):
                pending = self._mpc_pending.get(aid)
                chosen = 0
                if pending is not None:
                    if pending <= 0:
                        chosen = 1
                        self._mpc_pending[aid] = None
                        self._stats["mpc_switches"] += 1
                    else:
                        self._mpc_pending[aid] = pending - 1
                        self._stats["mpc_holds"] += 1
                allowed = self._switch_allowed(aid, i)
                if chosen == 1 and not allowed:
                    chosen = 0
                    self._mpc_pending[aid] = 0  # retry next env step
                if (chosen == 0 and allowed
                        and (self._step_count
                             - self._last_switch.get(aid, -10**9)
                             >= self.max_green_steps)):
                    chosen = 1
                    self._mpc_pending[aid] = None
                    self._stats["mpc_forced"] += 1
                if chosen == 1:
                    self._last_switch[aid] = self._step_count
                action_dict[aid] = chosen

        if self.risk_mask and self.risk is not None:
            # Mask only changes the TL switch decision; CAV actions and the
            # observation layout are untouched.
            risk = self.risk.risk_upper(self.runtime, hist)
            self._stats["risk_mean"] = (
                self._stats["risk_mean"] * self._step_count
                + float(np.mean(risk))
            ) / (self._step_count + 1)
            for i, aid in enumerate(self._aids):
                base_choice = int(round(float(base_vec[i])))
                chosen = base_choice
                allowed = self._switch_allowed(aid, i)
                if (base_choice == 1 and allowed
                        and self.risk.should_block_switch(i,
                                                          float(risk[i]))):
                    chosen = 0
                    self._stats["risk_blocked"] += 1
                elif (base_choice == 0 and allowed
                      and (self._step_count
                           - self._last_switch.get(aid, -10**9)
                           >= self.max_green_steps)):
                    # Liveness fallback: never hold beyond max green.
                    chosen = 1
                    self._stats["risk_forced"] += 1
                if chosen == 1:
                    self._last_switch[aid] = self._step_count
                action_dict[aid] = chosen

        # Make planner decisions on the same 2 s frame grid as the training
        # data; otherwise the policy is overridden every 1 s.
        act_update = ((self._step_count + 1) % self.frame_skip == 0)
        if self.lookahead:
            if act_update:
                vec = self.controller.select_signal_actions(
                    hist, base_vec, n_tl=len(self._aids)
                )
                for i, aid in enumerate(self._aids):
                    base_choice = int(round(float(base_vec[i])))
                    chosen = int(round(float(vec[i])))
                    self._stats["decisions"] += 1
                    if base_choice == 1:
                        self._stats["policy_switches"] += 1
                    if chosen == 1:
                        self._stats["switch_overrides"] += 1
                        if not self._switch_allowed(aid, i):
                            self._stats["min_green_blocked"] += 1
                            chosen = 0
                    if chosen == 1:
                        self._last_switch[aid] = self._step_count
                    # A planner that always prefers "hold" would freeze the
                    # signal.  Enforce a maximum green and fall back to the
                    # policy's switch request (or switch) when it expires.
                    if (chosen == 0
                            and self.max_green_steps > 0
                            and (self._step_count
                                 - self._last_switch.get(aid, -10**9)
                                 >= self.max_green_steps)
                            and self._switch_allowed(aid, i)):
                        chosen = 1
                        self._stats["max_green_forced"] += 1
                        self._last_switch[aid] = self._step_count
                    if chosen != base_choice:
                        self._stats["overrides"] += 1
                        if chosen == 1:
                            self._stats["add_switch"] += 1
                        else:
                            self._stats["block_switch"] += 1
                    action_dict[aid] = chosen
            else:
                # Between planner decisions keep the policy's action.  CoTV's
                # policy requests a switch almost every second; forcing hold
                # on off-frames halves the effective switching rate and
                # changes the state distribution the planner was trained on.
                # Min-green is enforced when the planner itself chooses.
                pass

        phi_before = self._phi_prev

        ret = self.env.step(action_dict)
        unpacked, n_out = _unpack_step(ret)
        obs, rewards, terminateds, truncateds, infos = unpacked

        if self.reward_delay_lambda > 0:
            # Training-time reward alignment: penalise mean waiting time on
            # each TL's incoming edges.  This changes the learned objective,
            # unlike a post-hoc action mask; PPO still stores the executed
            # action/reward pair, so policy gradients remain valid.
            for aid in self._aids:
                if not isinstance(rewards, dict) or aid not in rewards:
                    continue
                waits = []
                for edge in self._edge_map.get(aid, []):
                    try:
                        vids = self.env.k.vehicle.get_ids_by_edge(edge)
                    except Exception:
                        vids = []
                    for vid in vids:
                        try:
                            waits.append(float(
                                self.env.k.vehicle.get_waiting_time(vid)
                            ))
                        except Exception:
                            pass
                if waits:
                    rewards[aid] = float(rewards[aid]) - (
                        self.reward_delay_lambda
                        * float(np.mean(waits)) / 10.0
                    )

        self._step_count += 1
        update_frame = (self._step_count % self.frame_skip == 0)
        if update_frame:
            feat = self._features()
            cpa = self._c_per_agent
            for i, aid in enumerate(self._aids):
                self._hist[aid].append(feat[i * cpa:(i + 1) * cpa].copy())
            if self.obs_aug:
                self._obs_aug_cache = self._compute_obs_aug(action_dict)

        if self.pbrs and update_frame:
            hist_next = self._history_matrix()
            phi_after = self._potentials(hist_next)
            self._phi_prev = phi_after
            if os.getenv("PFCC_DEBUG") == "1" and self._step_count < 8:
                with open("/tmp/pfcc_debug.txt", "a") as f:
                    f.write(f"step={self._step_count} before={phi_before} "
                            f"after={phi_after}\n")
            if os.getenv("PFCC_DEBUG") == "1" and self._step_count < 8:
                print(f"[PFCC][debug] step={self._step_count} "
                      f"phi_before={phi_before} phi_after={phi_after}")
            # PBRS is applied once per frame_skip env steps, so the discount
            # over that interval is gamma**frame_skip, not gamma.
            gamma_eff = self.gamma ** self.frame_skip
            terminal_all = bool(
                isinstance(terminateds, dict)
                and terminateds.get("__all__", False)
            )
            for i, aid in enumerate(self._aids):
                if isinstance(rewards, dict) and aid in rewards:
                    phi_next = 0.0 if (
                        terminal_all
                        or (isinstance(terminateds, dict)
                            and bool(terminateds.get(aid, False)))
                    ) else float(phi_after[i])
                    rewards[aid] = float(rewards[aid]) + (
                        gamma_eff * phi_next - float(phi_before[i])
                    )

        if self.obs_aug:
            obs = self._augment_obs(obs)
        if n_out == 5:
            return obs, rewards, terminateds, truncateds, infos
        return obs, rewards, terminateds, infos
