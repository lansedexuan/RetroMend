#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
独立的 iTransformer 离线采集 / 训练 / 评估脚本

  1) collect：从 CoTV/SUMO 环境滚动采样 (X,Y) 序列窗口
  2) train  ：用 ITransformer + RevIN 做监督训练，保存 ckpt
  3) eval   ：在离线数据上评估预测误差，输出类似 getResults 的日志，并写 csv

"""

import os
import glob
import sys
import time
import random
import argparse
from collections import deque
from importlib.machinery import SourceFileLoader
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# 让 `src/` 下的新代码可在本脚本中导入（P0 起 dataset.py 是唯一窗口实现）
_ROOT_FOR_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_ROOT_FOR_SRC, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from cotvts.predictors.dataset import (
    make_action_windows,
    make_windows_from_trajectories,
)

# ========= 按你的工程实际路径改一下这里的 import =========
# iTransformer.py 在 flow/flow/envs/multiagent/iTransformer.py，
# python 包导入路径一般是 flow.envs.multiagent.iTransformer
from flow.envs.multiagent.iTransformer import ITransformer, RevIN
from flow.utils.registry import make_create_env


# =========================================================
# 工程根目录 & flow_params 加载
# =========================================================

def _proj_root():
    """
    在工程的 evaluation/ 目录下：
        <proj_root>/
          flow/
          evaluation/
            its_offline_predictor.py
    """
    here = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(here))


def _load_flow_params_from_any(exp: str):
    """
    不依赖包导入:
    - exp 是点号路径: flow.examples.exp_configs.rl.multiagent.CoTV_grid
    - exp 是裸名: CoTV_grid
    - exp 直接是某个 xxx.py
    返回模块中的 flow_params
    """
    root = _proj_root()

    # 1) 用户直接给了 .py
    if exp.endswith(".py"):
        exp_file = exp if os.path.isabs(exp) else os.path.join(root, exp)
        if not os.path.isfile(exp_file):
            raise FileNotFoundError(f"exp file not found: {exp_file}")
        mod = SourceFileLoader(os.path.splitext(os.path.basename(exp_file))[0], exp_file).load_module()
        fp = getattr(mod, "flow_params", None)
        if fp is None:
            raise RuntimeError(f"'flow_params' not found in {exp_file}")
        return fp

    # 2) 点号路径 → 文件路径
    if "." in exp:
        rel_path = exp.replace(".", "/") + ".py"
        exp_file = os.path.join(root, rel_path)
        if os.path.isfile(exp_file):
            mod = SourceFileLoader(os.path.splitext(os.path.basename(exp_file))[0], exp_file).load_module()
            fp = getattr(mod, "flow_params", None)
            if fp is None:
                raise RuntimeError(f"'flow_params' not found in {exp_file}")
            return fp
        # 失败则降级到裸名搜索

    # 3) 裸名搜索
    patt = os.path.join(root, "**", f"{exp}.py")
    matches = glob.glob(patt, recursive=True)
    if not matches:
        raise FileNotFoundError(f"Cannot locate '{exp}.py' under project: {root}")
    exp_file = matches[0]
    mod = SourceFileLoader(os.path.splitext(os.path.basename(exp_file))[0], exp_file).load_module()
    fp = getattr(mod, "flow_params", None)
    if fp is None:
        raise RuntimeError(f"'flow_params' not found in {exp_file}")
    return fp


# =========================================================
# 特征提取：对齐你 wrapper 里的 _get_real_features
# =========================================================

def _resolve_tl_ids(env, obs) -> list:
    """Return TL agent ids present in the current observation dict.

    Works for the grid environments (center0/center1/...) and is best-effort
    for Dublin (junction ids from the SUMO network).
    """
    tl_ids = []
    try:
        tl_ids = [str(t) for t in env.k.traffic_light.get_ids() if str(t) in obs]
    except Exception:
        tl_ids = []
    if not tl_ids:
        tl_ids = sorted([str(k) for k in obs if "center" in str(k)])
    if not tl_ids:
        tl_ids = sorted([str(k) for k in obs if "." not in str(k)])
    if not tl_ids:
        tl_ids = sorted([str(k) for k in obs])
    return tl_ids


def _build_tl_edge_map(env, tl_ids) -> dict:
    """Build ``{tl_id: [edge_id, ...]}`` with a *fixed* edge order.

    P0-4: the old code indexed ``node_mapping`` by parsing ``"center<k>"`` and
    then sorted lanes by density, which changes token identity over time. This
    helper keeps the network order and supports both grid and SumoNetwork.
    """
    mapping = getattr(env, "mapping_inc", None)
    if isinstance(mapping, dict):
        raw = mapping
    else:
        nm = getattr(env.network, "node_mapping", None)
        if isinstance(nm, dict):
            raw = nm
        elif isinstance(nm, (list, tuple)) and len(nm) > 0 and all(
            isinstance(x, (list, tuple)) and len(x) == 2 for x in nm
        ):
            # TrafficLightGridNetwork.node_mapping -> [("center0", [edges]), ...]
            raw = {k: v for k, v in nm}
        elif isinstance(nm, (list, tuple)) and len(nm) == 4 and isinstance(nm[0], dict):
            # SumoNetwork.node_mapping -> (mapping_inc, num_max, mapping_out, num_out_max)
            raw = nm[0]
        else:
            raise RuntimeError(
                "Cannot interpret env.network.node_mapping for TL edge mapping; "
                "expected grid list, SumoNetwork 4-tuple, or dict."
            )

    try:
        edge_set = set(env.k.network.get_edge_list())
    except Exception:
        edge_set = set()

    def _normalize_edge(name):
        name = str(name)
        if not edge_set or name in edge_set:
            return name
        # SumoNetwork mapping_inc contains lane ids; strip the lane suffix.
        candidate = name.rsplit("_", 1)[0]
        return candidate if candidate in edge_set else name

    edge_map = {}
    for tl in tl_ids:
        edges = raw.get(tl, raw.get(str(tl), []))
        seen = set()
        deduped = []
        for e in edges:
            name = _normalize_edge(e)
            if name not in seen:
                seen.add(name)
                deduped.append(name)
        edge_map[str(tl)] = deduped

    if not any(edge_map.values()):
        raise RuntimeError(
            f"TL edge map is empty for tl_ids={tl_ids}; check network.node_mapping."
        )
    return edge_map


def _signal_phase_value(env, aid) -> float:
    """Normalized signal state; parse CoTV's actual state, not program index."""
    try:
        state = str(env.k.traffic_light.get_state(str(aid)))
        low = state.lower()
        if low:
            yellow = 1.0 if "y" in low else 0.0
            # "GrGr"/"yryr" -> direction 0; "rGrG"/"ryry" -> direction 1.
            direction = 0.0 if low[0] in ("g", "y") else 1.0
            return float((direction + 0.5 * yellow) / 1.5)
    except Exception:
        pass
    try:
        i = int(str(aid).split("center")[-1])
        return float(
            (float(env.direction[i]) + 0.5 * float(env.currently_yellow[i]))
            / 1.5
        )
    except Exception:
        pass
    try:
        return max(0.0, min(float(env.k.traffic_light.get_phase(str(aid))) / 10.0,
                            1.0))
    except Exception:
        return 0.0


def get_real_features(env, tl_ids, edge_map, num_local_edges: int,
                      queue_thresh_m: float = 10.0,
                      c_per_agent: Optional[int] = None,
                      num_observed: Optional[int] = None) -> np.ndarray:
    """Extract per-TL features ``[dens, speed, queue, dist]`` per incoming edge.

    Returns a flat vector of shape ``(len(tl_ids) * 4 * num_local_edges,)``
    (or one extra phase scalar per TL when ``c_per_agent`` allocates it).

    Fixes vs the old implementation:
      * nearest-M vehicles: ``position`` is distance from the edge start, so the
        vehicles closest to the intersection have the LARGEST position;
      * no density-based lane sorting (token identity is fixed by network order);
      * variable-length intersections are zero-padded to ``num_local_edges``.
    """
    M = int(num_observed if num_observed is not None
            else getattr(env, "num_observed", 1))
    out = []

    for aid in tl_ids:
        in_edges = edge_map.get(str(aid), [])[:num_local_edges]
        lane_feats = []

        for edge in in_edges:
            try:
                vehs = env.k.vehicle.get_ids_by_edge(edge)
            except Exception:
                vehs = []

            try:
                edge_len = float(env.k.network.edge_length(edge))
            except Exception:
                edge_len = 0.0

            dens = float(len(vehs))

            # Closest to the intersection first (largest position on incoming edge).
            vehs_sorted = sorted(
                vehs,
                key=lambda vid: env.k.vehicle.get_position(vid),
                reverse=True,
            )[:M]

            if vehs_sorted:
                speeds = [env.k.vehicle.get_speed(vid) for vid in vehs_sorted]
                sp = float(np.mean(speeds))
            else:
                sp = 0.0

            if vehs_sorted and edge_len > 1e-6:
                dists = [edge_len - env.k.vehicle.get_position(vid) for vid in vehs_sorted]
                dist_mean = float(np.mean(dists))
                flags = (np.asarray(dists) < queue_thresh_m).astype(np.float32)
                queue_len = float(flags.sum())
            else:
                dist_mean = edge_len if edge_len > 0 else 0.0
                queue_len = 0.0

            lane_feats.append((dens, sp, queue_len, dist_mean))

        # Fixed-length padding; do NOT sort by density.
        while len(lane_feats) < num_local_edges:
            lane_feats.append((0.0, 0.0, 0.0, 0.0))

        tl_vec = []
        for (dens, sp, q, dist) in lane_feats:
            tl_vec += [dens, sp, q, dist]

        cpa = int(c_per_agent or 4 * num_local_edges)
        if len(tl_vec) < cpa and cpa > 4 * num_local_edges:
            tl_vec.append(_signal_phase_value(env, aid))
        if len(tl_vec) < cpa:
            tl_vec += [0.0] * (cpa - len(tl_vec))
        out.append(np.asarray(tl_vec[:cpa], dtype=np.float32))

    return np.concatenate(out, axis=0).astype(np.float32)


# =========================================================
# 1) 采集 (X,Y) 窗口（collect）
# =========================================================

def _sample_actions(env, obs, tl_ids_set):
    """Sample a valid action per agent type (P0-7 fix).

    The old code fell back to ``env.action_space.sample()`` (a single
    ``Discrete(2**num_tl)``) and sent the same integer to every TL and CAV.
    Here TL and CAV spaces are sampled separately.
    """
    act_tl = getattr(env, "action_space_tl", None)
    act_av = getattr(env, "action_space_av", None)
    if act_tl is None or act_av is None:
        raise RuntimeError(
            "CoTV action_space_tl/action_space_av not found; refusing the old "
            "single-action fallback (P0-7)."
        )
    actions = {}
    for aid in obs:
        actions[aid] = (act_tl if aid in tl_ids_set else act_av).sample()
    return actions


def _action_vector(actions, tl_ids, tl_ids_set):
    """Compact action vector for action-conditioned forecasting.

    Layout: [TL_0_switch, ..., TL_{N-1}_switch, mean_CAV_acceleration].
    For ``skip > 1`` the TL flag is the last substep's request and the CAV
    component is the mean acceleration over the substeps.
    """
    vec = []
    for tl in tl_ids:
        a = actions.get(tl, 0)
        try:
            flag = 1.0 if float(np.asarray(a).ravel()[0]) > 0.0 else 0.0
        except Exception:
            flag = 0.0
        vec.append(flag)
    cav = []
    for k, a in actions.items():
        if k in tl_ids_set:
            continue
        try:
            cav.append(float(np.asarray(a).ravel()[0]))
        except Exception:
            continue
    vec.append(float(np.mean(cav)) if cav else 0.0)
    return np.asarray(vec, dtype=np.float32)


def _step_env(env, actions):
    """Step a Gym/Gymnasium multi-agent env.

    Returns ``(obs, done_dict, global_done)``. Flow's MultiAgentEnv puts the
    time-limit/crash signal in ``terminateds["__all__"]`` /
    ``truncateds["__all__"]`` rather than in per-agent flags, so we must read
    it explicitly; otherwise collection runs past the horizon.
    """
    ret = env.step(actions)
    if len(ret) == 4:
        obs, _, dones, _ = ret
        if isinstance(dones, dict):
            global_done = bool(dones.get("__all__", False))
            done = {k: bool(v) for k, v in dones.items() if k != "__all__"}
        else:
            global_done = bool(dones)
            done = {k: bool(dones) for k in obs}
    elif len(ret) == 5:
        obs, _, terminated, truncated, _ = ret
        keys = set(terminated) | set(truncated)
        global_done = bool(
            terminated.get("__all__", False) or truncated.get("__all__", False)
        )
        done = {
            k: bool(terminated.get(k, False) or truncated.get(k, False))
            for k in keys if k != "__all__"
        }
    else:
        raise RuntimeError(f"Unexpected step() return length: {len(ret)}")
    return obs, done, global_done


def _phase_policy_actions(env, obs, tl_ids, tl_ids_set, step, next_switch,
                          min_green, max_green, rng):
    """Semi-Markov random signal policy for counterfactual data collection.

    A TL emits action 1 only on the frame where it switches phase, then holds
    action 0 for a random green duration.  Per-second random switching (the old
    behaviour) makes the signal oscillate every ~2 s; the resulting action
    signal is swamped by inflow noise and cannot be learned by a forecaster.
    This policy also matches the lookahead query shape: one intervention,
    then hold.
    """
    act_tl = env.action_space_tl
    act_av = env.action_space_av
    actions = {}
    for aid in obs:
        if aid == "__all__":
            continue
        if aid in tl_ids_set:
            i = tl_ids.index(aid)
            if step >= next_switch[i]:
                actions[aid] = np.asarray([1.0], dtype=act_tl.dtype)
                next_switch[i] = step + int(rng.integers(min_green, max_green + 1))
            else:
                actions[aid] = np.asarray([0.0], dtype=act_tl.dtype)
        else:
            actions[aid] = act_av.sample()
    return actions


def collect_windows_real(exp_config: str, episodes: int, L: int, H: int,
                         out_path: str, skip: int = 1, seed: int = 42,
                         phase: bool = False, tl_policy: str = "phase",
                         min_green: int = 8, max_green: int = 20,
                         num_observed: int = 1,
                         num_local_edges_override: Optional[int] = None):
    """Collect trajectories and slice correct (X, Y) windows.

    P0-1 fix: we first store the full trajectory at a fixed frame interval
    (``skip`` seconds), then call ``make_windows_from_trajectories``. This
    guarantees ``X`` ends at t and ``Y`` starts at t+1 (trace index), i.e. the
    labels are genuinely future frames.

    ``tl_policy='phase'`` samples semimarkov green durations (recommended for
    action-conditioned training).  ``'random'`` reproduces the legacy
    per-second Bernoulli policy.

    Output npz fields: X, Y, L, H, C, C_per_agent, frame_interval,
    num_local_edges, tl_ids, seed.
    """
    if tl_policy not in ("phase", "random"):
        raise ValueError(f"unknown tl_policy: {tl_policy}")
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    # The CLI seed must control traffic, not a stale parent-shell SUMO_SEED.
    os.environ["SUMO_SEED"] = str(int(seed) * 1000)
    flow_params = _load_flow_params_from_any(exp_config)
    print("[collect] make_create_env ...", time.strftime("%H:%M:%S"))
    create_env, _ = make_create_env(params=flow_params, version=0)
    print("[collect] creating env ...", time.strftime("%H:%M:%S"))
    t0 = time.time()
    env = create_env()
    # Sample actions from a seeded RNG so a dataset is reproducible.
    for space_name in ("action_space_tl", "action_space_av"):
        space = getattr(env, space_name, None)
        if space is not None:
            space.seed(int(seed))
    print(f"[collect] env created in {time.time() - t0:.2f}s")

    reporter = None
    try:
        from cotvts.utils.progress import ProgressReporter
        ds_name = os.path.basename(str(out_path))
        reporter = ProgressReporter(
            name=f"collect:{ds_name}", total=episodes, unit="episode",
            kind="collect", key=ds_name,
        )
    except Exception:
        reporter = None

    trajectories = []
    action_trajectories = []
    tl_ids = []
    num_local_edges = 4
    action_dim = None

    for ep in range(episodes):
        ret = env.reset()
        obs = ret[0] if isinstance(ret, tuple) else ret

        tl_ids = _resolve_tl_ids(env, obs)
        if not tl_ids:
            raise RuntimeError("No TL agents found in observation dict.")
        tl_ids_set = set(tl_ids)

        edge_map = _build_tl_edge_map(env, tl_ids)
        num_local_edges = int(
            num_local_edges_override
            or getattr(env, "num_local_edges", 0)
            or max(len(v) for v in edge_map.values())
        )

        # Frame 0 at reset; action 0 is a dummy (no action led to frame 0).
        action_dim = len(tl_ids) + 1
        c_pa = 4 * num_local_edges + (1 if phase else 0)
        traj = [get_real_features(
            env, tl_ids, edge_map, num_local_edges, c_per_agent=c_pa,
            num_observed=num_observed,
        )]
        action_traj = [np.zeros(action_dim, dtype=np.float32)]

        done_all = False
        step_cnt = 0
        sim_step = 0
        next_switch = rng.integers(
            min_green, max_green + 1, size=len(tl_ids)
        )
        horizon = int(getattr(env.env_params, "horizon", 720))
        max_frames = horizon // max(1, skip) + 2

        while not done_all and step_cnt < max_frames:
            step_cnt += 1
            # Advance exactly `skip` seconds unless the whole episode ends.
            # Resample per second so agents that finish mid-window never get
            # stale actions; do NOT break just because one CAV finished, or the
            # recorded frame interval would silently become 1 s instead of
            # `skip` s.
            frame_actions = []
            for _ in range(max(1, skip)):
                if tl_policy == "phase":
                    actions = _phase_policy_actions(
                        env, obs, tl_ids, tl_ids_set, sim_step, next_switch,
                        min_green, max_green, rng,
                    )
                else:
                    actions = _sample_actions(env, obs, tl_ids_set)
                sim_step += 1
                frame_actions.append(
                    _action_vector(actions, tl_ids, tl_ids_set)
                )
                obs, done, global_done = _step_env(env, actions)
                if global_done or (done and all(done.values())):
                    done_all = True
                    break
            if obs is None:
                break
            if frame_actions:
                vec = frame_actions[-1].copy()
                # A phase switch is an event inside the frame; OR it across
                # substeps so a switch in the first substep is not lost when
                # skip=2.  CAV acceleration stays the mean over substeps.
                if len(frame_actions) > 1:
                    vec[:-1] = np.max(
                        np.stack([a[:-1] for a in frame_actions], axis=0),
                        axis=0,
                    )
                vec[-1] = float(np.mean([a[-1] for a in frame_actions]))
                action_traj.append(vec)
            else:
                action_traj.append(np.zeros(action_dim, dtype=np.float32))
            traj.append(get_real_features(
                env, tl_ids, edge_map, num_local_edges, c_per_agent=c_pa,
                num_observed=num_observed,
            ))

        traj_arr = np.stack(traj, axis=0).astype(np.float32)
        act_arr = np.stack(action_traj, axis=0).astype(np.float32)
        if act_arr.shape[0] != traj_arr.shape[0]:
            raise RuntimeError(
                f"action/traj length mismatch: {act_arr.shape[0]} vs "
                f"{traj_arr.shape[0]}"
            )
        trajectories.append(traj_arr)
        action_trajectories.append(act_arr)
        print(
            f"[collect] episode {ep + 1}/{episodes}: "
            f"frames={traj_arr.shape[0]}, C={traj_arr.shape[1]}, "
            f"A={act_arr.shape[1]}"
        )
        if reporter is not None:
            reporter.update(
                ep + 1, episode=ep + 1,
                frames=traj_arr.shape[0],
            )

    if reporter is not None:
        reporter.finish()
    env.close()

    # Slice per episode so episode ids stay aligned with windows.  A single
    # concatenated call would lose the episode boundary and make honest
    # held-out-episode splits impossible.
    X_list, Y_list, A_list, ep_ids = [], [], [], []
    for ep_i, (traj, act) in enumerate(
        zip(trajectories, action_trajectories)
    ):
        Xi, Yi, _ = make_windows_from_trajectories(
            [traj], L=L, H=H, stride=1
        )
        Ai = make_action_windows(act, L=L, H=H, stride=1)[0]
        if Xi.shape[0] != Ai.shape[0]:
            raise RuntimeError(
                f"episode {ep_i}: feature/action window count mismatch "
                f"{Xi.shape[0]} vs {Ai.shape[0]}"
            )
        X_list.append(Xi)
        Y_list.append(Yi)
        A_list.append(Ai)
        ep_ids.append(np.full(Xi.shape[0], ep_i, dtype=np.int32))
    X_arr = np.concatenate(X_list, axis=0) if X_list else np.empty(
        (0, L, 0), dtype=np.float32
    )
    Y_arr = np.concatenate(Y_list, axis=0) if Y_list else np.empty(
        (0, H, 0), dtype=np.float32
    )
    A_arr = np.concatenate(A_list, axis=0) if A_list else np.empty(
        (0, H, action_dim or 0), dtype=np.float32
    )
    episode_ids = np.concatenate(ep_ids, axis=0) if ep_ids else np.empty(
        (0,), dtype=np.int32
    )
    if X_arr.shape[0] == 0:
        raise RuntimeError(
            "No samples collected. Check episodes/L/H/skip; "
            f"trajectory frames were {[t.shape[0] for t in trajectories]}."
        )
    if A_arr.shape[0] != X_arr.shape[0]:
        raise RuntimeError(
            f"action/feature window count mismatch: {A_arr.shape[0]} vs "
            f"{X_arr.shape[0]}"
        )

    dirn = os.path.dirname(out_path)
    if dirn:
        os.makedirs(dirn, exist_ok=True)

    C_total = X_arr.shape[-1]
    C_pa = C_total // max(1, len(tl_ids))
    np.savez_compressed(
        out_path,
        X=X_arr,
        Y=Y_arr,
        A=A_arr,
        episode_ids=episode_ids,
        L=L,
        H=H,
        C=C_total,
        C_per_agent=C_pa,
        frame_interval=skip,
        num_local_edges=num_local_edges,
        num_observed=num_observed,
        phase=int(bool(phase)),
        feature_version="v2",
        tl_ids=",".join(tl_ids),
        action_dim=A_arr.shape[-1],
        seed=seed,
    )
    print(
        f"\n✅ [collect_real done] X:{X_arr.shape} Y:{Y_arr.shape} "
        f"(frame_interval={skip}s) saved -> {out_path}"
    )


# =========================================================
# 2) 监督训练（train）
# =========================================================

class _SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X)  # (N, L, C)
        self.Y = torch.from_numpy(Y)  # (N, H, C)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


def train_predictor_real(data_path: str, ckpt_path: str,
                         d_model=128, heads=8, layers=4, dropout=0.1,
                         epochs=10, bs=64, lr=1e-3, wd=1e-4, seed=42,
                         device: str = None):
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    D = np.load(data_path)
    X, Y = D["X"], D["Y"]  # (N, L, C_total), (N, H, C_total)
    L = int(D["L"]); H = int(D["H"]); C_total = int(D["C"])
    C_pa = int(D["C_per_agent"]) if "C_per_agent" in D.files else None

    print(f"[train] dataset: X={X.shape}, Y={Y.shape}, L={L}, H={H}, C_total={C_total}, C_pa={C_pa}")

    ds = _SeqDataset(X, Y)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)

    net = ITransformer(
        input_dim=C_total,
        past_len=L,
        pred_horizon=H,
        d_model=d_model,
        n_heads=heads,
        num_layers=layers,
        dropout=dropout,
    ).to(device)

    revin = RevIN(C_total).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    crit = nn.L1Loss()

    net.train()
    for ep in range(1, epochs + 1):
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)

            x_norm = revin(xb, 'norm')
            y_norm = net(x_norm)              # (B, H, C)
            y_pred = revin(y_norm, 'denorm')  # (B, H, C)

            loss = crit(y_pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            tot += loss.item() * xb.size(0)

        print(f"[train] ep{ep:02d} loss={tot/len(ds):.6f}")

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(
        {
            "net_state": net.state_dict(),
            "revin_state": revin.state_dict(),
            "meta": dict(
                C=C_total,
                L=L,
                H=H,
                d_model=d_model,
                heads=heads,
                layers=layers,
                dropout=dropout,
                C_per_agent=C_pa,
            ),
        },
        ckpt_path,
    )
    print(f"[train] saved -> {ckpt_path}")


# =========================================================
# 3) 离线评估（eval）
# =========================================================

def eval_predictor_real(data_path: str, ckpt_path: str,
                        scen: str, output_offline_dir: str = "output_offline",
                        bs: int = 256, device: str = None):
    """
    在离线数据上评估预测效果：
    - 打印整体 MAE / RMSE / MAPE
    - 打印 [density, speed, queue, dist] 四类变量 MAE / RMSE / bias
    - 日志写到: output_offline/<scen>/loss_data/
    """
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    D = np.load(data_path)
    X, Y = D["X"], D["Y"]
    L = int(D["L"]); H = int(D["H"]); C_total = int(D["C"])
    C_pa = int(D["C_per_agent"]) if "C_per_agent" in D.files else None

    ds = _SeqDataset(X, Y)
    dl = DataLoader(ds, batch_size=bs, shuffle=False)

    ckpt = torch.load(ckpt_path, map_location=device)
    meta = ckpt.get("meta", {})
    C_meta = int(meta.get("C", C_total))
    L_meta = int(meta.get("L", L))
    H_meta = int(meta.get("H", H))
    d_model = int(meta.get("d_model", 128))
    heads = int(meta.get("heads", 8))
    layers = int(meta.get("layers", 4))
    dropout = float(meta.get("dropout", 0.1))

    assert C_meta == C_total, f"C mismatch: data={C_total}, ckpt={C_meta}"
    assert L_meta == L and H_meta == H, f"L/H mismatch: data={L,H}, ckpt={L_meta,H_meta}"

    net = ITransformer(
        input_dim=C_total,
        past_len=L,
        pred_horizon=H,
        d_model=d_model,
        n_heads=heads,
        num_layers=layers,
        dropout=dropout,
    ).to(device)
    net_state = ckpt.get("net_state", ckpt.get("model", {}))
    net.load_state_dict(net_state)
    net.eval()

    revin = RevIN(C_total).to(device)
    if "revin_state" in ckpt:
        revin.load_state_dict(ckpt["revin_state"])

    y_true_all = []
    y_pred_all = []

    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)

            x_norm = revin(xb, 'norm')
            y_norm = net(x_norm)
            y_pred = revin(y_norm, 'denorm')

            y_true_all.append(yb.cpu().numpy())
            y_pred_all.append(y_pred.cpu().numpy())

    y_true_all = np.concatenate(y_true_all, axis=0)  # (N,H,C)
    y_pred_all = np.concatenate(y_pred_all, axis=0)  # (N,H,C)

    err = y_pred_all - y_true_all
    abs_err = np.abs(err)
    sq_err = err ** 2

    # Overall
    per_sample_mae = abs_err.reshape(abs_err.shape[0], -1).mean(axis=1)
    L1_mean = per_sample_mae.mean()
    L1_std = per_sample_mae.std()

    mae_recalc = abs_err.mean()
    RMSE = np.sqrt(sq_err.mean())
    MAPE = (abs_err / (np.abs(y_true_all) + 1e-6)).mean() * 100.0
    y_true_mean = y_true_all.mean()
    y_pred_mean = y_pred_all.mean()

    # Per-variable: dens, speed, queue, dist
    assert C_total % 4 == 0, "C_total 必须是 4 的倍数，按 [dens,speed,queue,dist] 展开"
    yt_flat = y_true_all.reshape(-1, C_total)
    yp_flat = y_pred_all.reshape(-1, C_total)

    per_var_stats = []
    names = ["density", "speed", "queue", "dist"]
    for i, name in enumerate(names):
        idxs = np.arange(i, C_total, 4)
        true_v = yt_flat[:, idxs]
        pred_v = yp_flat[:, idxs]
        err_v = pred_v - true_v

        mae_v = np.abs(err_v).mean()
        per_sample_mae_v = np.abs(err_v).reshape(err_v.shape[0], -1).mean(axis=1)
        mae_v_std = per_sample_mae_v.std()
        rmse_v = np.sqrt((err_v ** 2).mean())
        true_mean_v = true_v.mean()
        pred_mean_v = pred_v.mean()
        bias_v = pred_mean_v - true_mean_v

        per_var_stats.append((name, mae_v, mae_v_std, rmse_v, true_mean_v, pred_mean_v, bias_v))

    # ===== Per-horizon metrics + persistence skill (P0-5) =====
    # Persistence = repeat the last history frame (the current state) for every horizon.
    last_hist = X[:, -1, :]  # (N, C)
    per_horizon = []
    print("\n>>> Per-horizon (persistence = repeat last history frame)")
    print("h, MAE, persistence_MAE, skill")
    for h in range(H):
        yt_h = y_true_all[:, h, :]
        yp_h = y_pred_all[:, h, :]
        mae_h = float(np.abs(yp_h - yt_h).mean())
        mae_p = float(np.abs(last_hist - yt_h).mean())
        skill = 1.0 - mae_h / (mae_p + 1e-12)
        per_horizon.append((h + 1, mae_h, mae_p, skill))
        print(f"h={h + 1}: MAE={mae_h:.6f}, persistence={mae_p:.6f}, skill={skill:+.4f}")

    # sMAPE is safer than MAPE when queue/density are near zero.
    eps = 1e-6
    sMAPE = float(np.mean(
        2.0 * np.abs(y_pred_all - y_true_all)
        / (np.abs(y_true_all) + np.abs(y_pred_all) + eps)
    ) * 100.0)

    # ===== 打印：风格对齐 getResults 的 streaming log =====
    print("\n=== iTransformer Offline Prediction (Dataset) ===")
    print(">>> Overall (all variables pooled together)")
    print(f"Samples:           {y_true_all.shape[0]}")
    print(f"L1 loss (mean):    {L1_mean:.6f} ± {L1_std:.6f}")
    print(f"MAE(mean from log):{L1_mean:.6f} ± {L1_std:.6f}")
    print(f"MAE(recalc):       {mae_recalc:.6f}")
    print(f"RMSE:              {RMSE:.6f}")
    print(f"MAPE:              {MAPE:.2f}% (unstable near zero; use sMAPE)")
    print(f"sMAPE:             {sMAPE:.2f}%")
    print(f"y_true_mean={y_true_mean:.4f}, y_pred_mean={y_pred_mean:.4f}\n")

    print(">>> Per-variable metrics (pooled over time & lanes)")
    for (name, mae_v, mae_v_std, rmse_v, tm, pm, bias_v) in per_var_stats:
        print(f"{name}: MAE={mae_v:.6f}±{mae_v_std:.6f}, "
              f"RMSE_mean={rmse_v:.6f}, "
              f"true_mean={tm:.4f}, pred_mean={pm:.4f}, bias={bias_v:.6f}")

    # ===== 写 csv 到 output_offline/<scen>/loss_data/ =====
    from datetime import datetime
    scen_dir = os.path.join(output_offline_dir, scen, "loss_data")
    os.makedirs(scen_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    overall_csv = os.path.join(scen_dir, f"loss_metrics_offline_{ts}.csv")
    detail_csv = os.path.join(scen_dir, f"loss_detail_metrics_offline_{ts}.csv")
    horizon_csv = os.path.join(scen_dir, f"per_horizon_offline_{ts}.csv")

    with open(overall_csv, "w") as f:
        f.write("samples,L1_mean,L1_std,MAE_recalc,RMSE,MAPE,sMAPE,y_true_mean,y_pred_mean\n")
        f.write(f"{y_true_all.shape[0]},{L1_mean:.6f},{L1_std:.6f},"
                f"{mae_recalc:.6f},{RMSE:.6f},{MAPE:.6f},{sMAPE:.6f},"
                f"{y_true_mean:.6f},{y_pred_mean:.6f}\n")

    with open(detail_csv, "w") as f:
        f.write("var,MAE,MAE_std,RMSE,true_mean,pred_mean,bias\n")
        for (name, mae_v, mae_v_std, rmse_v, tm, pm, bias_v) in per_var_stats:
            f.write(f"{name},{mae_v:.6f},{mae_v_std:.6f},"
                    f"{rmse_v:.6f},{tm:.6f},{pm:.6f},{bias_v:.6f}\n")

    with open(horizon_csv, "w") as f:
        f.write("horizon,MAE,persistence_MAE,skill\n")
        for (h, mae_h, mae_p, skill) in per_horizon:
            f.write(f"{h},{mae_h:.6f},{mae_p:.6f},{skill:.6f}\n")

    print(f"[ITS][Eval] Overall metrics saved -> {overall_csv}")
    print(f"[ITS][Eval] Per-variable metrics saved -> {detail_csv}")
    print(f"[ITS][Eval] Per-horizon metrics saved -> {horizon_csv}")


# =========================================================
# main：三个子命令 collect / train / eval
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    # collect
    p_collect = sub.add_parser("collect")
    p_collect.add_argument("exp", type=str,
                           help="exp name, e.g., flow.examples.exp_configs.rl.multiagent.CoTV_grid / CoTV_1x1grid")
    p_collect.add_argument("--episodes", type=int, default=10)
    p_collect.add_argument("--L", type=int, default=24)
    p_collect.add_argument("--H", type=int, default=6)
    p_collect.add_argument("--skip", type=int, default=2)
    p_collect.add_argument("--seed", type=int, default=42)
    p_collect.add_argument("--out", type=str,
                           default="checkpoints/its_offline/CoTV_1x1grid_ds.npz")

    # train
    p_train = sub.add_parser("train")
    p_train.add_argument("--data", type=str, required=True)
    p_train.add_argument("--ckpt", type=str,
                         default="checkpoints/its_offline/CoTV_1x1grid.pt")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--bs", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--d_model", type=int, default=128)
    p_train.add_argument("--heads", type=int, default=8)
    p_train.add_argument("--layers", type=int, default=4)
    p_train.add_argument("--dropout", type=float, default=0.1)

    # eval
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--data", type=str, required=True)
    p_eval.add_argument("--ckpt", type=str, required=True)
    p_eval.add_argument("--scen", type=str, required=True,
                        help="场景名，如 CoTV_1x1grid")
    p_eval.add_argument("--output_offline_dir", type=str,
                        default="output_offline")
    p_eval.add_argument("--bs", type=int, default=256)

    args = parser.parse_args()

    if args.cmd == "collect":
        collect_windows_real(
            args.exp, args.episodes, args.L, args.H,
            out_path=args.out, skip=args.skip, seed=args.seed
        )
    elif args.cmd == "train":
        train_predictor_real(
            args.data, args.ckpt,
            d_model=args.d_model, heads=args.heads, layers=args.layers,
            dropout=args.dropout, epochs=args.epochs,
            bs=args.bs, lr=args.lr
        )
    elif args.cmd == "eval":
        eval_predictor_real(
            args.data, args.ckpt,
            scen=args.scen,
            output_offline_dir=args.output_offline_dir,
            bs=args.bs
        )


if __name__ == "__main__":
    main()
