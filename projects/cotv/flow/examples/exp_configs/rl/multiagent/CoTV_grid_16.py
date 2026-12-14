"""Multiagent TL + CAV example (single shared policy for each type of agent)."""
import copy
import os

# from ray.rllib.agents.ppo.ppo_policy import PPOTFPolicy
from flow.envs.multiagent import CoTV
from flow.networks import TrafficLightGridNetwork
from flow.core.params import SumoParams, EnvParams, InitialConfig, NetParams
from flow.core.params import InFlows, SumoCarFollowingParams, VehicleParams
from flow.controllers import GridRouter
from flow.controllers import RLController
# from ray.tune.registry import register_env
from flow.utils.registry import make_create_env

# Research package lives in <repo>/src; Ray workers import this config
# without train_ppo1's sys.path setup.
import sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                     "..", "..", "..", "..", ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Experiment parameters
N_ROLLOUTS = 15 #18  # number of rollouts per training iteration
N_CPUS = 15 #18  # number of parallel workers
HORIZON = 720  # time horizon of a single rollout

# Road network parameters
INNER_LENGTH = 300  # length of inner edges in the traffic light grid network
LONG_LENGTH = 300  # length of final edge in route
SHORT_LENGTH = 300  # length of edges that vehicles start on
# number of vehicles originating in the left, right, top, and bottom edges
N_LEFT, N_RIGHT, N_TOP, N_BOTTOM = 1, 1, 1, 1
N_ROWS = 1  # number of row of bidirectional lanes
N_COLUMNS = 6  # number of columns of bidirectional lanes
# limit vehicle driving parameters
TARGET_VELOCITY = 15  # desired velocity for all vehicles in the network, in m/s
MAX_ACCEL = 3  # maximum acceleration for autonomous vehicles, in m/s^2
MAX_DECEL = 3  # maximum deceleration for autonomous vehicles, in m/s^2

# Vehicle parameters
vehicles = VehicleParams()
vehicles.add(
    veh_id="rl",
    acceleration_controller=(RLController, {}),
    routing_controller=(GridRouter, {}),
    car_following_params=SumoCarFollowingParams(
        speed_mode="right_of_way",
        accel=MAX_ACCEL,
        decel=MAX_DECEL,
        max_speed=TARGET_VELOCITY,
    ))

# inflows of vehicles are place on all outer edges (listed here)
left_edges = ["left{}_{}".format(N_ROWS, i) for i in range(N_COLUMNS)]
right_edges = ["right0_{}".format(i) for i in range(N_COLUMNS)]
bot_edges = ["bot{}_0".format(i) for i in range(N_ROWS)]
top_edges = ["top{}_{}".format(i, N_COLUMNS) for i in range(N_ROWS)]

inflow = InFlows()
for edge in right_edges:  # S->N
    inflow.add(
        veh_type="rl",
        edge=edge,
        vehs_per_hour=120,
        begin=1,
        end=300,
        depart_lane="free",
        depart_speed="random")
for edge in bot_edges:  # W->E
    inflow.add(
        veh_type="rl",
        edge=edge,
        vehs_per_hour=240,
        begin=1,
        end=300,
        depart_lane="free",
        depart_speed="random")
for edge in left_edges:  # N->S
    inflow.add(
        veh_type="rl",
        edge=edge,
        vehs_per_hour=288,
        begin=45,
        end=345,
        depart_lane="free",
        depart_speed="random")
for edge in top_edges:  # E->W
    inflow.add(
        veh_type="rl",
        edge=edge,
        vehs_per_hour=192,
        begin=60,
        end=360,
        depart_lane="free",
        depart_speed="random")

# Integrate parameters for this module
flow_params = dict(
    # name of the experiment
    exp_tag="CoTV_1x6grid",

    # name of the flow environment the experiment is running on
    env_name=CoTV,

    # name of the network class the experiment is running on
    network=TrafficLightGridNetwork,

    # simulator that is used by the experiment
    simulator='traci',

    # sumo-related parameters (see flow.core.params.SumoParams)
    sim=SumoParams(
        restart_instance=True,
        sim_step=1,
        render=False,
        #emission_path="{}output/CoTV_1x6grid".format(os.getcwd().split('flow')[0]),
        emission_path=os.path.join(os.getcwd().split('flow')[0], "output", "CoTV_1x6grid"),
    ),

    # environment related parameters (see flow.core.params.EnvParams)
    env=EnvParams(
        horizon=HORIZON,
        additional_params={
            "target_velocity": TARGET_VELOCITY,
            "switch_time": 3,
            "num_observed": 1,
            "discrete": True,
            "tl_type": "controlled",
            "num_local_edges": 4,
            "num_local_lights": 4,
            "max_accel": MAX_ACCEL,
            "max_decel": MAX_DECEL,
            "safety_device": True,  # 'True' needs emission path to save output file
            "cav_penetration_rate": 1,  # used for mixed-autonomy
            "total_veh": 240,  # 240 for 1x6 grid, 70 for 1x1 grid
            # 2026-12-09 (I28): duration-level TL action space (default binary).
            "tl_action_mode": os.environ.get("TL_ACTION_MODE", "binary"),
            "tl_durations": os.environ.get("TL_DURATIONS", "5,10,15,20"),
            "tl_max_green": int(os.environ.get("TL_MAX_GREEN", "0")),
        },
    ),

    # network-related parameters (see flow.core.params.NetParams and the
    # network's documentation or ADDITIONAL_NET_PARAMS component)
    net=NetParams(
        inflows=inflow,
        additional_params={
            "speed_limit": TARGET_VELOCITY,
            "grid_array": {
                "short_length": SHORT_LENGTH,
                "inner_length": INNER_LENGTH,
                "long_length": LONG_LENGTH,
                "row_num": N_ROWS,
                "col_num": N_COLUMNS,
                "cars_left": N_LEFT,
                "cars_right": N_RIGHT,
                "cars_top": N_TOP,
                "cars_bot": N_BOTTOM,
            },
            "horizontal_lanes": 1,
            "vertical_lanes": 1,
        },
    ),

    # vehicles to be placed in the network at the start of a rollout (see
    # flow.core.params.VehicleParams)
    veh=vehicles,

    # parameters specifying the positioning of vehicles upon initialization
    # or reset (see flow.core.params.InitialConfig)
    initial=InitialConfig(
        spacing='custom',
        shuffle=True,
    ),
)

create_env, env_name = make_create_env(params=flow_params, version=0)

# # ===================== RLlib 注册与策略空间声明（显式包裹 iTransformer 版） =====================
# import os
# import numpy as np
# import torch
# from gymnasium.spaces import Box
# from ray.tune.registry import register_env
#
# # 读取环境变量
# USE_ITS = int(os.environ.get("USE_ITS", "0")) == 1
# ITS_CKPT = os.environ.get("ITS_CKPT", "")
# ITS_H_USED = int(os.environ.get("ITS_H_USED", "3"))
# ITS_C_PER_AGENT = int(os.environ.get("ITS_C_PER_AGENT", "16"))  # 每个 TL 的 C，默认 16
#
# def _force_box_f32(space: Box) -> Box:
#     if isinstance(space, Box) and space.dtype != np.float32:
#         return Box(
#             low=space.low.astype(np.float32),
#             high=space.high.astype(np.float32),
#             shape=space.shape,
#             dtype=np.float32
#         )
#     return space
#
# def _concat_box(base: Box, add_dim: int) -> Box:
#     base_low  = np.asarray(base.low,  dtype=np.float32).ravel()
#     base_high = np.asarray(base.high, dtype=np.float32).ravel()
#     lo = np.concatenate([base_low,  np.full(add_dim, -np.inf, dtype=np.float32)], axis=0)
#     hi = np.concatenate([base_high, np.full(add_dim,  np.inf, dtype=np.float32)], axis=0)
#     return Box(low=lo, high=hi, dtype=np.float32)
#
# # -------- A) 显式包裹：无论 create_env_ts 是否生效，这里都能强制启用 wrapper --------
# import threading
#
# _print_lock = threading.Lock()
# _its_printed = False
#
# def create_env_with_its(env_config):
#     global _its_printed
#     base = create_env(env_config)
#
#     # 读取 rllib 注入的 worker 索引（local worker=0，远程=1,2,...）
#     worker_idx = getattr(env_config, "worker_index", 0)
#
#     # 设备策略：
#     env_force_dev = os.environ.get("ITS_DEVICE", "").strip().lower()
#     if env_force_dev:
#         its_device = env_force_dev
#     else:
#         #its_device = "cuda:0" if worker_idx == 0 else "cpu"
#         # 默认：只要有 GPU，就所有 worker 都用 GPU
#         its_device = "cuda:0" if torch.cuda.is_available() else "cpu"
#
#
#     if USE_ITS:
#         try:
#             from flow.envs.multiagent.iTransformer import ITSPredictorWrapper
#         except Exception as e:
#             with _print_lock:
#                 if not _its_printed:
#                     print(f"[ITS] import wrapper failed: {e}")
#                     _its_printed = True
#             return base
#
#         with _print_lock:
#             if not _its_printed:
#                 print(f"[ITS] enable wrapper: h_used={ITS_H_USED}, C_pa={ITS_C_PER_AGENT}; "
#                       f"worker0->cuda, others->cpu; override via ITS_DEVICE='{env_force_dev or 'unset'}'")
#                 _its_printed = True
#
#         return ITSPredictorWrapper(
#             base,
#             ckpt_path=ITS_CKPT,
#             h_used=ITS_H_USED,
#             C_per_agent=ITS_C_PER_AGENT,
#             device=its_device,
#             worker_idx=worker_idx,
#         )
#     else:
#         if USE_ITS:
#             with _print_lock:
#                 if not _its_printed:
#                     print(f"[ITS][WARN] checkpoint not found: {ITS_CKPT}. Run base env.")
#                     _its_printed = True
#         return base
#
# # 用我们自己的工厂注册
# register_env(env_name, lambda env_config: create_env_with_its(env_config))

# ===================== RLlib 注册与策略空间声明 =====================
import os
import numpy as np
from gymnasium.spaces import Box, MultiDiscrete

# 只在这里读 ITS 相关开关，用来决定“策略看到的 TL 观测空间”的维度
USE_ITS = os.getenv("USE_ITS", "0") == "1"
ITS_H_USED = int(os.getenv("ITS_H_USED", "3"))          # 预测使用多少个未来步
ITS_C_PER_AGENT = int(os.getenv("ITS_C_PER_AGENT", "16"))  # 每个 TL 的特征维度，一般是 16
ITS_USE_AUG_OBS = os.getenv("ITS_USE_AUG_OBS", "1") == "1" # 1=TL 观测拼接预测；0=只用原始 27 维


def _force_box_f32(space: Box) -> Box:
    """把 Box 的 dtype 统一成 float32，避免 gym / gymnasium 的 dtype 警告。"""
    if isinstance(space, Box) and space.dtype != np.float32:
        return Box(
            low=space.low.astype(np.float32),
            high=space.high.astype(np.float32),
            shape=space.shape,
            dtype=np.float32,
        )
    return space


def _concat_box(base: Box, add_dim: int) -> Box:
    """在一维 Box 后面拼接 add_dim 维的 (-inf, +inf) 区间，用于扩展 TL 观测空间。"""
    base_low = np.asarray(base.low, dtype=np.float32).ravel()
    base_high = np.asarray(base.high, dtype=np.float32).ravel()
    lo = np.concatenate(
        [base_low, np.full(add_dim, -np.inf, dtype=np.float32)], axis=0
    )
    hi = np.concatenate(
        [base_high, np.full(add_dim, np.inf, dtype=np.float32)], axis=0
    )
    return Box(low=lo, high=hi, dtype=np.float32)


# -------- A) 用未包裹的 base 环境探针一次，取出 obs / act spaces --------
probe = create_env({})
try:
    obs_space_tl_base = probe.observation_space_tl
    act_space_tl = probe.action_space_tl

    obs_space_av = probe.observation_space_av
    act_space_av = probe.action_space_av
finally:
    try:
        probe.close()
    except Exception:
        pass


# 统一成 float32
obs_space_tl_base = _force_box_f32(obs_space_tl_base)
obs_space_av      = _force_box_f32(obs_space_av)

# GraphCoord-CoTV: neighbour messages appended to each TL observation.
if os.getenv("GRAPH_OBS", "0") == "1":
    _graph_dim = int(os.getenv("GRAPH_OBS_DIM", "7"))
    obs_space_tl_base = _concat_box(obs_space_tl_base, _graph_dim)
    print(f"[GRAPH][obs_space] TL +{_graph_dim} -> "
          f"{obs_space_tl_base.shape[0]}")


# -------- B) 根据 USE_ITS + ITS_USE_AUG_OBS 决定 TL 最终观测空间 --------
if USE_ITS and ITS_USE_AUG_OBS:
    # 使用 iTransformer 预测，并把预测特征拼到 TL obs 后面
    try:
        # ★ 注意：这里只按“单个 TL 的 C_per_agent”扩展，与路口数量无关
        add_dim = ITS_H_USED * ITS_C_PER_AGENT
        obs_space_tl_eff = _concat_box(obs_space_tl_base, add_dim)
        print(
            f"[ITS][obs_space] TL base={obs_space_tl_base.shape[0]}, "
            f"add={add_dim}, final={obs_space_tl_eff.shape[0]}"
        )
    except Exception as e:
        print(f"[ITS][WARN] build obs_space_tl_eff failed: {e}")
        obs_space_tl_eff = obs_space_tl_base
else:
    # 纯 CoTV 或 shadow 模式：RL 只看到原始 27 维 TL 观测
    obs_space_tl_eff = obs_space_tl_base

# Per-training-seed CoTV baselines for warm-start (E37/E38).  "auto" resolves
# from SEED so one config can cover seeds 42/43/44.
_E00_WARM_CKPT = {
    42: "artifacts/runs/E00__CoTV_grid_16__none__hna__s42__20261208-174055/checkpoint",
    43: "artifacts/runs/E00__CoTV_grid_16__none__hna__s43__20261208-180234/checkpoint",
    44: "artifacts/runs/E00__CoTV_grid_16__none__hna__s44__20261208-182737/checkpoint",
}


def _warm_ckpt(var, cav=False):
    v = os.getenv(var, "").strip()
    if v == "auto":
        v = _E00_WARM_CKPT.get(int(os.getenv("SEED", "42")), "")
        if cav and v:
            v = os.path.join(v, "policies", "cav", "policy_state.pkl")
    return v


# CTDE: keep per-TL actors, append scene-level state for a centralized critic.
CTDE = os.getenv("CTDE", "0") == "1"
if CTDE:
    if USE_ITS or os.getenv("GRAPH_OBS", "0") == "1" or \
            os.getenv("CENTRAL_TL", "0") == "1":
        raise ValueError("CTDE=1 is exclusive with USE_ITS/GRAPH_OBS/CENTRAL_TL")
    _ctde_max_tl = int(os.getenv("CTDE_MAX_TL", "10"))
    CTDE_GLOBAL_DIM = _ctde_max_tl * 7
    obs_space_tl_eff = _concat_box(obs_space_tl_base, CTDE_GLOBAL_DIM)
    print(f"[CTDE][obs_space] TL {obs_space_tl_base.shape[0]} + "
          f"{CTDE_GLOBAL_DIM} -> {obs_space_tl_eff.shape[0]}")

# A1: parameter-shared graph attention actor + centralized critic.
GRAPH_CTDE = os.getenv("GRAPH_CTDE", "0") == "1"
if GRAPH_CTDE:
    if (USE_ITS or os.getenv("GRAPH_OBS", "0") == "1"
            or os.getenv("CENTRAL_TL", "0") == "1" or CTDE
            or os.getenv("CTDE_LOCAL_ONLY", "0") == "1"
            or os.getenv("COOP_REWARD", "0") == "1"):
        raise ValueError(
            "GRAPH_CTDE=1 is exclusive with USE_ITS/GRAPH_OBS/CENTRAL_TL/"
            "CTDE/CTDE_LOCAL_ONLY/COOP_REWARD"
        )
    _g_max_tl = int(os.getenv("GRAPH_CTDE_MAX_TL", "10"))
    _g_k = int(os.getenv("GRAPH_CTDE_K", "4"))
    _g_node = int(os.getenv("GRAPH_CTDE_NODE_DIM", "25"))
    _g_gpt = int(os.getenv("GRAPH_CTDE_GLOBAL_PER_TL", "7"))
    GRAPH_CTDE_DIM = _g_node + _g_k * _g_node + _g_k + _g_max_tl * _g_gpt
    obs_space_tl_eff = Box(
        low=-np.inf, high=np.inf, shape=(GRAPH_CTDE_DIM,), dtype=np.float32
    )
    print(f"[GRAPH_CTDE][obs_space] TL obs={GRAPH_CTDE_DIM} "
          f"(node={_g_node}, k={_g_k}, global={_g_max_tl * _g_gpt})")

# Centralized TL actor: one global TL agent, padded canonical graph features.
CENTRAL_TL = os.getenv("CENTRAL_TL", "0") == "1"
if CENTRAL_TL:
    _max_tl = int(os.getenv("CENTRAL_MAX_TL", "10"))
    _nf = int(os.getenv("CENTRAL_FEATURES", "25"))
    _obs_mode = os.getenv("CENTRAL_OBS_MODE", "canonical")
    _per_tl = (int(os.getenv("CENTRAL_RAW_DIM", "64"))
               if _obs_mode == "raw" else _nf)
    _dim = _max_tl * _per_tl + _max_tl * _max_tl + _max_tl
    obs_space_tl_eff = Box(
        low=-np.inf, high=np.inf, shape=(_dim,), dtype=np.float32
    )
    act_space_tl = MultiDiscrete([2] * _max_tl)
    print(f"[CENTRAL_TL] obs={_dim}, action=MultiDiscrete([2]*{_max_tl})")

# -------- C) 最终给 RLlib 的策略空间与映射 --------
POLICY_GRAPHS = {
    "cav": (None, obs_space_av,      act_space_av, {}),
    "tl":  (None, obs_space_tl_eff,  act_space_tl, {}),
}

if CENTRAL_TL and os.getenv("CENTRAL_BC", "0") == "1":
    from ray.rllib.models import ModelCatalog
    from cotvts.policies.central_bc_model import CentralBCModel
    ModelCatalog.register_custom_model("central_bc", CentralBCModel)
    _bc_ckpt = os.getenv("CENTRAL_BC_CKPT", "")
    if not _bc_ckpt:
        raise ValueError("CENTRAL_BC=1 requires CENTRAL_BC_CKPT")
    POLICY_GRAPHS["tl"] = (
        None, obs_space_tl_eff, act_space_tl,
        {"model": {
            "custom_model": "central_bc",
            "custom_model_config": {
                "ckpt": _bc_ckpt,
                "input_dim": _dim,
                "out_dim": _max_tl,
                "hidden": 256,
            },
        }},
    )
    print(f"[CENTRAL_BC] warm-start TL policy from {_bc_ckpt}")

if CTDE:
    from ray.rllib.models import ModelCatalog
    from cotvts.policies.ctde_model import (
        CTDECentralCriticModel, CavWarmStartModel,
    )
    ModelCatalog.register_custom_model("ctde_tl", CTDECentralCriticModel)
    ModelCatalog.register_custom_model("cav_cotv", CavWarmStartModel)
    _ctde_ckpt = _warm_ckpt("CTDE_CKPT")
    POLICY_GRAPHS["tl"] = (
        None, obs_space_tl_eff, act_space_tl,
        {"model": {
            "custom_model": "ctde_tl",
            "custom_model_config": {
                "ckpt": _ctde_ckpt,
                "base_dim": int(obs_space_tl_base.shape[0]),
                "global_dim": CTDE_GLOBAL_DIM,
                "hidden": 64,
            },
        }},
    )
    print(f"[CTDE] warm-start actor/critic from {_ctde_ckpt or 'scratch'}")
    _cav_ckpt = _warm_ckpt("CTDE_CAV_CKPT", cav=True)
    POLICY_GRAPHS["cav"] = (
        None, obs_space_av, act_space_av,
        {"model": {
            "custom_model": "cav_cotv",
            "custom_model_config": {"ckpt": _cav_ckpt, "hidden": 64},
        }},
    )
    print(f"[CTDE] warm-start CAV from {_cav_ckpt or 'scratch'}")

# E38 control: identical warm-start and iteration budget, but the critic sees
# only the local CoTV observation (no global-state wrapper).  Custom models are
# bit-exact with CoTV's default FC network for this config.
CTDE_LOCAL_ONLY = os.getenv("CTDE_LOCAL_ONLY", "0") == "1"
if CTDE_LOCAL_ONLY:
    if CTDE or USE_ITS or os.getenv("GRAPH_OBS", "0") == "1" or \
            os.getenv("CENTRAL_TL", "0") == "1":
        raise ValueError(
            "CTDE_LOCAL_ONLY=1 is exclusive with CTDE/USE_ITS/"
            "GRAPH_OBS/CENTRAL_TL"
        )
    from ray.rllib.models import ModelCatalog
    from cotvts.policies.ctde_model import CotvWarmStartModel
    ModelCatalog.register_custom_model("cotv_warm", CotvWarmStartModel)
    _tl_ckpt = _warm_ckpt("CTDE_CKPT")
    _cav_ckpt = _warm_ckpt("CTDE_CAV_CKPT", cav=True)
    POLICY_GRAPHS["tl"] = (
        None, obs_space_tl_eff, act_space_tl,
        {"model": {
            "custom_model": "cotv_warm",
            "custom_model_config": {"ckpt": _tl_ckpt, "hidden": 64},
        }},
    )
    POLICY_GRAPHS["cav"] = (
        None, obs_space_av, act_space_av,
        {"model": {
            "custom_model": "cotv_warm",
            "custom_model_config": {"ckpt": _cav_ckpt, "hidden": 64},
        }},
    )
    print(f"[E38] local-only warm-start TL={_tl_ckpt} CAV={_cav_ckpt}")

if GRAPH_CTDE:
    from ray.rllib.models import ModelCatalog
    from cotvts.policies.graph_ctde_model import GraphCTDEModel
    ModelCatalog.register_custom_model("graph_ctde_tl", GraphCTDEModel)
    POLICY_GRAPHS["tl"] = (
        None, obs_space_tl_eff, act_space_tl,
        {"model": {
            "custom_model": "graph_ctde_tl",
            "custom_model_config": {
                "node_dim": _g_node,
                "k_neighbors": _g_k,
                "global_dim": _g_max_tl * _g_gpt,
                "hidden": int(os.getenv("GRAPH_CTDE_HIDDEN", "64")),
                "heads": int(os.getenv("GRAPH_CTDE_HEADS", "4")),
                "layers": int(os.getenv("GRAPH_CTDE_LAYERS", "2")),
            },
        }},
    )
    print(f"[GRAPH_CTDE] TL policy: graph_ctde_tl, obs={GRAPH_CTDE_DIM}, "
          f"action={act_space_tl}")

# B1: CoTV FC policy + auxiliary next-step pressure prediction loss.
B1_AUX = os.getenv("B1_AUX", "0") == "1"
if B1_AUX:
    if (USE_ITS or os.getenv("GRAPH_OBS", "0") == "1"
            or os.getenv("CENTRAL_TL", "0") == "1"
            or os.getenv("CTDE", "0") == "1"
            or os.getenv("CTDE_LOCAL_ONLY", "0") == "1"
            or os.getenv("GRAPH_CTDE", "0") == "1"
            or os.getenv("COOP_REWARD", "0") == "1"
            or os.getenv("PFCC", "0") == "1"):
        raise ValueError(
            "B1_AUX=1 is exclusive with USE_ITS/GRAPH_OBS/CENTRAL_TL/"
            "CTDE/CTDE_LOCAL_ONLY/GRAPH_CTDE/COOP_REWARD/PFCC"
        )
    from ray.rllib.models import ModelCatalog
    from cotvts.policies.aux_model import CotvAuxModel, PPOAuxPolicy
    ModelCatalog.register_custom_model("cotv_aux", CotvAuxModel)
    _b1_e = int(flow_params["env"].additional_params.get("num_local_edges", 4))
    _b1_m = int(flow_params["env"].additional_params.get("num_observed", 1))
    _b1_start = 4 * _b1_e * _b1_m
    POLICY_GRAPHS["tl"] = (
        PPOAuxPolicy, obs_space_tl_eff, act_space_tl,
        {"model": {
            "custom_model": "cotv_aux",
            "custom_model_config": {
                "aux_coeff": float(os.getenv("B1_AUX_COEFF", "0.1")),
                "aux_num_edges": _b1_e,
                "aux_start": _b1_start,
                "aux_w_max": float(os.getenv("B1_AUX_W_MAX", "40.0")),
                "hidden": 64,
            },
        }},
    )
    print(f"[B1_AUX] TL policy: cotv_aux, aux_coeff="
          f"{os.getenv('B1_AUX_COEFF', '0.1')}, start={_b1_start}, "
          f"e={_b1_e}")

def policy_mapping_fn(agent_id, episode=None, worker=None, **kwargs):
    if agent_id == "tl_global" or 'center' in agent_id:
        return 'tl'
    return 'cav'

policies_to_train = ['cav', 'tl']


