"""Multiagent TL + CAV example (single shared policy for each type of agent)."""
import os

#from ray.rllib.agents.ppo.ppo_policy import PPOTFPolicy
from flow.envs.multiagent import CoTV
from flow.networks import TrafficLightGridNetwork
from flow.core.params import SumoParams, EnvParams, InitialConfig, NetParams
from flow.core.params import InFlows, SumoCarFollowingParams, VehicleParams
from flow.controllers import GridRouter
from flow.controllers import RLController
from ray.tune.registry import register_env
from flow.utils.registry import make_create_env

# Experiment parameters
N_ROLLOUTS = 15  # number of rollouts per training iteration
N_CPUS = 15  # number of parallel workers
HORIZON = 720  # time horizon of a single rollout

# Road network parameters
INNER_LENGTH = 300  # length of inner edges in the traffic light grid network
LONG_LENGTH = 300  # length of final edge in route
SHORT_LENGTH = 300  # length of edges that vehicles start on
# number of vehicles originating in the left, right, top, and bottom edges
N_LEFT, N_RIGHT, N_TOP, N_BOTTOM = 1, 1, 1, 1
N_ROWS = 1  # number of row of bidirectional lanes
N_COLUMNS = 1  # number of columns of bidirectional lanes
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
    exp_tag="CoTV_1x1grid",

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
        #emission_path="{}output/CoTV_1x1grid".format(os.getcwd().split('flow')[0]),
        emission_path=os.path.join(os.getcwd().split('flow')[0], "output", "CoTV_1x1grid"),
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
            "total_veh": 70,  # 240 for 1x6 grid, 70 for 1x1 grid
            # 2026-12-09 (I28): binary (CoTV default) or duration-level TL
            # actions chosen from tl_durations.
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


# ===================== RLlib 注册与策略空间声明（显式包裹 iTransformer 版） =====================
import os
import numpy as np
import torch
from gymnasium.spaces import Box
from ray.tune.registry import register_env

# 读取环境变量
USE_ITS = int(os.environ.get("USE_ITS", "0")) == 1
USE_PFCC = int(os.environ.get("PFCC", "0")) == 1
ITS_CKPT = os.environ.get("ITS_CKPT", "")
ITS_H_USED = int(os.environ.get("ITS_H_USED", "3"))
ITS_C_PER_AGENT = int(os.environ.get("ITS_C_PER_AGENT", "16"))  # 每个 TL 的 C，默认 16

# Research package lives in <repo>/src; Ray workers may import this config
# module without train_ppo1's sys.path setup.
import sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                     "..", "..", "..", "..", ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

def _force_box_f32(space: Box) -> Box:
    if isinstance(space, Box) and space.dtype != np.float32:
        return Box(
            low=space.low.astype(np.float32),
            high=space.high.astype(np.float32),
            shape=space.shape,
            dtype=np.float32
        )
    return space

def _concat_box(base: Box, add_dim: int) -> Box:
    base_low  = np.asarray(base.low,  dtype=np.float32).ravel()
    base_high = np.asarray(base.high, dtype=np.float32).ravel()
    lo = np.concatenate([base_low,  np.full(add_dim, -np.inf, dtype=np.float32)], axis=0)
    hi = np.concatenate([base_high, np.full(add_dim,  np.inf, dtype=np.float32)], axis=0)
    return Box(low=lo, high=hi, dtype=np.float32)

# -------- A) 显式包裹：无论 create_env_ts 是否生效，这里都能强制启用 wrapper --------
import os
import threading

# 线程锁 + 状态标志，防止多个 worker 重复打印
_print_lock = threading.Lock()
_its_printed = False

def create_env_with_its(env_config):
    global _its_printed
    base = create_env(env_config)

    if USE_PFCC:
        from cotvts.control.pfcc_wrapper import PFCCWrapper
        ckpt = os.environ.get("PFCC_CKPT", "").strip()
        if not ckpt:
            raise ValueError("PFCC=1 requires PFCC_CKPT")
        return PFCCWrapper(
            base,
            ckpt_path=ckpt,
            lookahead=os.environ.get("PFCC_LOOKAHEAD", "0") == "1",
            pbrs=os.environ.get("PFCC_PBRS", "1") == "1",
            gamma=float(os.environ.get("PFCC_GAMMA", "0.999")),
            risk_lambda=float(os.environ.get("PFCC_RISK_LAMBDA", "0.5")),
            history_len=int(os.environ.get("PFCC_HISTORY", "24")),
            frame_skip=int(os.environ.get("PFCC_FRAME_SKIP", "2")),
            min_green_steps=int(os.environ.get("PFCC_MIN_GREEN", "10")),
            max_green_steps=int(os.environ.get("PFCC_MAX_GREEN", "30")),
            lookahead_margin=float(os.environ.get("PFCC_MARGIN", "0.0")),
            queue_agg=os.environ.get("PFCC_QUEUE_AGG", "max"),
            potential_agg=os.environ.get("PFCC_PHI_AGG", "mean"),
            queue_calibration=os.environ.get(
                "PFCC_QUEUE_CALIB", "calibrated"
            ),
            phi_scale=float(os.environ.get("PFCC_PHI_SCALE", "1.0")),
            phi_mode=os.environ.get("PFCC_PHI_MODE", "reference"),
            phi_variable=os.environ.get("PFCC_PHI_VARIABLE", "queue"),
            phi_max_combos=int(os.environ.get("PFCC_PHI_MAX_COMBOS", "64")),
            risk_mask=os.environ.get("PFCC_RISK_MASK", "0") == "1",
            risk_calib=(
                os.environ.get("PFCC_RISK_CALIB", "").strip() or None
            ),
            risk_threshold_quantile=float(
                os.environ.get("PFCC_RISK_TAU", "0.6")
            ),
            risk_alpha=float(os.environ.get("PFCC_RISK_ALPHA", "0.2")),
            num_observed=(
                int(os.environ["PFCC_NUM_OBSERVED"])
                if os.environ.get("PFCC_NUM_OBSERVED") else None
            ),
            mpc=os.environ.get("PFCC_MPC", "0") == "1",
            mpc_margin=float(os.environ.get("PFCC_MPC_MARGIN", "0.0")),
            mpc_risk_lambda=float(
                os.environ.get("PFCC_MPC_RISK_LAMBDA", "0.0")
            ),
            mpc_plan_every=int(os.environ.get("PFCC_MPC_PLAN_EVERY", "6")),
            mpc_switch_frames=os.environ.get(
                "PFCC_MPC_SWITCH_FRAMES", "0,3,6,9"
            ),
            obs_aug=os.environ.get("PFCC_OBS_AUG", "0") == "1",
            obs_aug_variable=os.environ.get(
                "PFCC_OBS_AUG_VARIABLE", "queue"
            ),
            obs_aug_agg=os.environ.get("PFCC_OBS_AUG_AGG", "max"),
            obs_aug_action=os.environ.get(
                "PFCC_OBS_AUG_ACTION", "policy"
            ),
            reward_delay_lambda=float(
                os.environ.get("PFCC_REWARD_DELAY_LAMBDA", "0.0")
            ),
        )

    # 读取 rllib 注入的 worker 索引（local worker=0，远程=1,2,...）
    worker_idx = getattr(env_config, "worker_index", 0)

    # 设备策略：
    #  - 如果用户显式设置了 ITS_DEVICE 环境变量，就优先生效；
    #  - 否则：仅 0 号 worker 用 GPU，其余 worker 用 CPU，避免多进程争用同一块卡。
    env_force_dev = os.environ.get("ITS_DEVICE", "").strip().lower()
    if env_force_dev:
        its_device = env_force_dev  # e.g. "cuda:0" / "cpu"
    else:
        #its_device = "cuda:0" if worker_idx == 0 else "cpu"
        # 默认：只要有 GPU，就所有 worker 都用 GPU
        its_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    #if USE_ITS and ITS_CKPT and os.path.isfile(ITS_CKPT):
    if USE_ITS:
        try:
            from flow.envs.multiagent.iTransformer import ITSPredictorWrapper
        except Exception as e:
            with _print_lock:
                if not _its_printed:
                    print(f"[ITS] import wrapper failed: {e}")
                    _its_printed = True
            return base

        # 仅打印一次（展示谁在用什么设备）
        with _print_lock:
            if not _its_printed:
                print(f"[ITS] enable wrapper: h_used={ITS_H_USED}, C_pa={ITS_C_PER_AGENT}; "
                      f"worker0->cuda, others->cpu; override via ITS_DEVICE='{env_force_dev or 'unset'}'")
                _its_printed = True

        return ITSPredictorWrapper(
            base,
            ckpt_path=ITS_CKPT,
            h_used=ITS_H_USED,
            C_per_agent=ITS_C_PER_AGENT,
            device=its_device,          # ★ 关键：按 worker 分配 device
            worker_idx=worker_idx,
        )

    else:
        #if USE_ITS and not os.path.isfile(ITS_CKPT):
        if USE_ITS:
            with _print_lock:
                if not _its_printed:
                    print(f"[ITS][WARN] checkpoint not found: {ITS_CKPT}. Run base env.")
                    _its_printed = True
        return base


# 用我们自己的工厂注册（不要再用 create_env_ts 以免条件分支没命中）
# A1/GRAPH_CTDE: train_ppo1.py registers a wrapper under this env name.  If a
# Ray worker re-imports this module, the base registration here must not
# overwrite the wrapper factory in the worker's registry.
if os.getenv("GRAPH_CTDE", "0") != "1":
    register_env(env_name, lambda env_config: create_env_with_its(env_config))

# -------- B) 用“未包裹的 base 环境”探针，计算最终要声明给 RLlib 的策略空间 --------
probe = create_env({})
try:
    obs_space_tl_base = probe.observation_space_tl
    act_space_tl      = probe.action_space_tl
    obs_space_av      = probe.observation_space_av
    act_space_av      = probe.action_space_av
finally:
    try:
        probe.close()
    except Exception:
        pass

# 统一成 float32，避免 Gymnasium 的 dtype 检查问题
obs_space_tl_base = _force_box_f32(obs_space_tl_base)
obs_space_av      = _force_box_f32(obs_space_av)

# E3-PredObs: PFCC wrapper appends H predicted values to each TL obs.
# Keep the declared policy space in sync; dim is passed explicitly because
# probing the wrapper would create an extra SUMO instance at import time.
if USE_PFCC and os.environ.get("PFCC_OBS_AUG", "0") == "1":
    _obs_aug_dim = int(os.environ.get("PFCC_OBS_AUG_DIM", "6"))
    obs_space_tl_base = _concat_box(obs_space_tl_base, _obs_aug_dim)
    print(f"[PFCC][obs_aug] TL obs space +{_obs_aug_dim} -> "
          f"{obs_space_tl_base.shape[0]}")

# 若启用 iTransformer，则“手工扩展” TL 观测空间：add_dim = ITS_H_USED * C_total
if USE_ITS:
    try:
        # 如果 checkpoint 存在，从 meta 取；否则用 C_per_agent × 路口数
        if ITS_CKPT and os.path.isfile(ITS_CKPT):
            payload = torch.load(ITS_CKPT, map_location="cpu")
            meta = payload.get("meta", {})
            C_total = int(meta.get("C", 0))
        else:
            C_total = ITS_C_PER_AGENT * 1  # ★ 默认为 1 个路口 × 每个 TL 16 维
        add_dim = ITS_H_USED * C_total
        obs_space_tl_eff = _concat_box(obs_space_tl_base, add_dim)
        print(f"[ITS][obs_space] TL base={obs_space_tl_base.shape[0]}, add={add_dim}, final={obs_space_tl_eff.shape[0]}")
    except Exception as e:
        print(f"[ITS][WARN] build obs_space_tl_eff failed: {e}")
        obs_space_tl_eff = obs_space_tl_base
else:
    obs_space_tl_eff = obs_space_tl_base

# A1: parameter-shared graph attention actor + centralized critic.
GRAPH_CTDE = os.getenv("GRAPH_CTDE", "0") == "1"
if GRAPH_CTDE:
    from gymnasium.spaces import Box
    if (USE_ITS or USE_PFCC or os.getenv("GRAPH_OBS", "0") == "1"
            or os.getenv("CENTRAL_TL", "0") == "1"
            or os.getenv("CTDE", "0") == "1"
            or os.getenv("COOP_REWARD", "0") == "1"):
        raise ValueError(
            "GRAPH_CTDE=1 is exclusive with USE_ITS/USE_PFCC/GRAPH_OBS/"
            "CENTRAL_TL/CTDE/COOP_REWARD"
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


# -------- C) 最终给 RLlib 的策略空间与映射 --------
POLICY_GRAPHS = {
    "cav": (None, obs_space_av,      act_space_av, {}),
    "tl":  (None, obs_space_tl_eff,  act_space_tl, {}),
}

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




# def policy_mapping_fn(agent_id):
#     """Map a policy in RLlib."""
#     if agent_id.startswith("center"):
#         return "tl"
#     else:
#         return "cav"

# TODO
def policy_mapping_fn(agent_id, episode=None, worker=None, **kwargs):
    # 新版 RLlib 会传 episode/worker/…，这里全部可选即可
    return 'tl' if 'center' in agent_id else 'cav'

policies_to_train = ['cav', 'tl']
