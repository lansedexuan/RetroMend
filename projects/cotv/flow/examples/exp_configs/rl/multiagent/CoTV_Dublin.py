"""CoTV under Dublin scenario (sumo template)"""
import os, sys

#from ray.rllib.agents.ppo.ppo_policy import PPOTFPolicy
from ray.tune.registry import register_env

from flow.core.params import SumoParams, EnvParams, NetParams
from flow.core.params import VehicleParams
from flow.envs.multiagent import CoTVCustomEnv  # CoTVNOCoorCustomEnv / CoTVMixedCustomEnv / CoTVAllCustomEnv
from flow.networks import SumoNetwork
from flow.utils.registry import make_create_env

import numpy as np
from gymnasium.spaces import Box, Discrete

# TODO
SUMO_HOME = os.environ.get("SUMO_HOME", "/usr/share/sumo")
TOOLS = os.path.join(SUMO_HOME, "tools")
if TOOLS not in sys.path:
    sys.path.append(TOOLS)

# 强制用 conda 里的 sumo（避免 PATH 混淆）
SUMO_BIN = "/home/dk/anaconda3/envs/cotvts/bin/sumo"
SUMO_GUI = "/home/dk/anaconda3/envs/cotvts/bin/sumo-gui"  # 如需 GUI

# Experiment parameters
N_ROLLOUTS = 15 #18  # number of rollouts per training iteration
N_CPUS = 15 #18  # number of parallel workers
HORIZON = 720  # time horizon of a single rollout

SPEED_LIMIT = 15
MAX_ACCEL = 3  # maximum acceleration for autonomous vehicles, in m/s^2
MAX_DECEL = 3  # maximum deceleration for autonomous vehicles, in m/s^2

ABS_DIR = os.getcwd().split('flow')[0]

vehicles = VehicleParams()

# TODO
# --- SUMO 仿真参数：先创建，再“事后赋值”二进制路径 ---
SIM = SumoParams(
    render=False,          # 先跑通建议关 GUI
    sim_step=1,
    restart_instance=True,
    #emission_path="{}output/Dub_CoTV".format(ABS_DIR),
    emission_path = os.path.join(os.getcwd().split('flow')[0], "output", "CoTV_Dublin"),

)

SIM.sumo_binary = SUMO_BIN
try:
    SIM.sumo_gui = SUMO_GUI      # 有些版本有这个字段；没有就忽略
except Exception:
    pass

# ====== 路径常量（模块级；不要放进 flow_params 里）======
NET   = "/home/dk/ZYXProjects/tsc_thesis/scenarios/CoTV/Dublin/selected.net.xml"
ROU   = "/home/dk/ZYXProjects/tsc_thesis/scenarios/CoTV/Dublin/dublin_clip_rl.rou.xml"
VTYPE = "/home/dk/ZYXProjects/tsc_thesis/scenarios/CoTV/Dublin/rl_vtypes.add.xml"

############################################################

flow_params = dict(
    exp_tag='Dub_CoTV',

    env_name=CoTVCustomEnv,

    network=SumoNetwork,

    simulator='traci',

    # sim=SumoParams(
    #     render=False,
    #     sim_step=1,
    #     restart_instance=True,
    #     emission_path="{}output/Dub_CoTV".format(ABS_DIR)
    # ),

    # TODO
    sim=SIM,

    env=EnvParams(
        horizon=HORIZON,
        additional_params={
            "target_velocity": SPEED_LIMIT,
            "switch_time": 3.0,
            "num_observed": 1,
            "max_accel": MAX_ACCEL,
            "max_decel": MAX_ACCEL,
            "safety_device": True,  # 'True' needs emission path to save output file
            "cav_penetration_rate": 1,  # used for CoTVMixedCustomEnv
            "total_veh": 275,
            # 2026-12-10 (E48): duration-level TL action space (default binary).
            "tl_action_mode": os.environ.get("TL_ACTION_MODE", "binary"),
            "tl_durations": os.environ.get("TL_DURATIONS", "5,10,15,20"),
        },
    ),

    net=NetParams(
        template={
            "net": NET,
            "rou": ROU,
            "vtype": VTYPE,

            # "net": "{}/scenarios/CoTV/Dublin/selected.net.xml".format(ABS_DIR),
            # "rou": "{}/scenarios/CoTV/Dublin/dublin_clip_rl.rou.xml".format(ABS_DIR),
            # "vtype": "{}/scenarios/CoTV/Dublin/rl_vtypes.add.xml".format(ABS_DIR)
        }
    ),

    veh=vehicles
)


###############################################################################################

# ==== ITS / iTransformer 包装 ====
import numpy as np, torch, os
from gymnasium.spaces import Box
from flow.envs.multiagent.iTransformer import ITSPredictorWrapper


# 环境变量开关（和 grid 系列保持一致）
USE_ITS          = os.environ.get("USE_ITS", "0") == "1"
USE_PFCC         = os.environ.get("PFCC", "0") == "1"
ITS_CKPT         = os.environ.get("ITS_CKPT", "")
ITS_H_USED       = int(os.environ.get("ITS_H_USED", "3"))
ITS_C_PER_AGENT  = int(os.environ.get("ITS_C_PER_AGENT", "16"))


create_env, env_name = make_create_env(params=flow_params, version=0)

def create_env_with_its(env_config=None):
    base_env = create_env()
    if USE_PFCC:
        from cotvts.control.pfcc_wrapper import PFCCWrapper
        ckpt = os.environ.get("PFCC_CKPT", "").strip()
        if not ckpt:
            raise ValueError("PFCC=1 requires PFCC_CKPT")
        return PFCCWrapper(
            base_env,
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
    if USE_ITS:
        device = (env_config or {}).get("ITS_DEVICE", os.environ.get("ITS_DEVICE", "cpu"))
        return ITSPredictorWrapper(
            base_env,
            ckpt_path=ITS_CKPT,
            h_used=ITS_H_USED,
            device=device
        )
    return base_env

from ray.tune.registry import register_env
register_env(env_name, create_env_with_its)

# ===== 探测空间（真实采样，兼容 Gym/Gymnasium） =====
probe_env = create_env_with_its()

def _force_box_f32(space: Box) -> Box:
    if isinstance(space, Box) and space.dtype != np.float32:
        return Box(
            low=space.low.astype(np.float32),
            high=space.high.astype(np.float32),
            shape=space.shape,
            dtype=np.float32
        )
    return space

def _reset_and_pick_tl(env):
    ret = env.reset()
    obs = ret[0] if isinstance(ret, tuple) else ret
    keys = sorted(list(obs.keys()))
    # 关键规则：Dublin 场景里车辆 id 往往含 '.'，而 TL 不含 '.'
    tl_keys = [k for k in keys if "." not in k]
    if not tl_keys:
        # 兜底：尽可能排除 av/cav 这些明显是车辆的 id
        tl_keys = [k for k in keys if "av" not in k and "cav" not in k]
    if not tl_keys:
        tl_keys = [keys[0]]
    tl_id = tl_keys[0]
    return np.asarray(obs[tl_id], dtype=np.float32).ravel(), tl_id


# CAV 空间尽量沿用环境声明（一般是正确的）
obs_space_av = _force_box_f32(getattr(probe_env, "observation_space_av", getattr(probe_env, "observation_space", None)))
act_space_av = getattr(probe_env, "action_space_av", getattr(probe_env, "action_space", None))
act_space_tl = getattr(probe_env, "action_space_tl", getattr(probe_env, "action_space", None))

# === ITS 开启：双打印（定义层 + 运行层），TL Box 设为无界 ===
if USE_ITS:
    try:
        # 定义层（未包装 base env 的声明空间，用于“全局 add=H*C_total”口径）
        base_env = create_env()  # 未包装
        obs_space_tl_base_decl = getattr(base_env, "observation_space_tl",
                                         getattr(base_env, "observation_space", None))
        base_dim_decl = int(np.prod(getattr(obs_space_tl_base_decl, "shape", (0,)))) if obs_space_tl_base_decl is not None else 0
        try:
            base_env.close()
        except Exception:
            pass

        C_total = 0
        if ITS_CKPT and os.path.isfile(ITS_CKPT):
            payload = torch.load(ITS_CKPT, map_location="cpu")
            meta = payload.get("meta", {})
            C_total = int(meta.get("C", 0))  # 所有 TL 合并的 C
        add_dim_global   = ITS_H_USED * C_total if (C_total > 0 and ITS_H_USED > 0) else 0
        final_dim_global = base_dim_decl + add_dim_global if base_dim_decl > 0 else base_dim_decl

        # 运行层（真实采样单路口观测，用于“局部 add=H*C_per_agent”口径）
        tl_vec, tl_id = _reset_and_pick_tl(probe_env)
        tl_shape      = (tl_vec.size,)
        add_dim_local = ITS_H_USED * ITS_C_PER_AGENT if ITS_H_USED > 0 else 0
        base_dim_local = max(int(tl_shape[0]) - add_dim_local, 0)

        # —— 打印 1：定义层（对齐 cotv_grid）
        print(f"[ITS][obs_space] TL base={base_dim_decl}, add={add_dim_global}, final={final_dim_global}")
        # —— 打印 2：运行层（对齐 cotv_grid_16 风格）
        print(f"[ITS] C_per_agent={ITS_C_PER_AGENT}, H_used={ITS_H_USED}, add_dim={add_dim_local}, TL_dim_final={int(tl_shape[0])}")

    except Exception as e:
        print(f"[ITS][WARN] sample TL obs failed, fallback to declared space: {e}")
        declared = getattr(probe_env, "observation_space_tl", getattr(probe_env, "observation_space", None))
        size = int(np.prod(getattr(declared, "shape", (0,)))) if declared is not None else 0
        tl_shape = (size,) if size > 0 else (128,)  # Dublin 兜底给个保守值
    # 将 TL 的 Box 设为无界，避免前置/后置拼接差异导致越界
    obs_space_tl = Box(
        low=np.full(tl_shape, -np.inf, dtype=np.float32),
        high=np.full(tl_shape,  np.inf, dtype=np.float32),
        dtype=np.float32
    )
else:
    # 未启用 ITS：使用声明空间
    obs_space_tl = _force_box_f32(getattr(probe_env, "observation_space_tl", getattr(probe_env, "observation_space", None)))

try:
    probe_env.close()
except Exception:
    pass


# Register as rllib env
# register_env(env_name, create_env)

# test_env = create_env()
# obs_space_tl = test_env.observation_space_tl
# act_space_tl = test_env.action_space_tl
# obs_space_av = test_env.observation_space_av
# act_space_av = test_env.action_space_av

# --- 用 probe env 探测空间（然后立刻关掉，避免 SUMO 占资源）---
# obs_space_tl = Box(low=np.float32(0.0),  high=np.float32(1.0),  shape=(51,), dtype=np.float32)
# act_space_tl = Discrete(2)
# obs_space_av = Box(low=np.float32(-5.0), high=np.float32(5.0), shape=(9,),  dtype=np.float32)
# act_space_av = Box(low=np.float32(-3.0), high=np.float32(3.0), shape=(1,), dtype=np.float32)


# Setup PG with a single policy graph for all agents
# POLICY_GRAPHS = {'cav': (PPOTFPolicy, obs_space_av, act_space_av, {}),
#                  'tl': (PPOTFPolicy, obs_space_tl, act_space_tl, {})}

# Ray 2.x：policy_class 用 None，表示使用默认 PPO 的 Torch/TF 策略
POLICY_GRAPHS = {
    "cav": (None, obs_space_av, act_space_av, {}),
    "tl":  (None, obs_space_tl, act_space_tl, {}),
}


# def policy_mapping_fn(agent_id):
#     """Map a policy in RLlib."""
#     if "." in agent_id:
#         return "cav"
#     else:
#         return "tl"

# Ray 2.x 会把 episode/worker 等参数也传进来，签名写宽一点更兼容
def policy_mapping_fn(agent_id, episode=None, worker=None, **kwargs):
    # 你原逻辑是：带点号的是车（CAV），否则是信号（TL）
    return "cav" if "." in agent_id else "tl"

policies_to_train = ['cav', 'tl']
