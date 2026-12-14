"""Runner script for single and multiagent reinforcement learning experiments (SUMO-aware).

Usage:
  python train_ppo1.py EXP_CONFIG [--num_steps 150] [--sumo_binary /usr/bin/sumo] [--render]
"""
import argparse
import json
import os
import sys
import time
import warnings
import torch
from copy import deepcopy

from flow.utils.rllib import FlowParamsEncoder
from flow.utils.registry import make_create_env
from ray import tune,air
from ray.rllib.models import ModelCatalog
from flow.envs.multiagent.its_two_branch_model import ITSTwoBranchModel, register_its_two_branch_model

# Research code lives in src/cotvts; keep flow/ as a thin vendored framework.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


# TODO
# import random, numpy as np, torch
# SEED = 32
# random.seed(SEED)
# np.random.seed(SEED)
# torch.manual_seed(SEED)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed_all(SEED)

# 关闭特定告警
warnings.filterwarnings("ignore", message=".*CUBLAS_WORKSPACE_CONFIG.*")
warnings.filterwarnings("ignore", message=".*enable_nested_tensor is True.*")
warnings.filterwarnings("ignore", module="gymnasium")

# TODO
class PrettyPrintCallback(tune.Callback):
    def __init__(self, num_cpus=0, num_gpus=0, total_steps=0):
        super().__init__()
        self.iter_count = 0
        self.num_cpus = num_cpus
        self.num_gpus = num_gpus
        self.start_time = time.time()
        # Shared progress file for scripts/progress.py; never break training.
        self.progress = None
        try:
            from cotvts.utils.progress import ProgressReporter
            run_name = os.getenv("RAY_EXPERIMENT_NAME") or (
                f"SEED{os.getenv('SEED', '?')}"
            )
            self.progress = ProgressReporter(
                name=run_name, total=int(total_steps or 0),
                unit="iter", kind="rl", key=run_name,
            )
        except Exception:
            self.progress = None

    def on_trial_result(self, iteration, trials, trial, result, **info):
        self.iter_count += 1

        # --- 迭代号安全转换 ---
        raw_iter = result.get("training_iteration", self.iter_count)
        try:
            iter_no = int(raw_iter) if raw_iter is not None else self.iter_count
        except Exception:
            iter_no = self.iter_count

        # --- 安全取值 + 兜底 ---
        def safe(v, ndigits=3):
            try:
                return f"{float(v):.{ndigits}f}"
            except Exception:
                return "   n/a   "

        ep_reward_mean = result.get("episode_reward_mean", 0)
        ep_reward_min  = result.get("episode_reward_min", 0)
        ep_reward_max  = result.get("episode_reward_max", 0)
        ep_len_mean    = result.get("episode_len_mean", 0)

        elapsed_minutes = (time.time() - self.start_time) / 60.0

        # --- 格式化输出 ---
        print("=" * 95)
        print(f"{trial.experiment_tag}  [trial_id={trial.trial_id}]".center(95))
        print(" Iter |  Elapsed(min) | EpRewardMean |  EpRewardMin |  EpRewardMax |  EpLenMean | CPUs | GPUs")
        print("-" * 95)
        print(f"{iter_no:5d} | {safe(elapsed_minutes,2):>12} | {safe(ep_reward_mean):>12} | "
              f"{safe(ep_reward_min):>12} | {safe(ep_reward_max):>12} | {safe(ep_len_mean,2):>11} | "
              f"{int(self.num_cpus):4d} | {int(self.num_gpus):4d}")
        print("=" * 95)

        if self.progress is not None:
            self.progress.update(
                iter_no,
                episode_reward_mean=float(ep_reward_mean or 0.0),
                episode_len_mean=float(ep_len_mean or 0.0),
            )

    def on_trial_complete(self, iteration, trials, trial, **info):
        if self.progress is not None:
            self.progress.finish()

    def on_trial_error(self, iteration, trials, trial, **info):
        if self.progress is not None:
            self.progress.fail()



def parse_args(args):
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="PPO trainer with explicit SUMO binary injection.",
        epilog="python train_ppo1.py EXP_CONFIG [--sumo_binary sumo|sumo-gui] [--render]"
    )
    # required
    parser.add_argument(
        'exp_config', type=str,
        help='Name of the experiment configuration in exp_configs/rl/singleagent or /multiagent.'
    )
    # optional
    parser.add_argument('--rl_trainer', type=str, default="rllib")
    parser.add_argument('--num_cpus', type=int, default=1)
    parser.add_argument('--num_steps', type=int, default=999)
    parser.add_argument('--rollout_size', type=int, default=1000)
    parser.add_argument('--checkpoint_path', type=str, default=None)

    # ★ 新增：SUMO 相关
    parser.add_argument(
        '--sumo_binary', type=str, default=None,
        help="Path or name of SUMO binary: 'sumo' / 'sumo-gui' or absolute path."
    )
    parser.add_argument(
        '--render', action='store_true',
        help="If set, prefer GUI (sumo-gui) and turn on rendering."
    )
    return parser.parse_known_args(args)[0]
    #

def setup_exps_rllib(flow_params,
                     n_cpus,
                     n_rollouts,
                     policy_graphs=None,
                     policy_mapping_fn=None,
                     policies_to_train=None):
    from ray import tune
    from ray.tune.registry import register_env, get_trainable_cls
    try:
        from ray.rllib.agents.agent import get_agent_class as _get_algo_cls  # Ray <=1.0
    except ImportError:
        try:
            from ray.rllib.agents.registry import get_agent_class as _get_algo_cls  # Ray 1.x
        except ImportError:
            from ray.rllib.algorithms.registry import get_algorithm_class as _get_algo_cls  # Ray 2.x

    horizon = flow_params['env'].horizon
    alg_run = "PPO"

    algo_cls = get_trainable_cls(alg_run)
    try:
        config = deepcopy(algo_cls._default_config)
    except AttributeError:
        base_cfg = algo_cls.get_default_config()
        config = base_cfg.to_dict() if hasattr(base_cfg, "to_dict") else dict(base_cfg)

    config.setdefault("env_config", {})
    config.setdefault("multiagent", {})
    config.setdefault("model", {})
    #config["num_workers"] = n_cpus

    # —— 环境注册保持不变 ——
    # create_env, gym_name = make_create_env(params=flow_params)
    # register_env(gym_name, create_env)
    # config["env"] = gym_name

    # —— 这里只拿 gym_name，不再注册 env，避免覆盖 train_rllib 里带 wrapper 的版本 ——
    from flow.utils.registry import make_create_env
    _, gym_name = make_create_env(params=flow_params)
    config["env"] = gym_name

    # ====== PPO 训练超参（保持原有设置）======
    #train_batch_size 必须是 num_rollout_workers * num_envs_per_worker * rollout_fragment_length 的整数倍（或在 ±10% 内
    #config["train_batch_size"] = 36000 # horizon * n_rollouts # 720*15
    config["rollout_fragment_length"] = 720
    # Must be a multiple of num_workers * rollout_fragment_length.
    # 15 workers -> 10800 (same as before); 13 workers -> 9360.
    config["train_batch_size"] = int(n_cpus) * int(config["rollout_fragment_length"])
    config["sgd_minibatch_size"] = 4096  # ≤ train_batch_size 即可

    # 1×1
    # config["gamma"] = 0.995 #0.999
    # config["model"].update({"fcnet_hiddens": [64, 64, 64]})
    # config["use_gae"] = True
    # config["lambda"] = 0.97 #0.97
    # config["kl_target"] = 0.02 #0.02
    # config["num_sgd_iter"] = 10
    # config["lr"] = 1e-4

    # 1×6 / general: allow the runner/config to set RL gamma explicitly.
    config["gamma"] = float(os.getenv("RL_GAMMA", "0.999"))
    config["model"].update({"fcnet_hiddens": [64, 64, 64]})
    config["use_gae"] = True
    config["lambda"] = 0.97 #0.97
    config["kl_target"] = 0.02 #0.02
    config["num_sgd_iter"] = 10
    config["lr"] = 1e-4

    # 这里只注册，不在全局 model 里启用
    register_its_two_branch_model()

    # ====== 关键：让 RL 完全用 CPU，预测器自己用 GPU ======
    config["framework"] = "torch"
    config["horizon"] = horizon

    # —— 资源相关 ——
    config["num_workers"] = n_cpus  # 原 1  → 改为 n_cpus（例如 15）
    config["num_gpus"] = 1  # 原 0.0 → 改为 1（Learner 用 GPU）
    config["num_gpus_per_worker"] = 0  # 原 1.0 → 改为 0（Worker 不占 GPU）

    config["remote_worker_envs"] = False
    config["num_envs_per_worker"] = 1  # 原 15  → 改为 1（改用多 worker 并行）
    config["num_cpus_for_local_worker"] = 1
    config["num_cpus_per_worker"] = 1  # 原 15  → 改为 1（每个 worker 分 1 核即可）


    config["timesteps_per_iteration"] = horizon * n_rollouts
    config['no_done_at_end'] = True
    config['log_level'] = "ERROR"
    config["seed"] = int(os.getenv("SEED", "42"))  # ★ 与 runner/SEED 保持一致

    flow_json = json.dumps(flow_params, cls=FlowParamsEncoder, sort_keys=True, indent=4)
    config['env_config']['flow_params'] = flow_json
    config['env_config']['run'] = alg_run

    if policy_graphs is not None:
        print("policy_graphs", policy_graphs)
        config['multiagent'].update({'policies': policy_graphs})
    if policy_mapping_fn is not None:
        config['multiagent'].update({'policy_mapping_fn': policy_mapping_fn})
    if policies_to_train is not None:
        config['multiagent'].update({'policies_to_train': policies_to_train})

    # create_env, gym_name = make_create_env(params=flow_params)
    # register_env(gym_name, create_env)
    return alg_run, gym_name, config


def _inject_sumo_binary(flow_params, flags):
    # 兼容两种 key：sim / sim_params
    sim = flow_params.get('sim') or flow_params.get('sim_params')
    if sim is None:
        return

    want_gui = bool(flags.render)
    user_bin = flags.sumo_binary

    if want_gui:
        bin_to_use = user_bin or "sumo-gui"
        if hasattr(sim, "sumo_gui"):
            sim.sumo_gui = bin_to_use
        if hasattr(sim, "sumo_binary"):
            sim.sumo_binary = bin_to_use
        if hasattr(sim, "render"):
            sim.render = True
    else:
        bin_to_use = user_bin or "sumo"
        if hasattr(sim, "sumo_binary"):
            sim.sumo_binary = bin_to_use
        if hasattr(sim, "sumo_gui"):
            sim.sumo_gui = bin_to_use
        if hasattr(sim, "render"):
            try:
                sim.render = False
            except Exception:
                pass

    if hasattr(sim, "restart_instance"):
        try:
            sim.restart_instance = True
        except Exception:
            pass

def train_vdn_rllib(flow_params, flags, create_env, gym_name, n_cpus):
    """A2: VDN joint-TL Q with a frozen CoTV CAV policy (Ray DQN)."""
    import ray
    from ray import tune, air
    from ray.rllib.models import ModelCatalog
    from ray.tune.registry import register_env
    from ray.rllib.algorithms.dqn import DQNConfig
    from cotvts.control.frozen_cav import FrozenCAVJointWrapper
    from cotvts.policies.vdn_joint_model import VDNJointQModel

    n_tl = int(os.getenv("VDN_N_TL", "6"))
    tl_obs_dim = int(os.getenv("VDN_TL_OBS_DIM", "27"))
    cav_ckpt = os.getenv("VDN_CAV_CKPT", "").strip()
    if not cav_ckpt:
        raise ValueError("VDN=1 requires VDN_CAV_CKPT")
    seed = int(os.getenv("SEED", "42"))

    def create_env_vdn(config=None):
        base_env = create_env(config)
        env = FrozenCAVJointWrapper(
            base_env, cav_checkpoint=cav_ckpt,
            n_tl=n_tl, tl_obs_dim=tl_obs_dim,
        )
        print(f"[VDN] wrapped env {gym_name}; n_tl={n_tl}, "
              f"actions={env.action_space.n}, obs={env.observation_space.shape}")
        return env

    register_env(gym_name, create_env_vdn)
    ModelCatalog.register_custom_model("vdn_joint", VDNJointQModel)

    flow_json = json.dumps(flow_params, cls=FlowParamsEncoder, sort_keys=True)
    flow_examples = os.path.dirname(os.path.abspath(__file__))
    ray.shutdown()
    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        num_cpus=n_cpus + 1,
        runtime_env={"env_vars": {
            "ITS_SCEN": flow_params.get("exp_tag", gym_name),
            "WORKER_INDEX": "0",
            "PYTHONPATH": os.pathsep.join([
                _SRC, flow_examples,
                os.environ.get("PYTHONPATH", ""),
            ]),
        }},
    )

    config = (
        DQNConfig()
        .environment(env=gym_name, env_config={
            "flow_params": flow_json, "run": "DQN",
        })
        .framework("torch")
        .training(
            gamma=float(os.getenv("RL_GAMMA", "0.999")),
            lr=float(os.getenv("VDN_LR", "5e-4")),
            train_batch_size=int(os.getenv("VDN_BATCH", str(n_cpus * 720))),
            target_network_update_freq=int(
                os.getenv("VDN_TARGET_FREQ", "500")
            ),
            num_steps_sampled_before_learning_starts=int(
                os.getenv("VDN_LEARNING_STARTS", "10000")
            ),
            double_q=True,
            dueling=False,
            hiddens=[],
            n_step=1,
            replay_buffer_config={
                "type": "ReplayBuffer",
                "capacity": int(os.getenv("VDN_BUFFER", "200000")),
            },
            model={
                "custom_model": "vdn_joint",
                "custom_model_config": {
                    "n_tl": n_tl,
                    "tl_obs_dim": tl_obs_dim,
                    "hidden": int(os.getenv("VDN_HIDDEN", "64")),
                },
            },
        )
        .exploration(exploration_config={
            "type": "EpsilonGreedy",
            "initial_epsilon": float(os.getenv("VDN_EPS0", "1.0")),
            "final_epsilon": float(os.getenv("VDN_EPS1", "0.01")),
            "epsilon_timesteps": int(os.getenv("VDN_EPS_STEPS", "40000")),
        })
        .rollouts(
            num_rollout_workers=n_cpus,
            num_envs_per_worker=1,
            rollout_fragment_length=720,
            batch_mode="truncate_episodes",
            remote_worker_envs=False,
        )
        .resources(
            num_gpus=1,
            num_cpus_per_worker=1,
            num_cpus_for_local_worker=1,
        )
        .debugging(seed=seed, log_level="ERROR")
    )
    config.disable_env_checking = True
    run_config = air.RunConfig(
        name=os.getenv("RAY_EXPERIMENT_NAME", gym_name),
        stop={"training_iteration": int(flags.num_steps)},
        failure_config=air.FailureConfig(max_failures=0),
        checkpoint_config=air.CheckpointConfig(
            checkpoint_frequency=5,
            checkpoint_at_end=True,
            num_to_keep=5,
        ),
        verbose=0,
        callbacks=[PrettyPrintCallback(
            num_cpus=n_cpus, num_gpus=1, total_steps=int(flags.num_steps),
        )],
    )
    tuner = tune.Tuner(
        "DQN", run_config=run_config,
        param_space=config.to_dict(),
    )
    tuner.fit()


def train_rllib(submodule, flags):
    import ray
    import os
    import random
    import torch
    import numpy as np
    from flow.utils.registry import make_create_env
    from ray.tune.registry import register_env

    # P0: seed Python/NumPy/Torch in the driver; Ray workers get config["seed"].
    seed = int(os.getenv("SEED", "42"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[seed] SEED={seed} (PYTHONHASHSEED={os.getenv('PYTHONHASHSEED')})")

    # === 获取 flow_params ===
    flow_params = submodule.flow_params
    scen_tag = flow_params.get("exp_tag", None)
    scen_name = scen_tag or getattr(flags, "exp_config", "default_scen")
    print(f"[ITS][Main] Scene: {scen_name}")

    # ★ 注入 SUMO 二进制/渲染设置
    _inject_sumo_binary(flow_params, flags)

    # === 读取 ITS 相关开关 ===
    use_its = os.getenv("USE_ITS", "0") == "1"
    use_pfcc = os.getenv("PFCC", "0") == "1"
    use_graph_obs = os.getenv("GRAPH_OBS", "0") == "1"
    use_graph_ctde = os.getenv("GRAPH_CTDE", "0") == "1"
    use_b1_aux = os.getenv("B1_AUX", "0") == "1"
    use_vdn = os.getenv("VDN", "0") == "1"
    use_central_tl = os.getenv("CENTRAL_TL", "0") == "1"
    use_ctde = os.getenv("CTDE", "0") == "1"
    use_coop = os.getenv("COOP_REWARD", "0") == "1"
    use_aug_obs = os.getenv("ITS_USE_AUG_OBS", "1") == "1"   # 默认 1：按原来“拼接预测”模式
    print(f"[wrappers] its={int(use_its)} pfcc={int(use_pfcc)} "
          f"graph_obs={int(use_graph_obs)} graph_ctde={int(use_graph_ctde)} "
          f"b1_aux={int(use_b1_aux)} vdn={int(use_vdn)} "
          f"central_tl={int(use_central_tl)} ctde={int(use_ctde)} "
          f"coop={int(use_coop)}")
    if use_pfcc and use_its:
        raise RuntimeError(
            "PFCC=1 and USE_ITS=1 are mutually exclusive; PFCC wraps the "
            "plain CoTV env and uses its own frozen GA-ACP checkpoint."
        )
    if use_graph_obs and (use_pfcc or use_its):
        raise RuntimeError(
            "GRAPH_OBS=1 is exclusive with PFCC/USE_ITS in this pilot; "
            "compose wrappers only after the graph-observation baseline."
        )
    if use_central_tl and (use_pfcc or use_its or use_graph_obs):
        raise RuntimeError(
            "CENTRAL_TL=1 is exclusive with PFCC/USE_ITS/GRAPH_OBS"
        )
    if use_ctde and (use_pfcc or use_its or use_graph_obs or use_central_tl):
        raise RuntimeError(
            "CTDE=1 is exclusive with PFCC/USE_ITS/GRAPH_OBS/CENTRAL_TL"
        )
    if use_graph_ctde and (use_pfcc or use_its or use_graph_obs
                           or use_central_tl or use_ctde or use_coop
                           or use_b1_aux):
        raise RuntimeError(
            "GRAPH_CTDE=1 is exclusive with PFCC/USE_ITS/GRAPH_OBS/"
            "CENTRAL_TL/CTDE/COOP_REWARD/B1_AUX"
        )
    if use_b1_aux and (use_pfcc or use_its or use_graph_obs
                       or use_central_tl or use_ctde or use_graph_ctde
                       or use_coop or use_vdn):
        raise RuntimeError(
            "B1_AUX=1 is exclusive with PFCC/USE_ITS/GRAPH_OBS/"
            "CENTRAL_TL/CTDE/GRAPH_CTDE/COOP_REWARD/VDN"
        )
    if use_vdn and (use_pfcc or use_its or use_graph_obs
                    or use_central_tl or use_ctde or use_graph_ctde
                    or use_coop or use_b1_aux):
        raise RuntimeError(
            "VDN=1 is exclusive with PFCC/USE_ITS/GRAPH_OBS/"
            "CENTRAL_TL/CTDE/GRAPH_CTDE/COOP_REWARD/B1_AUX"
        )
    if use_coop and (use_pfcc or use_its or use_graph_obs
                     or use_central_tl or use_ctde or use_graph_ctde
                     or use_b1_aux):
        raise RuntimeError(
            "COOP_REWARD=1 is exclusive with PFCC/USE_ITS/GRAPH_OBS/"
            "CENTRAL_TL/CTDE/GRAPH_CTDE/B1_AUX"
        )
    if use_pfcc:
        rl_gamma = float(os.getenv("RL_GAMMA", "0.999"))
        pfcc_gamma = float(os.getenv("PFCC_GAMMA", "0.999"))
        if abs(rl_gamma - pfcc_gamma) > 1e-12:
            raise RuntimeError(
                f"PFCC_GAMMA={pfcc_gamma} must equal RL gamma={rl_gamma}; "
                "PBRS invariance depends on using the same discount."
            )

    # === 注册环境 + 自动注入 ITSPredictorWrapper ===
    create_env, gym_name = make_create_env(params=flow_params)

    if use_vdn:
        vdn_cpus = int(os.getenv("N_CPUS", "13"))
        train_vdn_rllib(
            flow_params, flags, create_env, gym_name, vdn_cpus
        )
        return

    if use_central_tl:
        def create_env_with_central(config=None):
            base_env = create_env(config)
            from cotvts.control.centralized_tl import CentralizedTLWrapper
            env_wrapped = CentralizedTLWrapper(
                base_env,
                max_tl=int(os.getenv("CENTRAL_MAX_TL", "10")),
                n_features=int(os.getenv("CENTRAL_FEATURES", "25")),
                completion_bonus=float(
                    os.getenv("CENTRAL_COMPLETION_BONUS", "0.0")
                ),
                unserved_lambda=float(
                    os.getenv("CENTRAL_UNSERVED_LAMBDA", "0.0")
                ),
                terminal_active_penalty=float(
                    os.getenv("CENTRAL_TERMINAL_PENALTY", "0.0")
                ),
                obs_mode=os.getenv("CENTRAL_OBS_MODE", "canonical"),
                raw_dim=int(os.getenv("CENTRAL_RAW_DIM", "64")),
            )
            print(f"[CENTRAL_TL] wrapped env {gym_name}")
            return env_wrapped

        register_env(gym_name, create_env_with_central)
    elif use_ctde:
        def create_env_with_ctde(config=None):
            base_env = create_env(config)
            from cotvts.control.global_state import GlobalStateCTDEWrapper
            env_wrapped = GlobalStateCTDEWrapper(
                base_env,
                max_tl=int(os.getenv("CTDE_MAX_TL", "10")),
            )
            print(f"[CTDE] wrapped env {gym_name}; "
                  f"obs_tl={env_wrapped.observation_space_tl.shape[0]}")
            return env_wrapped

        register_env(gym_name, create_env_with_ctde)
    elif use_graph_ctde:
        def create_env_with_graph_ctde(config=None):
            base_env = create_env(config)
            from cotvts.control.graph_ctde import GraphCTDEWrapper
            env_wrapped = GraphCTDEWrapper(
                base_env,
                max_tl=int(os.getenv("GRAPH_CTDE_MAX_TL", "10")),
                k_neighbors=int(os.getenv("GRAPH_CTDE_K", "4")),
                node_features=int(
                    os.getenv("GRAPH_CTDE_CANONICAL_DIM", "25")
                ),
                use_base_obs=os.getenv(
                    "GRAPH_CTDE_BASE_OBS", "0"
                ) == "1",
                base_dim=int(os.getenv("GRAPH_CTDE_BASE_DIM", "29")),
                global_per_tl=int(
                    os.getenv("GRAPH_CTDE_GLOBAL_PER_TL", "7")
                ),
            )
            print(f"[GRAPH_CTDE] wrapped env {gym_name}; "
                  f"obs_tl={env_wrapped.observation_space_tl.shape[0]} "
                  f"k={env_wrapped.k} max_tl={env_wrapped.max_tl}")
            return env_wrapped

        register_env(gym_name, create_env_with_graph_ctde)
    elif use_coop:
        def create_env_with_coop(config=None):
            base_env = create_env(config)
            from cotvts.control.coop_reward import CooperativeRewardWrapper
            env_wrapped = CooperativeRewardWrapper(
                base_env,
                lambda_=float(os.getenv("COOP_LAMBDA", "0.5")),
            )
            print(f"[COOP] wrapped env {gym_name}; "
                  f"lambda={env_wrapped.lambda_}")
            return env_wrapped

        register_env(gym_name, create_env_with_coop)
    elif use_graph_obs:
        def create_env_with_graph(config=None):
            base_env = create_env(config)
            from cotvts.control.graph_obs import GraphObsWrapper
            n_feat = int(os.getenv("GRAPH_OBS_DIM", "7"))
            env_wrapped = GraphObsWrapper(base_env, n_features=n_feat)
            print(f"[GRAPH] wrapped env {gym_name}; neighbour features={n_feat}")
            return env_wrapped

        register_env(gym_name, create_env_with_graph)
    elif use_pfcc:
        def create_env_with_pfcc(config=None):
            base_env = create_env(config)
            from cotvts.control.pfcc_wrapper import PFCCWrapper
            ckpt = os.getenv("PFCC_CKPT", "").strip()
            if not ckpt:
                raise ValueError("PFCC=1 requires PFCC_CKPT")
            env_wrapped = PFCCWrapper(
                base_env,
                ckpt_path=ckpt,
                lookahead=os.getenv("PFCC_LOOKAHEAD", "0") == "1",
                pbrs=os.getenv("PFCC_PBRS", "1") == "1",
                gamma=float(os.getenv("PFCC_GAMMA", "0.999")),
                risk_lambda=float(os.getenv("PFCC_RISK_LAMBDA", "0.5")),
                history_len=int(os.getenv("PFCC_HISTORY", "24")),
                frame_skip=int(os.getenv("PFCC_FRAME_SKIP", "2")),
                min_green_steps=int(os.getenv("PFCC_MIN_GREEN", "10")),
                max_green_steps=int(os.getenv("PFCC_MAX_GREEN", "30")),
                lookahead_margin=float(os.getenv("PFCC_MARGIN", "0.0")),
                queue_agg=os.getenv("PFCC_QUEUE_AGG", "max"),
                potential_agg=os.getenv("PFCC_PHI_AGG", "mean"),
                queue_calibration=os.getenv("PFCC_QUEUE_CALIB", "calibrated"),
                phi_scale=float(os.getenv("PFCC_PHI_SCALE", "1.0")),
                phi_mode=os.getenv("PFCC_PHI_MODE", "reference"),
                phi_variable=os.getenv("PFCC_PHI_VARIABLE", "queue"),
                phi_max_combos=int(os.getenv("PFCC_PHI_MAX_COMBOS", "64")),
                risk_mask=os.getenv("PFCC_RISK_MASK", "0") == "1",
                risk_calib=(os.getenv("PFCC_RISK_CALIB", "").strip()
                            or None),
                risk_threshold_quantile=float(
                    os.getenv("PFCC_RISK_TAU", "0.6")
                ),
                risk_alpha=float(os.getenv("PFCC_RISK_ALPHA", "0.2")),
                num_observed=(
                    int(os.environ["PFCC_NUM_OBSERVED"])
                    if os.getenv("PFCC_NUM_OBSERVED") else None
                ),
                mpc=os.getenv("PFCC_MPC", "0") == "1",
                mpc_margin=float(os.getenv("PFCC_MPC_MARGIN", "0.0")),
                mpc_risk_lambda=float(
                    os.getenv("PFCC_MPC_RISK_LAMBDA", "0.0")
                ),
                mpc_plan_every=int(os.getenv("PFCC_MPC_PLAN_EVERY", "6")),
                mpc_switch_frames=os.getenv(
                    "PFCC_MPC_SWITCH_FRAMES", "0,3,6,9"
                ),
            )
            print(f"[PFCC] wrapped env {gym_name}; ckpt={ckpt}; "
                  f"lookahead={env_wrapped.lookahead}, pbrs={env_wrapped.pbrs}")
            return env_wrapped

        register_env(gym_name, create_env_with_pfcc)
    elif use_its:
        def create_env_with_its(config=None):
            """自动包裹纯在线 iTransformer 预测器"""
            base_env = create_env(config)
            idx = 0
            if config is not None:
                if hasattr(config, "worker_index"):
                    idx = config.worker_index
                elif isinstance(config, dict):
                    idx = config.get("worker_index", 0)

            try:
                from flow.envs.multiagent.iTransformer import ITSPredictorWrapper
                env_wrapped = ITSPredictorWrapper(
                    base_env,
                    ckpt_path=None,
                    h_used=int(os.getenv("ITS_H_USED", "3")),
                    worker_idx=idx
                )
                print(f"[ITS] Enabled online iTransformer predictor for env: {gym_name}")
                print(f"[ITS] Init Predictor: Env={gym_name}, Worker={idx}")
                return env_wrapped
            except Exception as e:
                print(f"[ITS][WARN] Predictor wrapper failed, fallback to base env: {e}")
                return base_env

        register_env(gym_name, create_env_with_its)
    else:
        # 纯 CoTV：直接注册原始 env，不做任何 wrapper
        register_env(gym_name, create_env)
        print(f"[ITS] USE_ITS=0, run pure CoTV env (no predictor wrapper)")

    # === 准备 RLlib 训练配置 ===
    # Worker count is overridable from the runner/config so we can leave
    # headroom for PyCharm and the OS on a 16-core machine.
    n_cpus = int(os.getenv("N_CPUS", getattr(submodule, "N_CPUS", 15)))
    n_rollouts = int(os.getenv("N_ROLLOUTS", getattr(submodule, "N_ROLLOUTS", n_cpus)))
    policy_graphs = getattr(submodule, "POLICY_GRAPHS", None)
    policy_mapping_fn = getattr(submodule, "policy_mapping_fn", None)
    policies_to_train = getattr(submodule, "policies_to_train", None)

    # === 只在“RL 真的看到拼接后的 obs”时才给 tl 策略挂两分支模型 ===
    # 条件：USE_ITS=1 且 ITS_USE_AUG_OBS=1
    if policy_graphs is not None and use_its and use_aug_obs:
        new_policy_graphs = {}
        for pid, (pol_cls, obs_space, act_space, pol_conf) in policy_graphs.items():
            pol_conf = pol_conf or {}

            if pid == "tl":
                # 根据当前 obs_space 推断总维度
                if hasattr(obs_space, "shape") and obs_space.shape is not None:
                    obs_size = int(np.prod(obs_space.shape))
                else:
                    obs_size = 27  # 兜底

                # 原始 TL base obs 长度动态计算（不再硬编码 27 / 15）。
                # obs_size = base_len + ITS_H_USED * ITS_C_PER_AGENT
                h_used_cfg = int(os.getenv("ITS_H_USED", "3"))
                c_pa_cfg = int(os.getenv("ITS_C_PER_AGENT", "16"))
                base_len = obs_size - h_used_cfg * c_pa_cfg
                if base_len <= 0:
                    raise ValueError(
                        f"Cannot infer base_len: obs_size={obs_size}, "
                        f"ITS_H_USED={h_used_cfg}, ITS_C_PER_AGENT={c_pa_cfg}. "
                        "Check the env config and USE_ITS settings."
                    )

                pol_conf = {
                    **pol_conf,
                    "model": {
                        "custom_model": "its_two_branch",
                        "custom_model_config": {
                            "base_len": base_len,
                        },
                    },
                }

                print(f"[ITS] Attach ITSTwoBranchModel to 'tl' policy: "
                      f"obs_size={obs_size}, base_len={base_len}")

            new_policy_graphs[pid] = (pol_cls, obs_space, act_space, pol_conf)

        policy_graphs = new_policy_graphs
    else:
        # 说明现在要么没多智能体策略，要么在“影子模式”：预测器只训练/打日志，不改 RL 结构
        if use_its and not use_aug_obs:
            print("[ITS] USE_ITS=1, ITS_USE_AUG_OBS=0 -> predictor runs in SHADOW mode "
                  "(RL sees original TL obs + default FC model).")

    # === 构造 PPO 配置 ===
    alg_run, _, config = setup_exps_rllib(
        flow_params, n_cpus, n_rollouts,
        policy_graphs, policy_mapping_fn, policies_to_train)

    # === 初始化 Ray ===
    ray.shutdown()
    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        num_cpus=n_cpus + 1,
        runtime_env={"env_vars": {
            "ITS_SCEN": scen_name,
            "WORKER_INDEX": "0",
            # Ray actors are separate processes: make the research package
            # importable there too (custom policies/models live in src/).
            "PYTHONPATH": _SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
        }}
    )

    # === PPO 训练 ===
    config["disable_env_checking"] = True
    num_gpus = config.get("num_gpus", 0)
    run_config = air.RunConfig(
        name=os.getenv("RAY_EXPERIMENT_NAME", scen_name),
        stop={"training_iteration": int(flags.num_steps)},
        failure_config=air.FailureConfig(max_failures=0),
        checkpoint_config=air.CheckpointConfig(
            checkpoint_frequency=5,
            checkpoint_at_end=True,
            num_to_keep=5
        ),
        verbose=0,
        callbacks=[PrettyPrintCallback(
            num_cpus=n_cpus, num_gpus=num_gpus,
            total_steps=int(flags.num_steps),
        )],
    )

    tuner = tune.Tuner(
        alg_run,
        run_config=run_config,
        param_space={**config, "env": gym_name},
    )

    tuner.fit()


def _guard_formal_training(flags) -> None:
    """Refuse raw long runs; formal training must go through run_experiment.

    ``scripts/run_experiment.py`` sets RAY_EXPERIMENT_NAME (and this guard also
    accepts COTVS_RUN_ID).  Direct invocations with --num_steps > 1 are almost
    always a mistake: they lack run_id, config/git snapshots, registry and the
    progress window.  One-iteration smokes stay allowed.
    """
    if int(getattr(flags, "num_steps", 0)) <= 1:
        return
    if (os.environ.get("RAY_EXPERIMENT_NAME")
            or os.environ.get("COTVS_RUN_ID")
            or os.environ.get("COTVTS_ALLOW_RAW_TRAIN") == "1"):
        return
    raise SystemExit(
        "Refusing raw long training (num_steps={}). Formal runs must use:\n"
        "  scripts/launch_training.sh configs/experiments/<id>.yaml <seed...>\n"
        "Raw `python flow/examples/train_ppo1.py ... --num_steps N` is only "
        "for 1-iteration smoke tests.\n"
        "For an intentional debug run set COTVTS_ALLOW_RAW_TRAIN=1."
        .format(flags.num_steps)
    )


def main(args):
    flags = parse_args(args)
    _guard_formal_training(flags)

    module = __import__("exp_configs.rl.singleagent", fromlist=[flags.exp_config])
    module_ma = __import__("exp_configs.rl.multiagent", fromlist=[flags.exp_config])

    if hasattr(module, flags.exp_config):
        submodule = getattr(module, flags.exp_config)
    elif hasattr(module_ma, flags.exp_config):
        submodule = getattr(module_ma, flags.exp_config)
        assert flags.rl_trainer.lower() in ["rllib", "h-baselines"], \
            "Multiagent experiments require RLlib."
    else:
        raise ValueError("Unable to find experiment config.")

    train_rllib(submodule, flags)


if __name__ == "__main__":
    main(sys.argv[1:])
