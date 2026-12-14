"""Train the TSC-DelayLight SCNN baseline on tshub / SingleTSCBaselines.

Example (from the project root, with sandbox SUMO on PATH)::

    SUMO_HOME=/path/to/sumo PYTHONPATH=$SUMO_HOME/tools \
    python src/RetroMend/tsc_delaylight/train.py \
      --junction Beijing_Beihuan --env_name easy_low_density \
      --total_timesteps 2000 --num_envs 1 --vec_env dummy

The original TSC-DelayLight code depends on the retired ``aiolos`` simulator;
this entry point re-implements its SCNN feature extractor on the modern
``tshub`` environment exposed by ``SingleTSCBaselines``.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from loguru import logger
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[3]
SINGLE_ROOT = ROOT / "projects" / "SingleTSCBaselines"
for p in (ROOT / "src", SINGLE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from junction_configs import load_junction_config  # noqa: E402
from tsc_algos.rl.unitsa.unitsa_env.make_env import make_env  # noqa: E402
from tsc_algos.rl.utils import linear_schedule  # noqa: E402

from RetroMend.tsc_delaylight.model import TDLSCNN  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="TSC-DelayLight SCNN baseline (tshub)")
    parser.add_argument("--junction", type=str, default="Beijing_Beihuan")
    parser.add_argument("--env_name", type=str, default="easy_low_density")
    parser.add_argument("--total_timesteps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--vec_env", type=str, default="dummy", choices=["dummy", "subproc"])
    parser.add_argument("--checkpoint_freq", type=int, default=20000)
    parser.add_argument("--eval_freq", type=int, default=20000)
    parser.add_argument("--features_dim", type=int, default=64)
    parser.add_argument("--history_len", type=int, default=5)
    parser.add_argument("--max_green", type=int, default=45)
    parser.add_argument("--reward_scale", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--n_steps", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_epochs", type=int, default=10)
    args = parser.parse_args()

    if not os.environ.get("SUMO_HOME"):
        raise SystemExit("SUMO_HOME is not set; use SUMO 1.24 tools (not eclipse-sumo 1.16).")

    cfg = load_junction_config(args.junction, args.env_name)
    out_dir = ROOT / "artifacts" / "tscdl" / f"tdl_scnn_{args.junction}_{args.env_name}"
    log_dir = out_dir / "log"
    model_dir = out_dir / "model"
    tensorboard_dir = out_dir / "tensorboard"
    for p in (log_dir, model_dir, tensorboard_dir):
        p.mkdir(parents=True, exist_ok=True)

    params = {
        "tls_id": cfg["tls_id"],
        "num_seconds": cfg["num_seconds"],
        "num_phases": cfg["num_phases"],
        "sumo_cfg": cfg["sumo_cfg"],
        "net_file": cfg["net_file"],
        "use_gui": False,
        "log_file": str(log_dir),
        "reward_scale": args.reward_scale,
        "history_len": args.history_len,
        "max_green": args.max_green,
    }
    env_fns = [make_env(env_index=f"{i}", **params) for i in range(args.num_envs)]
    env = SubprocVecEnv(env_fns) if args.vec_env == "subproc" else DummyVecEnv(env_fns)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    eval_params = dict(params)
    eval_env = DummyVecEnv([make_env(env_index="eval", **eval_params)])
    eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False,
                            training=False, gamma=0.99)

    callbacks = [
        CheckpointCallback(save_freq=args.checkpoint_freq,
                           save_path=str(model_dir), name_prefix="tdl_scnn"),
        EvalCallback(eval_env, eval_freq=args.eval_freq,
                     best_model_save_path=str(model_dir), verbose=1),
    ]

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=linear_schedule(args.learning_rate),
        policy_kwargs=dict(
            features_extractor_class=TDLSCNN,
            features_extractor_kwargs=dict(features_dim=args.features_dim),
        ),
        tensorboard_log=str(tensorboard_dir),
        device=torch.device("cpu"),
    )
    model.learn(total_timesteps=args.total_timesteps,
                callback=CallbackList(callbacks),
                tb_log_name="tdl_scnn")
    model.save(str(model_dir / "final_model.zip"))
    env.save(str(model_dir / "vec_normalize.pkl"))
    print(f"done: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
