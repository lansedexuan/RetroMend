"""Train the full TSC-DelayLight baseline (SCNN / Inference_SCNN) on tshub.

This is the E1 baseline for docs/28: original observation/reward layout,
choose-next-phase actions, PPO with the paper's Stage-2 action refinement
(``--model inference_scnn``) or plain SCNN (``--model scnn``).

Example::

    SUMO_HOME=/path/to/sumo PYTHONPATH=$SUMO_HOME/tools:src \
    python src/RetroMend/tsc_delaylight/train_full.py \
      --scenario train_four_345 --model inference_scnn \
      --total_timesteps 100000 --num_envs 4 --vec_env subproc --seed 1
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
for p in (str(SRC),):
    if p not in sys.path:
        sys.path.insert(0, p)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from RetroMend.tsc_delaylight.full_env import FrameStackDelay, SCENARIOS, TSCDelayLightEnv
from RetroMend.tsc_delaylight.full_models import EAttention, Inference_SCNN, SCNN
from RetroMend.comparisons.tg_maddpg.gat import GATExtractor
from RetroMend.methods.RetroMend import RetroMend
from RetroMend.methods.prediction_augment import PredictionAugment
from RetroMend.comparisons.hybrid_cnn_lstm_ppo.augment import PredictionAugmentCNN


def linear_schedule(initial_value: float):
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value

    return func


class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, save_path: Path, save_freq: int = 20000, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = Path(save_path)
        self.save_freq = int(save_freq)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            env = self.model.get_env()
            if isinstance(env, VecNormalize):
                env.save(str(self.save_path / "vec_normalize.pkl"))
        return True


def make_env(args, env_index: int, eval_mode: bool = False):
    def _init():
        # Stagger worker startup so N SUMO processes are not forked at once
        # (hard-freeze mitigation, 2026-12-11).
        if args.env_start_delay > 0 and env_index > 0 and not eval_mode:
            time.sleep(env_index * args.env_start_delay)
        # SubprocVecEnv workers have their own loguru config; silence tshub's
        # per-simulation-step INFO logs there as well.
        from loguru import logger

        logger.remove()
        logger.add(sys.stderr, level="WARNING")
        env = TSCDelayLightEnv(
            scenario=args.scenario,
            net=args.net or SCENARIOS[args.scenario]["default_net"],
            route=args.route,
            num_seconds=args.num_seconds,
            delta_time=args.delta_time,
            seed=args.seed + env_index if not eval_mode else args.seed,
        )
        env = FrameStackDelay(env, num_stack=args.stack, num_delayed=args.delay)
        if args.predictor:
            if args.predictor_type == "cnn_lstm":
                env = PredictionAugmentCNN(env, ckpt=args.predictor)
            else:
                env = PredictionAugment(env, ckpt=args.predictor)
        if args.retromend_predictor or (args.retromend_mode == "repeat" and args.delay > 0):
            env = RetroMend(env, ckpt=args.retromend_predictor, delay=args.delay,
                            mode=args.retromend_mode)
        return Monitor(env)

    return _init


def main() -> int:
    parser = argparse.ArgumentParser(description="Train full TSC-DelayLight baseline on tshub")
    parser.add_argument("--scenario", type=str, default="train_four_345", choices=sorted(SCENARIOS))
    parser.add_argument("--model", type=str, default="etrans", choices=["scnn", "etrans", "gat"])
    parser.add_argument("--net", type=str, default=None)
    parser.add_argument("--route", type=str, default=None)
    parser.add_argument("--num_seconds", type=int, default=None, help="default: scenario config (real scenarios use absolute SUMO end)")
    parser.add_argument("--delta_time", type=int, default=5)
    parser.add_argument("--stack", type=int, default=8)
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--total_timesteps", type=int, default=100000)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--vec_env", type=str, default="subproc", choices=["dummy", "subproc"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkpoint_freq", type=int, default=20000)
    parser.add_argument("--eval_freq", type=int, default=10000, help="0 disables in-training EvalCallback")
    parser.add_argument("--n_eval_episodes", type=int, default=1)
    parser.add_argument("--features_dim", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--n_steps", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--env_start_delay", type=float, default=1.0,
                        help="seconds to stagger each worker's SUMO startup")
    parser.add_argument("--predictor", type=str, default=None,
                        help="predictor checkpoint; append its predicted next frame to obs")
    parser.add_argument("--predictor_type", type=str, default="ga_acp",
                        choices=["ga_acp", "cnn_lstm"],
                        help="predictor wrapper: GA-ACP (TSC-DelayLight E2) or CNN-LSTM (Hybrid T37)")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="output directory; default artifacts/tscdl/<tag> (method dirs pass this)")
    parser.add_argument("--retromend_predictor", "--delay_fill_predictor",
                        dest="retromend_predictor", type=str, default=None,
                        help="action-conditioned GA-ACP; reconstruct the D delayed frames")
    parser.add_argument("--retromend_mode", "--delay_fill_mode",
                        dest="retromend_mode", type=str, default="gaacp",
                        choices=["gaacp", "repeat"],
                        help="gaacp: reconstruct the D missing frames; repeat: hold the last "
                             "actual delayed frame (naive ablation; no predictor needed)")
    parser.add_argument("--vf_coef", type=float, default=1.0,
                        help="value loss coefficient c1 (paper: c1=1)")
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    # Keep BLAS/torch single-threaded: tiny transformer ops on 16 threads
    # oversubscribe the CPU and starve SUMO (hard-freeze mitigation).
    torch.set_num_threads(1)

    if not os.environ.get("SUMO_HOME"):
        raise SystemExit("SUMO_HOME is not set; use SUMO 1.24 tools (not eclipse-sumo 1.16).")

    # tshub logs every simulation step at INFO; silence it for long training.
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    tag = args.tag or f"tdl_full_{args.scenario}_{args.model}"
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "artifacts" / "tscdl" / tag
    model_dir = out_dir / "model"
    log_dir = out_dir / "log"
    tensorboard_dir = out_dir / "tensorboard"
    for p in (model_dir, log_dir, tensorboard_dir):
        p.mkdir(parents=True, exist_ok=True)

    vec_cls = SubprocVecEnv if args.vec_env == "subproc" else DummyVecEnv
    env = vec_cls([make_env(args, i) for i in range(args.num_envs)])
    env = VecNormalize(env, norm_obs=False, norm_reward=True)

    eval_env = None
    if args.eval_freq > 0:
        eval_env = DummyVecEnv([make_env(args, 0, eval_mode=True)])
        eval_env = VecNormalize.load(str(model_dir / "vec_normalize.pkl"), eval_env) if (model_dir / "vec_normalize.pkl").exists() else VecNormalize(eval_env, norm_obs=False, norm_reward=True)
        eval_env.training = False
        eval_env.norm_reward = False

    if args.model == "etrans":
        extractor = EAttention
        extractor_kwargs = dict(features_dim=args.features_dim)
    elif args.model == "scnn":
        extractor = SCNN
        extractor_kwargs = dict(features_dim=args.features_dim)
    elif args.model == "gat":
        extractor = GATExtractor
        extractor_kwargs = dict(features_dim=args.features_dim,
                                n_actions=SCENARIOS[args.scenario]["num_phases"])
    else:
        raise ValueError(f"unsupported model {args.model}")

    policy_kwargs = dict(features_extractor_class=extractor, features_extractor_kwargs=extractor_kwargs)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        policy_kwargs=policy_kwargs,
        learning_rate=linear_schedule(args.learning_rate),
        tensorboard_log=str(tensorboard_dir),
        device="cpu",
        seed=args.seed,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        vf_coef=args.vf_coef,
    )

    save_vecnorm = SaveVecNormalizeCallback(model_dir, save_freq=args.checkpoint_freq)
    checkpoint = CheckpointCallback(save_freq=max(args.checkpoint_freq // args.num_envs, 1), save_path=str(model_dir))
    callback_list = [save_vecnorm, checkpoint]
    if args.eval_freq > 0:
        callback_list.append(
            EvalCallback(
                eval_env,
                eval_freq=max(args.eval_freq // args.num_envs, 1),
                best_model_save_path=str(model_dir),
                log_path=str(log_dir),
                n_eval_episodes=args.n_eval_episodes,
                deterministic=True,
                verbose=1,
            )
        )
    callbacks = CallbackList(callback_list)

    print(f"[TDL] tag={tag} scenario={args.scenario} model={args.model} steps={args.total_timesteps}")
    model.learn(total_timesteps=args.total_timesteps, tb_log_name=tag, callback=callbacks)
    model.save(str(model_dir / "final_model.zip"))
    env.save(str(model_dir / "vec_normalize.pkl"))
    print(f"[TDL] done: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
