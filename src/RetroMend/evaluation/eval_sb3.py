"""Evaluate a Stable-Baselines3 policy on the tshub / SingleTSCBaselines env.

Usage::

    SUMO_HOME=/path/to/sumo PYTHONPATH=$SUMO_HOME/tools \
    python src/RetroMend/evaluation/eval_sb3.py \
      --model artifacts/tscdl/.../best_model.zip \
      --vecnorm artifacts/tscdl/.../vec_normalize.pkl \
      --junction Beijing_Beihuan --env_name easy_low_density \
      --episodes 20 --seed_start 1001

This keeps the same env/reward/observation pipeline as training and uses
deterministic actions; it is meant for baseline comparison, not for tuning.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[3]
SINGLE_ROOT = ROOT / "projects" / "SingleTSCBaselines"
for p in (ROOT / "src", SINGLE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from junction_configs import load_junction_config  # noqa: E402
from tsc_algos.rl.unitsa.unitsa_env.make_env import make_env  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vecnorm", required=True)
    ap.add_argument("--junction", default="Beijing_Beihuan")
    ap.add_argument("--env_name", default="easy_low_density")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed_start", type=int, default=1001)
    ap.add_argument("--history_len", type=int, default=5)
    ap.add_argument("--max_green", type=int, default=45)
    ap.add_argument("--reward_scale", type=float, default=0.1)
    args = ap.parse_args()

    cfg = load_junction_config(args.junction, args.env_name)
    params = {
        "tls_id": cfg["tls_id"],
        "num_seconds": cfg["num_seconds"],
        "num_phases": cfg["num_phases"],
        "sumo_cfg": cfg["sumo_cfg"],
        "net_file": cfg["net_file"],
        "use_gui": False,
        "reward_scale": args.reward_scale,
        "history_len": args.history_len,
        "max_green": args.max_green,
    }
    env = DummyVecEnv([make_env(env_index="eval", **params)])
    env = VecNormalize.load(args.vecnorm, env)
    env.training = False
    env.norm_reward = False
    model = PPO.load(args.model, env=env, device="cpu")

    rewards, lengths = [], []
    for i in range(args.episodes):
        seed = args.seed_start + i
        env.seed(seed)
        obs = env.reset()
        done = False
        ep_rew = 0.0
        ep_len = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_rew += float(np.asarray(reward).reshape(-1)[0])
            ep_len += 1
            done = bool(np.asarray(done).reshape(-1)[0])
        rewards.append(ep_rew)
        lengths.append(ep_len)
        print(f"episode {seed}: reward={ep_rew:.4f} length={ep_len}")
    env.close()
    print(f"n={len(rewards)} reward_mean={np.mean(rewards):.4f} "
          f"reward_std={np.std(rewards):.4f} "
          f"len_mean={np.mean(lengths):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
