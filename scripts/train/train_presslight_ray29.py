#!/usr/bin/env python
"""PressLight (DQN) trainer for Ray 2.9 / RLlib AlgorithmConfig.

The vendored `flow/examples/train_dqn.py` targets Ray <2.9 (`ray.rllib.agents`),
which was removed.  This script keeps the PressLight DQN recipe (shared TL
policy, pressure reward, epsilon-greedy, small FC net) but builds it with the
Ray 2.9 AlgorithmConfig API.

Usage:
  python scripts/train/train_presslight_ray29.py CONFIG.py --iters 150 --workers 12 \
      --out artifacts/methods/presslight/<tag>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "flow"))
sys.path.insert(0, str(ROOT / "flow" / "examples"))

from flow.utils.rllib import FlowParamsEncoder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from ray import tune
    from ray.rllib.algorithms.dqn import DQNConfig
    from ray.tune.registry import register_env

    mod = SourceFileLoader(
        Path(args.config).stem, args.config
    ).load_module()
    register_env(mod.env_name, mod.create_env)

    obs_space = mod.test_env.observation_space
    act_space = mod.test_env.action_space
    flow_json = json.dumps(
        mod.flow_params, cls=FlowParamsEncoder, sort_keys=True, indent=4
    )

    config = (
        DQNConfig()
        .environment(
            env=mod.env_name,
            env_config={"flow_params": flow_json, "run": "DQN"},
        )
        .framework("torch")
        .resources(num_gpus=int(os.environ.get("NUM_GPUS", "1")))
        .rollouts(
            num_rollout_workers=args.workers,
            rollout_fragment_length=720,
        )
        .training(
            train_batch_size=3840,
            gamma=0.8,
            lr=1e-4,
            model={"fcnet_hiddens": [32, 32, 32]},
        )
        .exploration(
            exploration_config={
                "type": "EpsilonGreedy",
                "initial_epsilon": 1.0,
                "final_epsilon": 0.02,
                "epsilon_timesteps": 100000,
            }
        )
        .multi_agent(
            policies={"tl": (None, obs_space, act_space, {})},
            policy_mapping_fn=lambda aid, episode=None, worker=None: "tl",
            policies_to_train=["tl"],
        )
    )
    config.debugging(seed=args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    algo = config.build()
    t0 = time.time()
    for i in range(1, args.iters + 1):
        res = algo.train()
        rew = res.get("episode_reward_mean")
        it = res.get("training_iteration", i)
        print(
            f"[presslight] iter {it}/{args.iters} "
            f"reward={rew} elapsed={time.time()-t0:.0f}s",
            flush=True,
        )
        if i % 10 == 0 or i == args.iters:
            ckpt = algo.save(str(out / f"checkpoint_{i:03d}"))
            ckpt_path = getattr(ckpt, "checkpoint", ckpt)
            (out / "latest_checkpoint.txt").write_text(
                str(ckpt_path) + "\n"
            )
    algo.stop()
    print("[presslight] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
