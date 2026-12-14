"""Append a CNN-LSTM predicted next frame to the TSC-DelayLight observation.

The released Hybrid CNN-LSTM + PPO paper has no official code; this wrapper is
the local adaptation used for T37: same env/obs/action/reward as
TSC-DelayLight, with a frozen CNN-LSTM predictor's one-step predicted frame
concatenated to the K-frame stack (K -> K+1).
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .predictor import CNNLSTMPredictor


class PredictionAugmentCNN(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, ckpt: str, device: str = "cpu") -> None:
        super().__init__(env)
        payload = torch.load(Path(ckpt), map_location=device, weights_only=False)
        cfg = payload["config"]
        self.model = CNNLSTMPredictor(
            k=int(cfg["k"]), c=int(cfg["c"]), h=int(cfg["h"]),
            hidden=int(cfg.get("hidden", 128)),
        ).to(device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.device = device
        self.k = int(cfg["k"])
        self.c = int(cfg["c"])
        self.h = int(cfg["h"])
        self.residual = bool(payload.get("residual", False))
        self.x_mean = torch.as_tensor(payload["x_mean"], dtype=torch.float32, device=device)
        self.x_std = torch.as_tensor(payload["x_std"], dtype=torch.float32, device=device)
        self.y_mean = torch.as_tensor(payload["y_mean"], dtype=torch.float32, device=device)
        self.y_std = torch.as_tensor(payload["y_std"], dtype=torch.float32, device=device)

        base = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([base.low, base.low[-1:]], axis=0),
            high=np.concatenate([base.high, base.high[-1:]], axis=0),
            dtype=np.float32,
        )

    def observation(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        k = obs.shape[0]
        x = torch.from_numpy(obs.reshape(1, k, -1)).to(self.device)
        xn = (x - self.x_mean) / self.x_std
        with torch.no_grad():
            pred = self.model(xn)[0, 0] * self.y_std + self.y_mean
        if self.residual:
            pred = pred + torch.from_numpy(obs[-1].reshape(1, -1)).to(self.device)
        pred = pred.reshape(1, *obs.shape[1:]).cpu().numpy()
        return np.concatenate([obs, pred], axis=0)
