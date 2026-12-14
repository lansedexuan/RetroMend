"""Augment a TDL observation stack with a GA-ACP predicted future frame.

The wrapper sits after ``FrameStackDelay``: it receives the K-frame stack
(K, 8, 7), conditions the frozen action-conditioned GA-ACP on the current
phase held for H steps, takes the one-step-ahead predicted frame, and appends
it to the stack -> (K+1, 8, 7).  The policy's ETrans encoder handles the
extra frame natively (its time dimension is configurable).

The checkpoint contains the X normalization (``norm``) and action
normalization (``action_norm``); the model was trained with residual outputs,
so the forward prediction is already the normalized absolute future state.
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from RetroMend.predictors.ga_acp import GAACP, config_from_payload

from RetroMend.tsc_delaylight.full_models import phase_masks


def _innermost_env(env):
    while hasattr(env, "env"):
        env = env.env
    return env


class PredictionAugment(gym.ObservationWrapper):
    """Append the GA-ACP one-step prediction under "hold current phase"."""

    def __init__(self, env: gym.Env, ckpt: str, device: str = "cpu") -> None:
        super().__init__(env)
        payload = torch.load(Path(ckpt), map_location=device, weights_only=False)
        cfg = config_from_payload(payload)
        self.model = GAACP(cfg).to(device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.device = device
        self.horizon = int(cfg.horizon)
        self.n_actions = int(cfg.n_actions)
        self.use_action = bool(cfg.use_action)

        self.x_mean = torch.as_tensor(payload["norm"]["mean"], dtype=torch.float32, device=device)
        self.x_std = torch.as_tensor(payload["norm"]["std"], dtype=torch.float32, device=device)
        a_norm = payload.get("action_norm")
        self.a_mean = (
            torch.as_tensor(a_norm["mean"], dtype=torch.float32, device=device)
            if a_norm is not None else None
        )
        self.a_std = (
            torch.as_tensor(a_norm["std"], dtype=torch.float32, device=device)
            if a_norm is not None else None
        )

        base = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([base.low, base.low[-1:]], axis=0),
            high=np.concatenate([base.high, base.high[-1:]], axis=0),
            dtype=np.float32,
        )

        # Movement masks in the env's own observation order.
        inner = _innermost_env(env)
        masks = getattr(inner, "_phase_masks", None)
        if masks is None or len(masks) == 0:
            # The wrapper is built before the first reset, when the env's
            # per-net masks are not populated yet; use the default-net masks.
            masks = phase_masks(int(getattr(inner, "num_phases", 4)))
        self.masks = np.asarray(masks, dtype=np.float32)

    def _current_phase(self, obs: np.ndarray) -> int:
        green = obs[-1, :, 6]
        scores = self.masks @ green
        return int(np.argmax(scores))

    def observation(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        k = obs.shape[0]
        x = torch.from_numpy(obs.reshape(1, k, -1)).to(self.device)
        xn = (x - self.x_mean) / self.x_std

        actions = None
        if self.use_action:
            phase = self._current_phase(obs)
            actions = torch.zeros(1, self.horizon, self.n_actions, device=self.device)
            actions[0, :, phase] = 1.0
            if self.a_mean is not None:
                actions = (actions - self.a_mean) / self.a_std

        with torch.no_grad():
            out = self.model(xn, actions)
            pred = out.mean[0, 0] * self.x_std + self.x_mean  # [56]
        pred = pred.reshape(1, *obs.shape[1:]).cpu().numpy()  # [1,8,7]
        return np.concatenate([obs, pred], axis=0)
