"""RetroMend: action-conditioned reconstruction of delayed observation frames.

The wrapper sits after ``FrameStackDelay(num_stack=K, num_delayed=D)``.  The
delayed stack ends at t-D; the agent's last D actions (which it chose itself)
are known, so the predictor can forecast the D missing frames:

    X = delayed stack (K frames ending at t-D)
    A = one-hot of the last D actions
    -> predicted frames t-D+1 .. t (first D horizons)
    -> observation = [newest K-D actual frames, predicted D frames]  (K, 8, 7)

When ``D > horizon`` the prediction is chained autoregressively: each block of
``horizon`` predicted frames is appended to the window and the next block is
predicted with the corresponding (known) actions.  The returned observation is
always the last K frames of ``[delayed stack, predicted frames]``, so a policy
trained at D=0 keeps its K-frame input for any delay.

``mode="repeat"`` is the naive ablation baseline: hold the last actual delayed
frame D times instead of predicting.

This is the D>0 use case where prediction is necessary, unlike the D=0
auxiliary-frame experiments (T12/T13), which were negative.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from RetroMend.predictors.ga_acp import GAACP, config_from_payload


class RetroMend(gym.ObservationWrapper):
    """Reconstruct the D missing frames of a delayed K-frame stack."""

    def __init__(
        self,
        env: gym.Env,
        ckpt: str | None = None,
        delay: int = 0,
        device: str = "cpu",
        mode: str = "gaacp",
        clip_pred: bool = True,
        clip_mode: str = "clipgreen",
    ) -> None:
        super().__init__(env)
        if mode not in ("gaacp", "repeat"):
            raise ValueError(f"unknown RetroMend mode: {mode}")
        if delay < 1:
            raise ValueError("RetroMend requires delay >= 1")
        if clip_mode not in ("clip", "clipbin", "clipgreen", "clipgreenmin"):
            raise ValueError(f"unknown clip_mode: {clip_mode}")
        self.mode = mode
        self.delay = int(delay)
        self.device = device
        self.clip_pred = bool(clip_pred)
        self.clip_mode = clip_mode if self.clip_pred else "none"

        if mode == "gaacp":
            if not ckpt:
                raise ValueError("RetroMend(gaacp) requires a checkpoint")
            payload = torch.load(Path(ckpt), map_location=device, weights_only=False)
            cfg = config_from_payload(payload)
            self.use_action = bool(cfg.use_action)
            self.model = GAACP(cfg).to(device)
            self.model.load_state_dict(payload["state_dict"], strict=True)
            self.model.eval()
            self.horizon = int(cfg.horizon)
            self.n_actions = int(cfg.n_actions)
            self.x_mean = torch.as_tensor(payload["norm"]["mean"], dtype=torch.float32, device=device)
            self.x_std = torch.as_tensor(payload["norm"]["std"], dtype=torch.float32, device=device)
            an = payload["action_norm"]
            self.a_mean = torch.as_tensor(an["mean"], dtype=torch.float32, device=device)
            self.a_std = torch.as_tensor(an["std"], dtype=torch.float32, device=device)

        # Output stays K frames (same as the D0-trained policy): the last K
        # frames of [delayed stack, D predicted/repeated frames] ending at t.
        self.observation_space = env.observation_space
        self.actions = deque(maxlen=self.delay)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.actions.clear()
        for _ in range(self.delay):
            self.actions.append(0)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        a = int(np.asarray(action).reshape(-1)[0])
        self.actions.append(a)
        return self.observation(obs), reward, terminated, truncated, info

    def _predict(self, obs: np.ndarray) -> np.ndarray:
        k = obs.shape[0]
        preds: list[np.ndarray] = []
        window = obs.copy()
        acts = list(self.actions)  # chronological, one per missing frame
        for s in range(0, self.delay, self.horizon):
            h = min(self.horizon, self.delay - s)
            x = torch.from_numpy(window.reshape(1, k, -1)).to(self.device)
            xn = (x - self.x_mean) / self.x_std
            a_seq = torch.zeros(1, self.horizon, self.n_actions, device=self.device)
            for i in range(self.horizon):
                a = acts[s + i] if s + i < len(acts) else acts[-1]
                a_seq[0, i, a] = 1.0
            a_seq = (a_seq - self.a_mean) / self.a_std
            with torch.no_grad():
                out = self.model(xn, a_seq)
                pred = out.mean[0, :h] * self.x_std + self.x_mean  # [h, 56]
            pred = pred.cpu().numpy().reshape(h, *obs.shape[1:])
            if self.clip_mode != "none":
                # The policy was trained on the physical observation Box(0,3).
                # Raw predictor means can be negative or >3 and can put several
                # movements in the green state at once; feeding those impossible
                # states back into the frozen policy caused reproducible
                # gridlocks (cologne1 D=2/seed1003, ENV-3 D=100/seed3).
                pred = np.clip(pred, 0.0, 3.0)
                if self.clip_mode == "clip":
                    pred[..., 3] = np.clip(pred[..., 3], 0.0, 1.0)
                    pred[..., 5:7] = np.clip(pred[..., 5:7], 0.0, 1.0)
                elif self.clip_mode == "clipbin":
                    pred[..., 3] = (pred[..., 3] >= 0.5).astype(np.float32)
                    pred[..., 5:7] = (pred[..., 5:7] >= 0.5).astype(np.float32)
                elif self.clip_mode == "clipgreen":
                    pred[..., 3] = np.clip(pred[..., 3], 0.0, 1.0)
                    pred[..., 5] = np.clip(pred[..., 5], 0.0, 1.0)
                    pred[..., 6] = (pred[..., 6] >= 0.5).astype(np.float32)
                elif self.clip_mode == "clipgreenmin":
                    pred[..., 3] = np.clip(pred[..., 3], 0.0, 1.0)
                    pred[..., 5:7] = (pred[..., 5:7] >= 0.5).astype(np.float32)
            preds.append(pred)
            window = np.concatenate([window[h:], pred], axis=0)  # keep K frames
        return np.concatenate(preds, axis=0)

    def observation(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        k = obs.shape[0]
        if self.mode == "repeat":
            filled = np.repeat(obs[-1:], self.delay, axis=0)
        else:
            filled = self._predict(obs)
        return np.concatenate([obs, filled], axis=0)[-k:]
