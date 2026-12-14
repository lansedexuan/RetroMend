"""Feature extractors for the TSC-DelayLight full baseline.

Ported from ``projects/TSC-DelayLight/models/{scnn,inference_scnn}.py``
with gym -> gymnasium and a numpy observation stack.  The observation layout is

    (N frames, 8 movements, 8 features)
    [flow, mean_occupancy, max_occupancy, is_s, num_lane, min_green,
     is_now_phase, is_next_phase]

``Inference_SCNN`` implements the Stage-2 action-refinement rule: it replaces
the current-frame flow/occupancy channels with phase-weighted estimates and
computes the next phase mask from current occupancy.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.Space, features_dim: int = 32):
        super().__init__(observation_space, features_dim)
        net_shape = observation_space.shape  # (N, 8, K)
        self.view_conv = nn.Sequential(
            nn.Conv2d(net_shape[0], 128, kernel_size=(1, net_shape[-1]), padding=0),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=(8, 1), padding=0),
            nn.ReLU(),
        )
        view_out_size = self._get_conv_out(net_shape)
        self.fc = nn.Sequential(
            nn.Linear(view_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, features_dim),
        )

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, observations):
        batch_size = observations.size()[0]
        conv_out = self.view_conv(observations).view(batch_size, -1)
        return self.fc(conv_out)


class Inference_SCNN(BaseFeaturesExtractor):
    """SCNN with the original TSC-DelayLight action-refinement channel."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 32, action_space: int = 4):
        super().__init__(observation_space, features_dim)
        net_shape = observation_space.shape
        self.action_space = int(action_space)
        self.view_conv = nn.Sequential(
            nn.Conv2d(net_shape[0] + 1, 128, kernel_size=(1, net_shape[-1]), padding=0),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=(8, 1), padding=0),
            nn.ReLU(),
        )
        view_out_size = self._get_conv_out([net_shape[0] + 1, net_shape[1], net_shape[2]])
        self.fc = nn.Sequential(
            nn.Linear(view_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, features_dim),
        )

    def infe(self, observations):
        net_shape = observations.shape
        features = torch.randn(
            net_shape[0], net_shape[1] + 1, net_shape[2], net_shape[3]
        ).to(device)
        obs_inf = observations[:, -1, :, :].clone()
        obs_inf[:, :, 3:7] = observations[:, -1, :, 3:7].clone()
        obs_inf[:, :, 0] = self.SV1_judge(observations)
        obs_inf[:, :, 1] = self._get_weight_sum(observations[:, :, :, 1].clone())
        obs_inf[:, :, 2] = self._get_weight_sum(observations[:, :, :, 2].clone())
        obs_inf[:, :, 7] = self.phase_judge(observations[:, -1, :, :].clone())
        features[:, 0:net_shape[1], :, :] = observations[:, :, :, :].clone()
        features[:, -1, :, :] = obs_inf
        return features

    def SV1_judge(self, obs):
        SV1_temp = self._get_weight_sum(obs[:, :, :, 0].clone())
        phase_list = obs[:, -1, :, 6].clone()
        return phase_list * SV1_temp

    def phase_judge(self, obs):
        # obs: (B, 8 movements, 8 features); vectorized over batch/phases.
        occupancy = obs[:, :, 1]
        phase_masks = self.get_phase(self.action_space)
        scores = occupancy @ phase_masks.T
        best = torch.argmax(scores, dim=1)
        return phase_masks[best]

    def get_phase(self, action_space):
        phases_6 = [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0],
        ]
        phases_4 = [
            [0, 1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0, 0],
        ]
        phases_3 = [
            [0, 1, 0, 1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
        ]
        if action_space == 6:
            phase_list = phases_6
        elif action_space == 4:
            phase_list = phases_4
        elif action_space == 3:
            phase_list = phases_3
        else:
            raise ValueError(f"unsupported action_space {action_space}")
        return torch.Tensor(phase_list).to(device)

    def action_judge(self, obs, phase_list):
        occupancy = obs[:, 1].reshape(-1)
        scores = (occupancy.unsqueeze(0) * phase_list).sum(dim=1)
        return phase_list[torch.argmax(scores)]

    def _get_weight_sum(self, data):
        shape = data.shape
        W = torch.arange(start=1, end=shape[1] + 1, step=1, device=data.device, dtype=data.dtype)
        W = W / ((shape[1] / 2) * (shape[1] + 1))
        return (data * W.view(1, -1, 1)).sum(dim=1)

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, observations):
        batch_size = observations.size()[0]
        obs_inference = self.infe(observations)
        conv_out = self.view_conv(obs_inference).view(batch_size, -1)
        return self.fc(conv_out)


class EAttention(BaseFeaturesExtractor):
    """ETrans encoder from TSC-DelayLight (paper Table 1 best encoder).

    Input: (batch, K, 8, 7); output: (batch, features_dim).
    """

    def __init__(self, observation_space: gym.Space, features_dim: int = 32):
        super().__init__(observation_space, features_dim)
        self.net_shape = observation_space.shape
        self.view_conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(1, self.net_shape[-1]), padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=(8, 1), padding=0),
            nn.ReLU(),
        )
        view_out_size = self._get_conv_out(self.net_shape)
        self.junction_embedding = nn.Linear(view_out_size, 64)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.net_shape[0], 64))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=8,
            dim_feedforward=32,
            activation="gelu",
            dropout=0.2,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=2)
        self.layernorm1 = nn.LayerNorm(64, eps=1e-6)
        self.map_feature = nn.Linear(64 * self.net_shape[0], features_dim)
        self.layernorm2 = nn.LayerNorm(features_dim, eps=1e-6)

    def _get_conv_out(self, shape):
        o = self.view_conv(torch.zeros(1, 1, *shape[1:]))
        return int(np.prod(o.size()))

    def forward(self, observations):
        batch_size = observations.size()[0]
        observations = observations.view(-1, 1, 8, self.net_shape[-1])
        conv_out = self.view_conv(observations).view(batch_size, self.net_shape[0], -1)
        x = self.junction_embedding(conv_out)
        x = x + self.pos_embed
        x = self.layernorm1(self.encoder(x)).view(batch_size, -1)
        x = self.layernorm2(self.map_feature(x))
        return x


def phase_masks(action_space: int) -> np.ndarray:
    """Movement masks for 3/4/6 phases, matching the original code order."""
    masks = {
        3: [[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]],
        4: [
            [0, 1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0, 0],
        ],
        6: [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0],
        ],
    }
    return np.asarray(masks[action_space], dtype=np.float32)


def safe_judge(
    action: int,
    obs_last: np.ndarray,
    phase_time: np.ndarray,
    masks: np.ndarray,
    theta_t: float = 115.0,
    theta_o: float = 0.3,
    delta_t: float = 5.0,
) -> tuple[int, np.ndarray]:
    """Paper Algorithm 1 action refinement (paper text, not the test script).

    Algorithm 1 (p.337):
    1. if any phase has Tp[i] >= theta_t, force the last such phase;
    2. else keep the policy action when its occupancy O[a_t] >= theta_o,
       otherwise take the max-occupancy phase;
    3. update Tp: selected phase -> 0, every other phase += delta_t.

    ``phase_time`` is in **seconds** (delta_t=5 per control step); theta_t=115
    corresponds to the authors' test-script 23 steps x 5 s.  Unlike the test
    script, Algorithm 1 has no additional ``phase_time >= 8`` max-green rule;
    that script rule made the refinement override a good policy at D=0.
    """
    action = int(action)
    occupancy = np.asarray(obs_last[:, 1], dtype=np.float32)
    phase_occ = masks @ occupancy  # (P,)
    overdue = np.where(phase_time >= theta_t)[0]
    if len(overdue) > 0:
        # Algorithm 1's loop without break leaves the last overdue phase.
        refined = int(overdue[-1])
    else:
        if phase_occ[action] >= theta_o:
            refined = action
        else:
            refined = int(np.argmax(phase_occ))
    phase_time = np.asarray(phase_time, dtype=np.float32).copy()
    phase_time = phase_time + delta_t
    phase_time[refined] = 0.0
    return refined, phase_time
