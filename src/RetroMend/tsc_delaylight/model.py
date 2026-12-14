"""TSC-DelayLight SCNN feature extractor, adapted to tshub movement states.

Original: ``projects/TSC-DelayLight/models/scnn.py`` expects
``(N, 8, K)`` (frame stack, 8 movements, K features).  tshub's UniTSA state is
``(history_len, num_movements, MOVEMENT_BASE_DIM + num_phases)``, e.g.
``(5, 12, 14)`` for Beijing_Beihuan.  The conv kernels are made dynamic.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class TDLSCNN(BaseFeaturesExtractor):
    """SCNN-style extractor used by the TSC-DelayLight baseline."""

    def __init__(self, observation_space: gym.Space, features_dim: int = 64):
        super().__init__(observation_space, features_dim)
        shape = observation_space.shape
        if shape is None or len(shape) != 3:
            raise ValueError(f"expected (N, movements, features), got {shape}")
        n_frames, n_movements, n_features = int(shape[0]), int(shape[1]), int(shape[2])

        self.view_conv = nn.Sequential(
            nn.Conv2d(n_frames, 128, kernel_size=(1, n_features), padding=0),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=(n_movements, 1), padding=0),
            nn.ReLU(),
        )
        conv_out = self._get_conv_out(shape)
        self.fc = nn.Sequential(
            nn.Linear(conv_out, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, features_dim),
        )

    def _get_conv_out(self, shape) -> int:
        out = self.view_conv(torch.zeros(1, *shape))
        return int(np.prod(out.size()))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        batch_size = observations.size(0)
        conv_out = self.view_conv(observations).reshape(batch_size, -1)
        return self.fc(conv_out)
