"""CNN-LSTM predictor for the Hybrid CNN-LSTM + PPO baseline (T37).

Input:  K-frame observation stack, flattened to [K, C] (C = 8*7 = 56).
Output: H future frames [H, C].

This is a local adaptation of the IEEE Access 2025 "Hybrid CNN-LSTM + PPO"
idea to the TSC-DelayLight single-intersection env; it is not the original
multi-intersection implementation (no official code was released).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNLSTMPredictor(nn.Module):
    def __init__(self, k: int, c: int, h: int, hidden: int = 128) -> None:
        super().__init__()
        self.k = int(k)
        self.c = int(c)
        self.h = int(h)
        self.conv = nn.Conv1d(self.c, 64, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.head = nn.Linear(hidden, self.h * self.c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, K, C] -> [B, C, K] -> Conv1d -> [B, K, 64] -> LSTM
        z = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.lstm(z)
        y = self.head(out[:, -1])
        return y.view(-1, self.h, self.c)
