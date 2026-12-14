"""VDN joint-action Q model for A2.

Each TL has a shared Q head over its two actions.  The joint Q is the sum of
the selected per-TL Q values (VDN), evaluated for all ``2**n_tl`` joint
actions so RLlib's DQN can use a plain ``Discrete(2**n_tl)`` action space.
A QMIX monotonic mixer can replace the sum later without changing the wrapper.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from ray.rllib.models.torch.misc import normc_initializer
from ray.rllib.algorithms.dqn.dqn_torch_model import DQNTorchModel


def _init_mlp(module, std: float = 1.0) -> None:
    for layer in module:
        if isinstance(layer, nn.Linear):
            normc_initializer(std)(layer.weight)
            nn.init.constant_(layer.bias, 0.0)


def _init_out(layer: nn.Linear, std: float = 0.01) -> None:
    normc_initializer(std)(layer.weight)
    nn.init.constant_(layer.bias, 0.0)


class VDNJointQModel(DQNTorchModel):
    def __init__(self, obs_space, action_space, num_outputs, model_config,
                 name, **kwargs):
        super().__init__(
            obs_space, action_space, num_outputs, model_config, name,
            **kwargs,
        )
        cfg = dict(model_config.get("custom_model_config", {}) or {})
        cfg.update(kwargs)
        self.n_tl = int(cfg.get("n_tl", 6))
        self.tl_obs_dim = int(cfg.get("tl_obs_dim", 27))
        self.n_joint = 2 ** self.n_tl
        if num_outputs != self.n_joint:
            raise ValueError(
                f"num_outputs={num_outputs} != 2**n_tl={self.n_joint}"
            )
        hidden = int(cfg.get("hidden", 64))
        self.trunk = nn.Sequential(
            nn.Linear(self.tl_obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.q_head = nn.Linear(hidden, 2)
        _init_mlp(self.trunk)
        _init_out(self.q_head)
        bits = torch.arange(self.n_joint).unsqueeze(1) >> torch.arange(
            self.n_tl
        ).unsqueeze(0)
        self.register_buffer(
            "sel", (bits & 1).to(torch.long), persistent=False
        )
        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        x = input_dict["obs_flat"].float()
        b = x.shape[0]
        h = self.trunk(x.view(b, self.n_tl, self.tl_obs_dim))
        q = self.q_head(h)                       # [B,N,2]
        idx = self.sel.t().unsqueeze(0).expand(b, -1, -1)
        q_joint = q.gather(2, idx).sum(dim=1)    # [B,J]
        self._value_out = q_joint.max(dim=1).values
        return q_joint, state

    def value_function(self):
        return self._value_out
