"""B1: CoTV TL policy with an auxiliary next-step pressure prediction loss.

The actor/critic are the same 3x64 tanh MLPs as RLlib's default CoTV policy
(``fcnet_hiddens=[64,64,64]``, ``vf_share_layers=False``).  An extra linear
head predicts the next-step pressure from the shared trunk; the auxiliary MSE
is added to the PPO loss by :class:`PPOAuxPolicy`.  The head is ignored at
inference, so the action/value functions are unchanged in form.

Pressure label: CoTV's TL observation layout is

    [4*E*M vehicle features][E in-edge counts][E out-edge counts]
    [last_change, direction, yellow]

with ``E=num_local_edges`` and ``M=num_observed``.  For 1x6/1x1, E=4, M=1,
so ``start=16`` and ``pressure=(sum(out)-sum(in))/w_max`` with w_max=40 for
300 m edges.  Terminal transitions are masked out of the auxiliary loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.models.torch.misc import normc_initializer
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.policy.sample_batch import SampleBatch


def _init_mlp(module, std: float = 1.0) -> None:
    for layer in module:
        if isinstance(layer, nn.Linear):
            normc_initializer(std)(layer.weight)
            nn.init.constant_(layer.bias, 0.0)


def _init_out(layer: nn.Linear, std: float = 0.01) -> None:
    normc_initializer(std)(layer.weight)
    nn.init.constant_(layer.bias, 0.0)


class CotvAuxModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config,
                 name, **kwargs):
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)
        cfg = dict(model_config.get("custom_model_config", {}) or {})
        cfg.update(kwargs)
        hidden = int(cfg.get("hidden", 64))
        obs_dim = int(obs_space.shape[0])
        self.aux_num_edges = int(cfg.get("aux_num_edges", 4))
        self.aux_start = int(cfg.get("aux_start", 16))
        self.aux_w_max = float(cfg.get("aux_w_max", 40.0))

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.logits = nn.Linear(hidden, num_outputs)
        self.value_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.value = nn.Linear(hidden, 1)
        self.aux_head = nn.Linear(hidden, 1)
        self._value_out = None
        self._aux_pred = None
        _init_mlp(self.trunk)
        _init_mlp(self.value_trunk)
        _init_out(self.logits)
        _init_out(self.value)
        _init_out(self.aux_head, std=1.0)

    def forward(self, input_dict, state, seq_lens):
        x = input_dict["obs_flat"].float()
        hidden = self.trunk(x)
        self._aux_pred = self.aux_head(hidden).squeeze(-1)
        self._value_out = self.value(self.value_trunk(x)).squeeze(-1)
        return self.logits(hidden), state

    def aux_loss(self, train_batch):
        if self._aux_pred is None:
            raise RuntimeError("aux_loss called before forward()")
        next_obs = train_batch[SampleBatch.NEXT_OBS].float()
        e = self.aux_num_edges
        start = self.aux_start
        inc = next_obs[:, start:start + e].sum(dim=1)
        out = next_obs[:, start + e:start + 2 * e].sum(dim=1)
        target = (out - inc) / self.aux_w_max
        dones = train_batch[SampleBatch.DONES].float()
        mask = 1.0 - dones
        loss = ((self._aux_pred - target) ** 2) * mask
        return loss.sum() / torch.clamp(mask.sum(), min=1.0)

    def value_function(self):
        return self._value_out


class PPOAuxPolicy(PPOTorchPolicy):
    """PPO with an auxiliary prediction term from the TL model trunk."""

    def loss(self, model, dist_class, train_batch):
        total_loss = super().loss(model, dist_class, train_batch)
        aux = model.aux_loss(train_batch)
        cfg = model.model_config.get("custom_model_config", {}) or {}
        coeff = float(cfg.get("aux_coeff", 0.0))
        model.tower_stats["mean_aux_loss"] = aux
        return total_loss + coeff * aux

    def stats_fn(self, train_batch):
        stats = super().stats_fn(train_batch)
        aux = self.get_tower_stats("mean_aux_loss")
        stats["aux_loss"] = float(torch.mean(torch.stack(aux)))
        return stats
