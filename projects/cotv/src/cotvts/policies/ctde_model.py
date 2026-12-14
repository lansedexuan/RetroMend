"""MAPPO-style CTDE model: local actor + centralized critic.

The actor replicates CoTV's TL policy network (``fcnet_hiddens=[64,64,64]``)
and consumes only the local CoTV observation.  The critic consumes the local
observation plus the scene-level vector appended by
``cotvts.control.global_state.GlobalStateCTDEWrapper``.

Warm-start: pass ``ckpt`` pointing at a CoTV TL ``policy_state.pkl`` (or the
checkpoint directory).  The actor is copied exactly; the critic's first layer
is copied for the local columns and zero-padded for the global columns, so at
initialization the critic equals CoTV's local value function and ignores the
global summary until training learns to use it.
"""
from __future__ import annotations

import os
import pickle

import torch
import torch.nn as nn
from ray.rllib.models.torch.misc import normc_initializer
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


def _init_mlp(module, std: float = 1.0) -> None:
    """Match RLlib FullyConnectedNetwork initialization (normc + zero bias)."""
    for layer in module:
        if isinstance(layer, nn.Linear):
            normc_initializer(std)(layer.weight)
            nn.init.constant_(layer.bias, 0.0)


def _init_out(layer: nn.Linear, std: float = 0.01) -> None:
    normc_initializer(std)(layer.weight)
    nn.init.constant_(layer.bias, 0.0)


class _WeightsUnpickler(pickle.Unpickler):
    """Load a policy checkpoint without importing the experiment config.

    ``policy_state.pkl`` also stores ``policy_spec.config``, which references
    functions from ``exp_configs...``; importing that module would construct a
    probe SUMO environment inside every Ray worker.  We only need ``weights``,
    so unknown experiment-config symbols are replaced by stubs.
    """

    def find_class(self, module, name):
        if module.startswith("exp_configs"):
            def _stub(*args, **kwargs):
                return None
            return _stub
        return super().find_class(module, name)


def _resolve_ckpt(path: str) -> str:
    if not path:
        return path
    if not os.path.isabs(path):
        path = os.path.join(_REPO_ROOT, path)
    if os.path.isdir(path):
        path = os.path.join(path, "policies", "tl", "policy_state.pkl")
    return path


class CTDECentralCriticModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config,
                 name, **kwargs):
        TorchModelV2.__init__(self, obs_space, action_space,
                              num_outputs, model_config, name)
        nn.Module.__init__(self)
        cfg = dict(model_config.get("custom_model_config", {}) or {})
        cfg.update(kwargs)
        self.base_dim = int(cfg.get("base_dim", 27))
        self.global_dim = int(cfg.get("global_dim", 0))
        hidden = int(cfg.get("hidden", 64))
        ckpt = cfg.get("ckpt", "")

        # CoTV uses RLlib's default fcnet_activation="tanh"; keep the actor
        # bit-exact with the warm-started checkpoint.
        self.actor = nn.Sequential(
            nn.Linear(self.base_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor_out = nn.Linear(hidden, num_outputs)
        self.critic = nn.Sequential(
            nn.Linear(self.base_dim + self.global_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.value = nn.Linear(hidden, 1)
        self._value_out = None
        _init_mlp(self.actor)
        _init_out(self.actor_out)
        _init_mlp(self.critic)
        _init_out(self.value)

        if ckpt:
            self._load_cotv(_resolve_ckpt(ckpt))

    def _load_cotv(self, path: str) -> None:
        with open(path, "rb") as f:
            payload = _WeightsUnpickler(f).load()
        w = payload.get("weights", payload)
        w = {k: (v if torch.is_tensor(v) else torch.as_tensor(v))
             for k, v in w.items()}
        sd = {
            "actor.0.weight": w["_hidden_layers.0._model.0.weight"],
            "actor.0.bias": w["_hidden_layers.0._model.0.bias"],
            "actor.2.weight": w["_hidden_layers.1._model.0.weight"],
            "actor.2.bias": w["_hidden_layers.1._model.0.bias"],
            "actor.4.weight": w["_hidden_layers.2._model.0.weight"],
            "actor.4.bias": w["_hidden_layers.2._model.0.bias"],
            "actor_out.weight": w["_logits._model.0.weight"],
            "actor_out.bias": w["_logits._model.0.bias"],
            "critic.2.weight": w["_value_branch_separate.1._model.0.weight"],
            "critic.2.bias": w["_value_branch_separate.1._model.0.bias"],
            "critic.4.weight": w["_value_branch_separate.2._model.0.weight"],
            "critic.4.bias": w["_value_branch_separate.2._model.0.bias"],
            "value.weight": w["_value_branch._model.0.weight"],
            "value.bias": w["_value_branch._model.0.bias"],
        }
        first = w["_value_branch_separate.0._model.0.weight"]
        pad = torch.zeros(
            first.shape[0], self.base_dim + self.global_dim,
            dtype=first.dtype,
        )
        pad[:, :self.base_dim] = first
        sd["critic.0.weight"] = pad
        sd["critic.0.bias"] = w["_value_branch_separate.0._model.0.bias"]
        self.load_state_dict(sd, strict=True)
        print(f"[CTDE] warm-started actor and local critic from {path}")

    def forward(self, input_dict, state, seq_lens):
        x = input_dict["obs_flat"].float()
        local = x[:, :self.base_dim]
        logits = self.actor_out(self.actor(local))
        self._value_out = self.value(self.critic(x)).squeeze(-1)
        return logits, state

    def value_function(self):
        return self._value_out


class CotvWarmStartModel(TorchModelV2, nn.Module):
    """CoTV's default FC policy (fcnet=[64,64,64], tanh) with trained weights.

    Used for the CAV policy in E37, and for both policies in the E38 local-only
    control (same warm-start, no global features).  The architecture is
    bit-exact with RLlib's FullyConnectedNetwork for this config.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config,
                 name, **kwargs):
        TorchModelV2.__init__(self, obs_space, action_space,
                              num_outputs, model_config, name)
        nn.Module.__init__(self)
        cfg = dict(model_config.get("custom_model_config", {}) or {})
        cfg.update(kwargs)
        hidden = int(cfg.get("hidden", 64))
        obs_dim = int(obs_space.shape[0])
        ckpt = cfg.get("ckpt", "")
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
        self._value_out = None
        _init_mlp(self.trunk)
        _init_out(self.logits)
        _init_mlp(self.value_trunk)
        _init_out(self.value)
        if ckpt:
            self._load_cotv(_resolve_ckpt(ckpt))

    def _load_cotv(self, path: str) -> None:
        with open(path, "rb") as f:
            payload = _WeightsUnpickler(f).load()
        w = payload.get("weights", payload)
        w = {k: (v if torch.is_tensor(v) else torch.as_tensor(v))
             for k, v in w.items()}
        sd = {}
        for i in (0, 1, 2):
            for src, dst in (("_hidden_layers", "trunk"),
                             ("_value_branch_separate", "value_trunk")):
                sd[f"{dst}.{2*i}.weight"] = w[f"{src}.{i}._model.0.weight"]
                sd[f"{dst}.{2*i}.bias"] = w[f"{src}.{i}._model.0.bias"]
        sd["logits.weight"] = w["_logits._model.0.weight"]
        sd["logits.bias"] = w["_logits._model.0.bias"]
        sd["value.weight"] = w["_value_branch._model.0.weight"]
        sd["value.bias"] = w["_value_branch._model.0.bias"]
        self.load_state_dict(sd, strict=True)
        print(f"[CTDE] warm-started CoTV policy from {path}")

    def forward(self, input_dict, state, seq_lens):
        x = input_dict["obs_flat"].float()
        self._value_out = self.value(self.value_trunk(x)).squeeze(-1)
        return self.logits(self.trunk(x)), state

    def value_function(self):
        return self._value_out


# Backwards-compatible name used by the E37 CTDE registration.
CavWarmStartModel = CotvWarmStartModel
