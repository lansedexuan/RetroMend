"""RLlib Torch model initialized from the centralized BC checkpoint.

The BC checkpoint stores an MLP ``net`` (750 -> 256 -> 256 -> 10) trained on
canonical/raw centralized observations.  PPO fine-tuning starts from those
weights instead of random initialization, so the joint TL actor begins near
CoTV's behavior rather than at a degenerate random policy.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


def _resolve_ckpt(path: str) -> str:
    """Resolve relative checkpoints against the repo root.

    Ray workers do not always share the driver's cwd, so a bare relative path
    can silently fail there. Absolute paths are returned unchanged.
    """
    if not path or os.path.isabs(path):
        return path
    return os.path.join(_REPO_ROOT, path)


class CentralBCModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name,
                 **kwargs):
        # Ray 2.9 passes custom_model_config entries as **kwargs; accept them
        # so it does not fall back to the legacy calling convention.
        TorchModelV2.__init__(self, obs_space, action_space,
                              num_outputs, model_config, name)
        nn.Module.__init__(self)
        cfg = dict(model_config.get("custom_model_config", {}) or {})
        cfg.update(kwargs)
        ckpt = cfg.get("ckpt")
        hidden = int(cfg.get("hidden", 256))
        in_dim = int(cfg.get("input_dim", obs_space.shape[0]))
        out_dim = int(cfg.get("out_dim", num_outputs))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.value = nn.Linear(hidden, 1)
        self._value_out = None
        # RLlib's MultiCategorical expects sum(nvec) = 2 * n_tl logits, one per
        # category. The BC net emits one switch logit b per TL; [0, b] gives
        # P(switch) = sigmoid(b), matching the BCE-trained checkpoint.
        self.n_tl = out_dim
        if ckpt:
            ckpt = _resolve_ckpt(ckpt)
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            sd = payload.get("state_dict", payload)
            # BC checkpoint keys are net.*; load into the matching submodule.
            sd = {k[len("net."):] if k.startswith("net.") else k: v
                  for k, v in sd.items()}
            self.net.load_state_dict(sd, strict=True)
            print(f"[CentralBCModel] loaded BC weights from {ckpt}")

    def forward(self, input_dict, state, seq_lens):
        x = input_dict["obs_flat"].float()
        h = self.net[:-1](x)
        b = self.net[-1](h)  # (B, n_tl) switch logits from the BC net
        keep = torch.zeros_like(b)
        logits = torch.stack([keep, b], dim=-1).reshape(b.shape[0], -1)
        self._value_out = self.value(h).squeeze(-1)
        return logits, state

    def value_function(self):
        return self._value_out
