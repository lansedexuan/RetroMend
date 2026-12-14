"""Unit tests for B1: auxiliary next-step pressure prediction."""
import numpy as np
import torch
from gymnasium.spaces import Box, Discrete
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy

from cotvts.policies.aux_model import CotvAuxModel, PPOAuxPolicy


def _model():
    cfg = {
        "custom_model_config": {
            "aux_coeff": 0.1,
            "aux_num_edges": 4,
            "aux_start": 16,
            "aux_w_max": 40.0,
            "hidden": 64,
        }
    }
    return CotvAuxModel(
        Box(low=-np.inf, high=np.inf, shape=(27,), dtype=np.float32),
        Discrete(2),
        2,
        cfg,
        "cotv_aux",
    )


def _call(model, x):
    return model({"obs": x, "obs_flat": x}, [], None)


def test_aux_model_forward_and_loss():
    model = _model()
    x = torch.randn(8, 27)
    logits, _ = _call(model, x)
    value = model.value_function()
    assert logits.shape == (8, 2)
    assert value.shape == (8,)
    assert model._aux_pred.shape == (8,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(value).all()
    assert torch.isfinite(model._aux_pred).all()

    batch = {
        "new_obs": torch.randn(8, 27),
        "dones": torch.zeros(8),
    }
    aux = model.aux_loss(batch)
    assert aux.dim() == 0
    assert torch.isfinite(aux)


def test_aux_loss_masks_terminal_transitions():
    model = _model()
    _call(model, torch.randn(8, 27))
    batch = {
        "new_obs": torch.randn(8, 27),
        "dones": torch.ones(8),
    }
    aux = model.aux_loss(batch)
    assert torch.isfinite(aux)
    assert float(aux.detach()) == 0.0


def test_aux_policy_is_ppo_policy():
    assert issubclass(PPOAuxPolicy, PPOTorchPolicy)
