"""Shape/behavior tests for GA-ACP and action-window alignment."""
from dataclasses import asdict

import numpy as np
import torch

from RetroMend.predictors.dataset import make_action_windows
from RetroMend.predictors.ga_acp import GAACP, GAACPConfig
from RetroMend.predictors.graph import chain_adjacency
from RetroMend.predictors.quantile import pinball_loss, sort_quantiles


def _model(**overrides):
    cfg = GAACPConfig(
        input_dim=12, past_len=8, horizon=3, n_tl=3, c_per_tl=4,
        n_actions=4, d_model=16, n_heads=4, num_layers=1, dropout=0.0,
        quantiles=(0.1, 0.5, 0.9),
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    torch.manual_seed(0)
    return GAACP(cfg).eval()


def test_forward_shapes():
    model = _model()
    x = torch.randn(2, 8, 12)
    a = torch.randn(2, 3, 4)
    out = model(x, a)
    assert out.mean.shape == (2, 3, 12)
    assert out.quantiles.shape == (2, 3, 12, 3)


def test_action_conditioning_changes_output():
    model = _model()
    x = torch.randn(2, 8, 12)
    a0 = torch.zeros(2, 3, 4)
    a1 = torch.ones(2, 3, 4)
    with torch.no_grad():
        m0 = model(x, a0).mean
        m1 = model(x, a1).mean
    assert not torch.allclose(m0, m1)


def test_action_conditioning_single_intersection():
    # Regression: GraphMixer used to broadcast the pooled TL vector back to
    # every variable token.  With n_tl=1 that made all 16 tokens identical,
    # so cross-attention was uniform and actions had no effect at all.
    model = _model(input_dim=12, n_tl=1, c_per_tl=12)
    x = torch.randn(2, 8, 12)
    a0 = torch.zeros(2, 3, 4)
    a1 = torch.ones(2, 3, 4)
    with torch.no_grad():
        m0 = model(x, a0).mean
        m1 = model(x, a1).mean
    assert not torch.allclose(m0, m1)


def test_action_at_first_horizon_affects_later_horizons():
    # A switch at t must propagate to t+1..t+H; otherwise lookahead can only
    # ever see a one-step effect and PFCC cannot rank action sequences.
    model = _model(input_dim=12, n_tl=1, c_per_tl=12)
    x = torch.randn(1, 8, 12)
    a0 = torch.zeros(1, 3, 4)
    a1 = a0.clone()
    a1[:, 0, 0] = 1.0
    with torch.no_grad():
        m0 = model(x, a0).mean
        m1 = model(x, a1).mean
    for h in range(1, 3):
        assert not torch.allclose(m0[:, h], m1[:, h]), h


def test_graph_mixer_preserves_token_identity():
    from RetroMend.predictors.graph import GraphMixer

    mixer = GraphMixer(d_model=8, n_tl=1, c_per_tl=4, n_heads=2, dropout=0.0)
    tokens = torch.randn(1, 4, 8)
    with torch.no_grad():
        out = mixer(tokens, chain_adjacency(1))
    # variable tokens must stay distinguishable after graph mixing
    assert not torch.allclose(out[:, 0], out[:, 1])
    assert not torch.allclose(out[:, 2], out[:, 3])


def test_residual_zero_output_is_persistence():
    model = _model(residual=True)
    with torch.no_grad():
        model.out.weight.zero_()
        model.out.bias.zero_()
    x = torch.randn(2, 8, 12)
    out = model(x, torch.zeros(2, 3, 4))
    assert torch.allclose(out.mean, x[:, -1, :].unsqueeze(1), atol=1e-6)


def test_ablation_flags_disable_graph_and_action():
    model = _model(use_graph=False, use_action=False)
    x = torch.randn(2, 8, 12)
    a0 = torch.zeros(2, 3, 4)
    a1 = torch.ones(2, 3, 4)
    with torch.no_grad():
        m0 = model(x, a0).mean
        m1 = model(x, a1).mean
    # action inputs must not affect an ablation without action conditioning
    assert torch.allclose(m0, m1)
    assert m0.shape == (2, 3, 12)


def test_quantiles_are_sorted():
    model = _model()
    x = torch.randn(4, 8, 12)
    q = model(x, torch.zeros(4, 3, 4)).quantiles
    assert torch.all(q[..., 0] <= q[..., 1] + 1e-6)
    assert torch.all(q[..., 1] <= q[..., 2] + 1e-6)


def test_pinball_loss_zero_for_perfect_prediction():
    target = torch.randn(2, 3, 12)
    pred = sort_quantiles(target.unsqueeze(-1).repeat(1, 1, 1, 3))
    loss = pinball_loss(pred, target, (0.1, 0.5, 0.9))
    assert loss.item() == 0.0


def test_chain_adjacency():
    adj = chain_adjacency(4)
    assert adj.shape == (4, 4)
    assert adj[0, 1] == 1 and adj[1, 0] == 1
    assert adj[0, 2] == 0
    assert torch.all(torch.diag(adj) == 1)


def test_make_action_windows_alignment():
    actions = np.arange(20, dtype=np.float32).reshape(10, 2)
    A, anchors = make_action_windows(actions, L=3, H=2)
    # anchors: t = 2..7 (last = T-H-1 = 7)
    assert anchors.tolist() == list(range(2, 8))
    assert A.shape == (6, 2, 2)
    # For anchor t=2, future actions are actions[3:5]
    np.testing.assert_array_equal(A[0], actions[3:5])


def test_config_from_legacy_payload_disables_causal_gru():
    from RetroMend.predictors.ga_acp import config_from_payload
    cfg = GAACPConfig(
        input_dim=12, past_len=8, horizon=3, n_tl=1, c_per_tl=12,
        n_actions=4, d_model=16, n_heads=4, num_layers=1,
    )
    payload = {"config": asdict(cfg), "state_dict": {}}
    legacy = config_from_payload(payload)
    assert legacy.causal_action is False


def test_save_load_roundtrip(tmp_path):
    model = _model()
    path = tmp_path / "ga_acp.pt"
    model.save(path)
    loaded = GAACP.load(path)
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k
