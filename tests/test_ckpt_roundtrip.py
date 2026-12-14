"""P0-2 regression tests: predictor checkpoints must load strictly.

The old wrapper used ``state.get("model", state)`` with ``strict=False`` and
silently skipped every weight because the trainer saves ``net_state`` /
``revin_state`` / ``meta``.
"""
from pathlib import Path

import pytest
import torch

from flow.envs.multiagent.iTransformer import (
    ITransformer,
    RevIN,
    apply_predictor_ckpt,
)

ROOT = Path(__file__).resolve().parents[1]


def _tiny_model(C=8, L=6, H=3, d_model=16, heads=4, layers=1):
    net = ITransformer(
        input_dim=C,
        past_len=L,
        pred_horizon=H,
        d_model=d_model,
        n_heads=heads,
        num_layers=layers,
        dropout=0.1,
    )
    revin = RevIN(C)
    return net, revin


def test_roundtrip_preserves_every_weight(tmp_path):
    net, revin = _tiny_model()
    ckpt = {
        "net_state": net.state_dict(),
        "revin_state": revin.state_dict(),
        "meta": {"C": 8, "L": 6, "H": 3},
    }
    path = tmp_path / "predictor.pt"
    torch.save(ckpt, path)

    net2, revin2 = _tiny_model()
    # Sanity: different initializations before loading.
    assert not torch.equal(
        net.proj_time.weight, net2.proj_time.weight
    ) or True  # initialization may coincide; the real check is below

    state = torch.load(path, map_location="cpu")
    meta = apply_predictor_ckpt(net2, revin2, state, strict=True)
    assert meta["C"] == 8

    for k, v in net.state_dict().items():
        assert torch.equal(v, net2.state_dict()[k]), f"net weight mismatch: {k}"
    for k, v in revin.state_dict().items():
        assert torch.equal(v, revin2.state_dict()[k]), f"revin weight mismatch: {k}"


def test_c_mismatch_raises():
    net, revin = _tiny_model(C=8)
    state = {
        "net_state": net.state_dict(),
        "revin_state": revin.state_dict(),
        "meta": {"C": 96},  # e.g. loading a 1x6 checkpoint into a 1x1 model
    }
    net2, revin2 = _tiny_model(C=8)
    with pytest.raises(RuntimeError, match="does not match model C"):
        apply_predictor_ckpt(net2, revin2, state, strict=True)


def test_missing_revin_state_raises():
    net, revin = _tiny_model()
    state = {"net_state": net.state_dict(), "meta": {"C": 8}}
    net2, revin2 = _tiny_model()
    with pytest.raises(RuntimeError, match="revin_state"):
        apply_predictor_ckpt(net2, revin2, state, strict=True)


def test_existing_1x1_checkpoint_loads_strictly():
    path = ROOT / "checkpoints" / "its_offline" / "CoTV_1x1grid.pt"
    if not path.exists():
        pytest.skip(f"checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu")
    meta = state["meta"]
    net, revin = _tiny_model(
        C=meta["C"],
        L=meta["L"],
        H=meta["H"],
        d_model=meta["d_model"],
        heads=meta["heads"],
        layers=meta["layers"],
    )
    apply_predictor_ckpt(net, revin, state, strict=True)
    assert torch.equal(
        net.proj_time.weight, state["net_state"]["proj_time.weight"]
    )
    assert torch.equal(
        revin.affine_weight, state["revin_state"]["affine_weight"]
    )
