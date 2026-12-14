"""End-to-end smoke test for the GA-ACP trainer on synthetic data."""
import numpy as np

from RetroMend.predictors.train import (
    _metrics,
    _split_mask,
    _split_masks,
    _variable_indices,
    evaluate_ga_acp,
    train_ga_acp,
)


def test_variable_indices_follow_collector_layout():
    # 2 TL agents, 2 incoming edges each, 4 features per edge.
    assert _variable_indices(16, 8) == [
        [0, 4, 8, 12],
        [1, 5, 9, 13],
        [2, 6, 10, 14],
        [3, 7, 11, 15],
    ]


def test_variable_indices_with_phase_feature():
    # 2 TL agents * (2 edges * 4 features + 1 phase) = 18 channels.
    idx = _variable_indices(18, 9)
    assert idx == [
        [0, 4, 9, 13],
        [1, 5, 10, 14],
        [2, 6, 11, 15],
        [3, 7, 12, 16],
    ]
    # phase channels (8, 17) must never be treated as queue/density
    assert 8 not in idx[2] and 17 not in idx[2]


def test_split_masks_by_episode():
    ep = np.repeat(np.arange(5), 2)  # 10 windows, 5 episodes
    train, val = _split_masks(10, 0.4, ep)
    assert val.tolist() == [False] * 6 + [True] * 4
    assert train.tolist() == [True] * 6 + [False] * 4
    assert _split_mask(10, "all", 0.4, ep).all()
    assert _split_mask(10, "train", 0.4, ep).tolist() == train.tolist()


def test_metrics_per_variable_uses_agent_blocks():
    target = np.zeros((2, 3, 16), dtype=np.float32)
    pred = np.zeros_like(target)
    pred[:, :, [2, 6, 10, 14]] = 1.0  # queue channels only
    m = _metrics(pred, target, target[:, -1, :], c_per_agent=8)
    by_name = {v["variable"]: v["mae"] for v in m["per_variable"]}
    assert by_name["queue"] == 1.0
    assert by_name["density"] == 0.0
    assert by_name["speed"] == 0.0
    assert by_name["dist"] == 0.0


def test_train_eval_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    N, L, H, C, Cpa = 32, 6, 3, 8, 4
    X = rng.normal(size=(N, L, C)).astype(np.float32)
    # future is last history frame + small noise; a learnable signal
    Y = np.stack([X[:, -1, :] + 0.05 * rng.normal(size=(N, C))
                  for _ in range(H)], axis=1).astype(np.float32)
    A = rng.normal(size=(N, H, 3)).astype(np.float32)
    data = tmp_path / "synthetic.npz"
    np.savez_compressed(
        data, X=X, Y=Y, A=A, L=L, H=H, C=C, C_per_agent=Cpa,
        frame_interval=2, seed=0,
    )
    ckpt = tmp_path / "ga_acp.pt"
    train_ga_acp(
        str(data), str(ckpt), epochs=1, batch_size=8, val_frac=0.25,
        d_model=16, n_heads=4, num_layers=1, dropout=0.0, device="cpu",
    )
    assert ckpt.exists()
    m = evaluate_ga_acp(str(data), str(ckpt), batch_size=8, device="cpu")
    assert len(m["per_horizon"]) == H
    # 4 semantic variables, each aggregates C/4 channels (C=8 -> 2 each)
    assert len(m["per_variable"]) == 4
    assert np.isfinite(m["overall_mae"])
