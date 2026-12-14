"""B3 gate plumbing: GA-ACP pressure head + runtime prediction."""
import numpy as np

from cotvts.control.ga_acp_runtime import GAACPRuntime
from RetroMend.predictors.train import train_ga_acp


def test_pressure_head_trains_and_runtime(tmp_path):
    rng = np.random.default_rng(0)
    N, L, H, C, Cpa, n_tl = 32, 6, 3, 8, 4, 2
    X = rng.normal(size=(N, L, C)).astype(np.float32)
    Y = np.stack(
        [X[:, -1, :] + 0.05 * rng.normal(size=(N, C)) for _ in range(H)],
        axis=1,
    ).astype(np.float32)
    A = rng.normal(size=(N, H, 3)).astype(np.float32)
    P = rng.normal(size=(N, H, n_tl)).astype(np.float32)
    P0 = rng.normal(size=(N, n_tl)).astype(np.float32)
    data = tmp_path / "pressure.npz"
    np.savez_compressed(
        data, X=X, Y=Y, A=A, P=P, P0=P0, L=L, H=H, C=C,
        C_per_agent=Cpa, frame_interval=2, seed=0,
        pair_id=np.repeat(np.arange(N // 2), 2).astype(np.int64),
        branch=np.tile(np.array([0, 1], np.int8), N // 2),
    )
    ckpt = tmp_path / "ga_acp_pressure.pt"
    train_ga_acp(
        str(data), str(ckpt), epochs=1, batch_size=8, val_frac=0.25,
        d_model=16, n_heads=4, num_layers=1, dropout=0.0, device="cpu",
        pressure_weight=1.0,
    )
    rt = GAACPRuntime(str(ckpt), device="cpu")
    pred = rt.predict_pressure(X[:4], A[:4])
    assert pred.shape == (4, H, n_tl)
    assert np.isfinite(pred).all()
