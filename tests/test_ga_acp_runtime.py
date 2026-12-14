"""Runtime adapter smoke test on a tiny synthetic checkpoint."""
import numpy as np

from cotvts.control.ga_acp_runtime import GAACPRuntime
from cotvts.control.pfcc import PFCCController
from RetroMend.predictors.train import train_ga_acp


def test_runtime_predict_and_potential(tmp_path):
    rng = np.random.default_rng(1)
    N, L, H, C, Cpa = 16, 6, 3, 16, 8
    X = rng.normal(size=(N, L, C)).astype(np.float32)
    Y = np.stack([X[:, -1, :] + 0.1 * rng.normal(size=(N, C))
                  for _ in range(H)], axis=1).astype(np.float32)
    A = rng.normal(size=(N, H, 3)).astype(np.float32)
    data = tmp_path / "d.npz"
    np.savez_compressed(
        data, X=X, Y=Y, A=A, L=L, H=H, C=C, C_per_agent=Cpa,
        frame_interval=2, seed=0,
    )
    ckpt = tmp_path / "m.pt"
    train_ga_acp(
        str(data), str(ckpt), epochs=1, batch_size=8, val_frac=0.25,
        d_model=16, n_heads=4, num_layers=1, dropout=0.0, device="cpu",
    )
    rt = GAACPRuntime(str(ckpt), device="cpu")
    mean, quant = rt.predict(X[:4], A[:4])
    assert mean.shape == (4, H, C)
    assert quant.shape == (4, H, C, 3)
    assert np.isfinite(mean).all()
    assert len(rt.queue_indices()) == 4  # 2 TL agents * 2 edges
    pot = rt.congestion_potential(X[:4], A[:4])
    assert pot.shape == (4,)
    assert np.isfinite(pot).all()
    per_tl = rt.congestion_potential_per_tl(X[:4], A[:4])
    assert per_tl.shape == (4, 2)

    # A single history without batch dim is accepted.
    mean1, _ = rt.predict(X[0], A[0])
    assert mean1.shape == (1, H, C)

    ctrl = PFCCController(rt)
    vec = ctrl.select_signal_actions(X[0], A[0, 0], n_tl=2)
    assert vec.shape == (3,)
    assert set(vec[:2].tolist()) <= {0.0, 1.0}
    assert vec[2] == A[0, 0, 2]
    assert np.isfinite(ctrl.potential(X[0], vec))

    # residual_scale=0 must collapse predictions to persistence, proving the
    # runtime applies the same calibration as offline evaluation.
    rt.residual_scale = np.zeros((H, 4), dtype=np.float32)
    mean0, quant0 = rt.predict(X[:4], A[:4])
    base = X[:4, -1, :]
    assert np.allclose(mean0, base[:, None, :], atol=1e-6)
    assert np.allclose(quant0, base[:, None, :, None], atol=1e-6)

    # queue aggregation: 2 TL * 2 edges -> per-TL mean/max/range
    qmean = np.zeros((1, 1, C), dtype=np.float32)
    qmean[0, 0, rt.queue_indices()] = [0.0, 2.0, 4.0, 6.0]
    assert np.allclose(rt._queue_series(qmean, "mean")[0, 0], [1.0, 5.0])
    assert np.allclose(rt._queue_series(qmean, "max")[0, 0], [2.0, 6.0])
    assert np.allclose(rt._queue_series(qmean, "range")[0, 0], [2.0, 2.0])

    # raw queue calibration keeps queue channels unshrunk while other
    # variables still shrink to persistence.
    vals = np.zeros((1, H, C), dtype=np.float32)
    base1 = np.ones((1, C), dtype=np.float32)
    rt.calibrate_queue = False
    out = rt._apply_residual_scale(vals, base1)
    qidx = rt.queue_indices()
    assert np.allclose(out[0, :, qidx], 0.0)
    other = [i for i in range(C) if i not in set(qidx)]
    assert np.allclose(out[0, :, other], 1.0)
