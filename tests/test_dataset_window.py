"""Tests for the canonical forecasting window construction (P0-1).

The old collector used a rolling deque and produced Y windows that contained
past/current frames. These tests pin down the correct alignment:

    X = traj[t-L+1 : t+1]
    Y = traj[t+1   : t+H+1]
"""
import numpy as np
import pytest

from RetroMend.predictors.dataset import (
    make_windows,
    make_windows_from_trajectories,
)


def _monotonic_traj(T: int, C: int = 2) -> np.ndarray:
    """Frame t has value t in every channel; easy to assert alignment."""
    base = np.arange(T, dtype=np.float32)[:, None]
    return np.repeat(base, C, axis=1)


def test_window_alignment_and_shapes():
    T, C, L, H = 20, 2, 4, 3
    traj = _monotonic_traj(T, C)

    X, Y, anchors = make_windows(traj, L=L, H=H, stride=1)

    n = T - L - H + 1
    assert X.shape == (n, L, C)
    assert Y.shape == (n, H, C)
    assert anchors.shape == (n,)
    assert anchors[0] == L - 1
    assert anchors[-1] == T - H - 1

    # First window: X = frames 0..3, Y = frames 4..6.
    np.testing.assert_array_equal(X[0, :, 0], np.array([0, 1, 2, 3], np.float32))
    np.testing.assert_array_equal(Y[0, :, 0], np.array([4, 5, 6], np.float32))

    # For every window: X ends at t, Y starts at t+1, Y ends at t+H.
    for i, t in enumerate(anchors):
        np.testing.assert_array_equal(X[i, -1], traj[t])
        np.testing.assert_array_equal(Y[i, 0], traj[t + 1])
        np.testing.assert_array_equal(Y[i, -1], traj[t + H])


def test_future_labels_do_not_leak_into_history():
    """Regression test for P0-1: Y[0] must not equal X[-1]."""
    traj = _monotonic_traj(30)
    X, Y, _ = make_windows(traj, L=24, H=6, stride=1)
    assert not np.array_equal(X[0, -1], Y[0, 0])
    # Old buggy construction made Y[:, 4] == X[:, -1]; ensure it cannot happen.
    for i in range(X.shape[0]):
        assert not np.array_equal(X[i, -1], Y[i, 0])


def test_last_window_reaches_end_of_trajectory():
    T, L, H = 12, 5, 4
    traj = _monotonic_traj(T)
    X, Y, anchors = make_windows(traj, L=L, H=H)

    t = anchors[-1]
    assert t == T - H - 1
    np.testing.assert_array_equal(X[-1, -1], traj[t])
    np.testing.assert_array_equal(Y[-1, -1], traj[T - 1])


def test_short_trajectory_returns_empty_arrays():
    traj = _monotonic_traj(5)
    X, Y, anchors = make_windows(traj, L=4, H=3)
    assert X.shape == (0, 4, 2)
    assert Y.shape == (0, 3, 2)
    assert anchors.shape == (0,)


def test_stride_controls_anchor_spacing():
    traj = _monotonic_traj(20)
    X, Y, anchors = make_windows(traj, L=4, H=3, stride=2)
    np.testing.assert_array_equal(anchors, np.arange(3, 17, 2))
    assert X.shape[0] == 7
    assert Y.shape[0] == 7


def test_multi_trajectory_concatenation():
    t1 = _monotonic_traj(10)
    t2 = _monotonic_traj(12)
    X, Y, anchors = make_windows_from_trajectories([t1, t2], L=4, H=3)
    # Each trajectory yields T - L - H + 1 windows: 4 + 6 = 10.
    assert X.shape[0] == 10
    assert Y.shape[0] == 10
    assert anchors.shape[0] == 10


def test_invalid_inputs_raise():
    traj = _monotonic_traj(10)
    with pytest.raises(ValueError):
        make_windows(traj, L=0, H=3)
    with pytest.raises(ValueError):
        make_windows(traj, L=4, H=0)
    with pytest.raises(ValueError):
        make_windows(traj, L=4, H=3, stride=0)
    with pytest.raises(ValueError):
        make_windows(np.zeros((10, 2, 2)), L=4, H=3)
