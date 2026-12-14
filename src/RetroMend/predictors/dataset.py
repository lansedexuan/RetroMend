"""Window construction for traffic forecasting datasets.

This module is the single source of truth for the (X, Y) alignment used by both
offline predictor training and the online wrapper. It replaces the old deque
logic that leaked past frames into the "future" labels (P0-1).

Convention
----------
`traj` is a sequence of frames, `traj[t]` is the state at time ``t0 + t * dt``.

For every anchor ``t``:

    X = traj[t - L + 1 : t + 1]   -> shape (L, C)   # ends at t
    Y = traj[t + 1 : t + H + 1]   -> shape (H, C)   # starts at t+1, ends at t+H

The frames in ``Y`` are the *future* frames. They never overlap with ``X``.

This is intentionally a pure function so it can be unit-tested without SUMO.
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

__all__ = [
    "make_windows",
    "make_windows_from_trajectories",
    "make_action_windows",
]


def _as_trajectory(traj: np.ndarray, name: str = "traj") -> np.ndarray:
    arr = np.asarray(traj, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (T, C), got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one frame")
    return arr


def make_windows(
    traj: np.ndarray,
    L: int,
    H: int,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice one trajectory into (X, Y) windows.

    Parameters
    ----------
    traj : np.ndarray
        Shape ``(T, C)``; frame ``t`` is the state at time ``t0 + t*dt``.
    L : int
        Number of past frames in ``X`` (including the anchor frame ``t``).
    H : int
        Number of future frames in ``Y`` (excluding the anchor frame).
    stride : int
        Step between consecutive anchors. Use ``stride=1`` for maximum data.

    Returns
    -------
    X : np.ndarray, shape ``(N, L, C)``
    Y : np.ndarray, shape ``(N, H, C)``
    anchors : np.ndarray, shape ``(N,)``
        Anchor frame indices; ``X[i, -1] == traj[anchors[i]]`` and
        ``Y[i, 0] == traj[anchors[i] + 1]``.

    Notes
    -----
    ``N = max(0, T - L - H + 1)`` when ``stride == 1``.
    """
    if L < 1 or H < 1:
        raise ValueError(f"L and H must be >= 1, got L={L}, H={H}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    arr = _as_trajectory(traj)
    T, C = arr.shape

    # Anchor t must satisfy:
    #   t - L + 1 >= 0      -> t >= L - 1
    #   t + H <= T - 1      -> t <= T - H - 1
    first = L - 1
    last = T - H  # exclusive
    if last <= first:
        return (
            np.empty((0, L, C), dtype=np.float32),
            np.empty((0, H, C), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    anchors = np.arange(first, last, stride, dtype=np.int64)
    X = np.stack([arr[t - L + 1 : t + 1] for t in anchors], axis=0)
    Y = np.stack([arr[t + 1 : t + H + 1] for t in anchors], axis=0)
    return X.astype(np.float32), Y.astype(np.float32), anchors


def make_action_windows(
    actions: np.ndarray,
    L: int,
    H: int,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice future-action windows aligned with :func:`make_windows`.

    ``actions[t]`` is the action applied between frame ``t`` and ``t+1``.
    For anchor ``t`` this returns ``actions[t+1 : t+H+1]``, i.e. exactly the
    actions that produced ``Y = traj[t+1 : t+H+1]``.

    Returns
    -------
    A_future : np.ndarray [N, H, A_dim]
    anchors  : np.ndarray [N]
    """
    if L < 1 or H < 1:
        raise ValueError(f"L and H must be >= 1, got L={L}, H={H}")
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"actions must be 2-D (T, A), got {arr.shape}")
    T = arr.shape[0]
    first, last = L - 1, T - H
    if last <= first:
        return (
            np.empty((0, H, arr.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    anchors = np.arange(first, last, stride, dtype=np.int64)
    A = np.stack([arr[t + 1 : t + H + 1] for t in anchors], axis=0)
    return A.astype(np.float32), anchors


def make_windows_from_trajectories(
    trajectories: Iterable[np.ndarray],
    L: int,
    H: int,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply :func:`make_windows` to multiple trajectories and concatenate.

    Returns
    -------
    X : np.ndarray, shape ``(N_total, L, C)``
    Y : np.ndarray, shape ``(N_total, H, C)``
    anchors : np.ndarray, shape ``(N_total,)``
        Frame indices *within each trajectory* (not globally unique).
    """
    Xs, Ys, As = [], [], []
    C = None
    for i, traj in enumerate(trajectories):
        arr = _as_trajectory(traj, name=f"trajectories[{i}]")
        if C is None:
            C = arr.shape[1]
        elif arr.shape[1] != C:
            raise ValueError(
                f"all trajectories must have the same C; got {C} and {arr.shape[1]}"
            )
        X, Y, anchors = make_windows(arr, L=L, H=H, stride=stride)
        Xs.append(X)
        Ys.append(Y)
        As.append(anchors)

    if not Xs or C is None:
        raise ValueError("trajectories must be a non-empty iterable")
    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(Ys, axis=0),
        np.concatenate(As, axis=0),
    )
