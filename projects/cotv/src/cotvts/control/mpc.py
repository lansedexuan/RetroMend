"""Duration-level receding-horizon planner for PFCC (I19).

For one TL, candidate plans are "switch at future frame k, then hold" for
k in ``switch_frames`` plus "hold for the whole horizon" (no switch).  The
frozen GA-ACP scores each candidate by predicted target-TL queue plus an
optional upper-quantile risk penalty.  A plan is accepted only if it improves
on the all-hold plan by ``margin``; the wrapper executes the first frame and
re-plans every ``plan_every`` frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass
class MPCConfig:
    horizon: int = 12
    switch_frames: Sequence[int] = (0, 3, 6, 9)
    plan_every: int = 6
    margin: float = 0.0
    risk_lambda: float = 0.0
    queue_agg: str = "mean"


def _queue_series(mean: np.ndarray, runtime, queue_agg: str = "mean"):
    idx = runtime.queue_indices()
    q = mean[:, :, idx]
    n_tl = int(runtime.config.n_tl)
    n_edges = max(1, int(runtime.config.c_per_tl) // 4)
    q = q.reshape(q.shape[0], q.shape[1], n_tl, n_edges)
    if queue_agg == "mean":
        return q.mean(axis=-1)
    if queue_agg == "max":
        return q.max(axis=-1)
    raise ValueError(f"unknown queue_agg: {queue_agg}")


class MPCPlanner:
    def __init__(self, runtime, config: Optional[MPCConfig] = None):
        self.runtime = runtime
        self.config = config or MPCConfig()
        if self.config.horizon != int(runtime.config.horizon):
            raise ValueError(
                f"MPC horizon {self.config.horizon} != predictor "
                f"horizon {runtime.config.horizon}"
            )

    def _actions(self, tl: int, switch_frame: int,
                 n_actions: int) -> np.ndarray:
        a = np.zeros((1, self.config.horizon, n_actions), dtype=np.float32)
        if switch_frame < self.config.horizon:
            a[0, switch_frame, tl] = 1.0
        return a

    def score_tl(self, history: np.ndarray, tl: int,
                 n_actions: int) -> tuple[int, dict]:
        """Return (best_switch_frame, {frame: score}); frame==H means hold."""
        h = self.config.horizon
        candidates = list(int(k) for k in self.config.switch_frames if
                          0 <= int(k) < h) + [h]
        actions = np.concatenate(
            [self._actions(tl, k, n_actions) for k in candidates], axis=0
        )
        x = np.repeat(np.asarray(history, dtype=np.float32)[None],
                      len(candidates), axis=0)
        mean, quant = self.runtime.predict(x, actions)
        q = _queue_series(mean, self.runtime, self.config.queue_agg)
        target = q[:, :, tl].mean(axis=1)
        if self.config.risk_lambda > 0:
            idx = self.runtime.queue_indices()
            qq = quant[:, :, idx, -1]
            n_tl = int(self.runtime.config.n_tl)
            n_edges = max(1, int(self.runtime.config.c_per_tl) // 4)
            qq = qq.reshape(qq.shape[0], h, n_tl, n_edges)
            upper = qq[:, :, tl].mean(axis=2).mean(axis=1)
            target = target + float(self.config.risk_lambda) * upper
        scores = {k: float(v) for k, v in zip(candidates, target)}
        hold_score = scores[h]
        best = min(scores, key=scores.get)
        if scores[best] + float(self.config.margin) >= hold_score:
            best = h
        return int(best), scores

    def plan_all(self, history: np.ndarray, n_tl: int) -> list[int]:
        n_actions = int(self.runtime.config.n_actions)
        return [self.score_tl(history, tl, n_actions)[0]
                for tl in range(n_tl)]
