"""Runtime adapter for a frozen GA-ACP checkpoint (PFCC building block).

The training code stores ``config/state_dict/norm/action_norm``; this adapter
exposes a small NumPy-in/NumPy-out interface so the SUMO wrapper and offline
analysis do not depend on training internals.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ..predictors.ga_acp import GAACP, config_from_payload
from ..predictors.train import _variable_indices


class GAACPRuntime:
    def __init__(self, ckpt_path: str, device: Optional[str] = None,
                 calibrate_queue: bool = True):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        payload = torch.load(
            ckpt_path, map_location=self.device, weights_only=False
        )
        self.config = config_from_payload(payload)
        self.model = GAACP(self.config).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.norm = payload["norm"]
        self.action_norm = payload.get("action_norm", {
            "mean": np.zeros(self.config.n_actions, dtype=np.float32),
            "std": np.ones(self.config.n_actions, dtype=np.float32),
        })
        self.meta = payload.get("meta", {})
        # train.py fits this on validation and applies it in offline metrics.
        # Runtime must use the same calibration or PFCC sees a different model.
        self.residual_scale = payload.get("residual_scale")
        self.pressure_norm = payload.get("pressure_norm")
        # Control-oriented diagnostics can keep queue predictions uncalibrated:
        # MAE calibration often sets queue alpha=0, which makes lookahead
        # action-blind.  The default preserves offline-metric calibration.
        self.calibrate_queue = bool(calibrate_queue)
        self._c_per_agent = int(
            self.meta.get("C_per_agent") or self.config.c_per_tl
        )

    def _apply_residual_scale(self, values: np.ndarray,
                              base: np.ndarray) -> np.ndarray:
        """Apply the checkpoint's per-horizon/variable residual shrinkage.

        ``values`` is ``[B,H,C]`` or ``[B,H,C,Q]``; ``base`` is ``[B,C]``
        (the last observed frame).  Mirrors ``train._apply_residual_scale``.
        """
        scale = self.residual_scale
        if scale is None:
            return values
        scale = np.asarray(scale, dtype=np.float32)
        if not self.calibrate_queue:
            scale = scale.copy()
            scale[:, 2] = 1.0  # density, speed, QUEUE, dist
        c = values.shape[2]
        if scale.shape != (values.shape[1], 4):
            raise ValueError(
                f"residual_scale shape {scale.shape} != "
                f"({values.shape[1]}, 4)"
            )
        out = np.array(values, copy=True)
        for v, idx in enumerate(
            _variable_indices(c, self._c_per_agent)
        ):
            a = scale[:, v][None, :, None]
            b = base[:, idx][:, None, :]
            if out.ndim == 3:
                out[:, :, idx] = b + a * (out[:, :, idx] - b)
            else:
                out[:, :, idx, :] = (
                    b[..., None] + a[..., None]
                    * (out[:, :, idx, :] - b[..., None])
                )
        return out

    @torch.no_grad()
    def predict(self, x: np.ndarray,
                actions: Optional[np.ndarray] = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mean [B,H,C], quantiles [B,H,C,Q])`` in original scale."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        b = x.shape[0]
        if actions is None:
            actions = np.zeros(
                (b, self.config.horizon, self.config.n_actions),
                dtype=np.float32,
            )
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 2:
            actions = actions[None]
        if actions.shape[0] == 1 and b > 1:
            actions = np.repeat(actions, b, axis=0)
        if actions.shape != (b, self.config.horizon, self.config.n_actions):
            raise ValueError(
                f"actions shape {actions.shape} != "
                f"{(b, self.config.horizon, self.config.n_actions)}"
            )

        xn = (x - self.norm["mean"]) / self.norm["std"]
        an = (actions - self.action_norm["mean"]) / self.action_norm["std"]
        out = self.model(
            torch.from_numpy(xn).to(self.device),
            torch.from_numpy(an).to(self.device),
        )
        mean = out.mean.cpu().numpy()
        quant = out.quantiles.cpu().numpy()
        mu = np.asarray(self.norm["mean"], dtype=np.float32)
        sd = np.asarray(self.norm["std"], dtype=np.float32)
        mean = mean * sd[None, None, :] + mu[None, None, :]
        quant = (quant * sd[None, None, :, None]
                 + mu[None, None, :, None])
        base = x[:, -1, :]
        mean = self._apply_residual_scale(mean, base)
        quant = self._apply_residual_scale(quant, base)
        return mean, quant

    @torch.no_grad()
    def predict_pressure(self, x: np.ndarray,
                         actions: Optional[np.ndarray] = None
                         ) -> np.ndarray:
        """Return predicted pressure change ``[B,H,n_tl]`` (P - P0)."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        b = x.shape[0]
        if actions is None:
            actions = np.zeros(
                (b, self.config.horizon, self.config.n_actions),
                dtype=np.float32,
            )
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 2:
            actions = actions[None]
        if actions.shape[0] == 1 and b > 1:
            actions = np.repeat(actions, b, axis=0)
        if actions.shape != (b, self.config.horizon, self.config.n_actions):
            raise ValueError(
                f"actions shape {actions.shape} != "
                f"{(b, self.config.horizon, self.config.n_actions)}"
            )
        xn = (x - self.norm["mean"]) / self.norm["std"]
        an = (actions - self.action_norm["mean"]) / self.action_norm["std"]
        out = self.model(
            torch.from_numpy(xn).to(self.device),
            torch.from_numpy(an).to(self.device),
        )
        if out.aux is None or "pressure" not in out.aux:
            raise RuntimeError(
                "checkpoint has no pressure head; train with --pressure-weight"
            )
        pred = out.aux["pressure"].cpu().numpy()
        if self.pressure_norm is not None:
            pred = (pred * float(self.pressure_norm["std"])
                    + float(self.pressure_norm["mean"]))
        return pred

    def queue_indices(self) -> list[int]:
        """Channel indices of the queue feature for the collector layout."""
        c_pa = self.config.c_per_tl
        n_tl = self.config.n_tl
        n_edges = max(1, c_pa // 4)
        return [
            a * c_pa + e * 4 + 2
            for a in range(n_tl) for e in range(n_edges)
        ]

    def _queue_series(self, mean: np.ndarray,
                      queue_agg: str = "mean") -> np.ndarray:
        """Aggregate predicted queue over edges as ``[B,H,n_tl]``.

        ``range`` = max-min (queue imbalance / starvation signal); ``max``
        focuses on the worst approach; ``min`` favours switching (it lowers
        the least-loaded approach's queue under the fitted model).
        """
        return self._variable_series(mean, "queue", queue_agg)

    def _variable_series(self, mean: np.ndarray, variable: str = "queue",
                         queue_agg: str = "mean") -> np.ndarray:
        """Aggregate one predicted variable over edges as ``[B,H,n_tl]``."""
        names = {"density": 0, "speed": 1, "queue": 2, "dist": 3}
        if variable not in names:
            raise ValueError(f"unknown potential variable: {variable}")
        idx = _variable_indices(mean.shape[2], self._c_per_agent)[names[variable]]
        q = mean[:, :, idx]  # [B,H,n_tl*n_edges]
        n_tl = self.config.n_tl
        n_edges = max(1, self.config.c_per_tl // 4)
        q = q.reshape(q.shape[0], q.shape[1], n_tl, n_edges)
        if queue_agg == "mean":
            return q.mean(axis=-1)
        if queue_agg == "max":
            return q.max(axis=-1)
        if queue_agg == "min":
            return q.min(axis=-1)
        if queue_agg == "range":
            return q.max(axis=-1) - q.min(axis=-1)
        raise ValueError(f"unknown queue_agg: {queue_agg}")

    def congestion_potential_per_tl(
        self,
        x: np.ndarray,
        actions: Optional[np.ndarray] = None,
        horizon_weights: Optional[np.ndarray] = None,
        queue_agg: str = "mean",
        variable: str = "queue",
    ) -> np.ndarray:
        """PBRS potential per TL: signed weighted predicted variable, [B,n_tl].

        Queue/density/dist are costs (negative sign); speed is a benefit
        (positive sign).
        """
        mean, _ = self.predict(x, actions)
        q = self._variable_series(
            mean, variable, queue_agg=queue_agg
        )  # [B,H,n_tl]
        if horizon_weights is None:
            score = q.mean(axis=1)
        else:
            w = np.asarray(horizon_weights, dtype=np.float32)
            if w.shape != (self.config.horizon,):
                raise ValueError(
                    f"horizon_weights shape {w.shape} != "
                    f"({self.config.horizon},)"
                )
            w = w / max(float(w.sum()), 1e-12)
            score = (q * w[None, :, None]).sum(axis=1)
        sign = 1.0 if variable == "speed" else -1.0
        return (sign * score).astype(np.float32)

    def congestion_potential(
        self,
        x: np.ndarray,
        actions: Optional[np.ndarray] = None,
        horizon_weights: Optional[np.ndarray] = None,
        queue_agg: str = "mean",
        variable: str = "queue",
    ) -> np.ndarray:
        """Global PBRS potential (mean over TLs), shape ``[B]``."""
        per_tl = self.congestion_potential_per_tl(
            x, actions, horizon_weights, queue_agg=queue_agg,
            variable=variable,
        )
        return per_tl.mean(axis=1).astype(np.float32)
