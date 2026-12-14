"""Training/evaluation utilities for GA-ACP (P1).

Dataset npz fields (produced by the collector):
  X : [N, L, C]
  Y : [N, H, C]
  A : [N, H, A_dim]   optional future actions; zeros if absent
  L, H, C, C_per_agent, frame_interval, ...
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .ga_acp import GAACP, GAACPConfig, config_from_payload
from .metrics import (
    interval_score as _interval_score,
    mae as _mae,
    mpiw as _mpiw,
    picp as _picp,
    pinball_by_level as _pinball_by_level,
    rmse as _rmse,
    skill_score as _skill,
    smape as _smape,
)
from .quantile import pinball_loss

DEFAULT_N_ACTIONS = 7  # 6 TL phase flags + mean CAV acceleration


def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], dict]:
    d = np.load(path)
    X = np.asarray(d["X"], dtype=np.float32)
    Y = np.asarray(d["Y"], dtype=np.float32)
    A = np.asarray(d["A"], dtype=np.float32) if "A" in d.files else None
    meta = {
        "L": int(d["L"]),
        "H": int(d["H"]),
        "C": int(d["C"]),
        "C_per_agent": int(d["C_per_agent"]) if "C_per_agent" in d.files else None,
        "frame_interval": int(d["frame_interval"]) if "frame_interval" in d.files else None,
        "seed": int(d["seed"]) if "seed" in d.files else None,
        "num_local_edges": int(d["num_local_edges"]) if "num_local_edges" in d.files else None,
        "num_observed": int(d["num_observed"]) if "num_observed" in d.files else None,
        "phase": bool(int(d["phase"])) if "phase" in d.files else None,
        "feature_version": str(d["feature_version"]) if "feature_version" in d.files else None,
        "tl_ids": str(d["tl_ids"]) if "tl_ids" in d.files else None,
        "action_dim": int(d["action_dim"]) if "action_dim" in d.files else None,
    }
    if "episode_ids" in d.files:
        meta["episode_ids"] = np.asarray(d["episode_ids"], dtype=np.int64)
    else:
        meta["episode_ids"] = None
    return X, Y, A, meta


def _infer_layout(C: int, c_per_agent: Optional[int]) -> Tuple[int, int]:
    if c_per_agent and c_per_agent > 0 and C % c_per_agent == 0:
        return C // c_per_agent, c_per_agent
    return 1, C


def _variable_indices(C: int, c_per_agent: Optional[int]):
    """Channel indices for [density, speed, queue, dist] per TL agent.

    Collector layout is per-agent contiguous, and inside one agent block the
    four features repeat per incoming edge:
        agent0: [dens, speed, queue, dist] * n_edges
        agent1: ...
    So the old ``range(v, C, 4)`` only works when all agents have one edge.
    """
    if c_per_agent and c_per_agent >= 4 and C % c_per_agent == 0:
        n_tl = C // c_per_agent
        # Optional phase feature is appended after 4*n_edges channels.
        n_edges = (c_per_agent - 1) // 4 if c_per_agent % 4 == 1 else c_per_agent // 4
        n_edges = max(1, n_edges)
        return [
            [a * c_per_agent + e * 4 + v
             for a in range(n_tl) for e in range(n_edges)]
            for v in range(4)
        ]
    return [list(range(v, C, 4)) for v in range(4)]


def _apply_residual_scale(pred: np.ndarray, base: np.ndarray,
                          scale: np.ndarray, C: int,
                          c_per_agent: Optional[int]) -> np.ndarray:
    """Shrink residual predictions toward persistence per horizon/variable."""
    out = np.array(pred, copy=True)
    for v, idx in enumerate(_variable_indices(C, c_per_agent)):
        a = np.asarray(scale[:, v], dtype=np.float32)[None, :, None]
        b = base[:, idx][:, None, :]
        out[:, :, idx] = b + a * (out[:, :, idx] - b)
    return out


def _calibrate_residual_scale(pred: np.ndarray, target: np.ndarray,
                              base: np.ndarray, C: int,
                              c_per_agent: Optional[int]) -> np.ndarray:
    """Choose per-horizon/per-variable residual shrinkage on validation."""
    H = target.shape[1]
    scale = np.ones((H, 4), dtype=np.float32)
    grid = np.linspace(0.0, 1.25, 11, dtype=np.float32)
    for v, idx in enumerate(_variable_indices(C, c_per_agent)):
        for h in range(H):
            yt = target[:, h, idx]
            b = base[:, idx]
            r = pred[:, h, idx] - b
            best_mae = float(np.mean(np.abs(b - yt)))
            best_a = 0.0
            for a in grid:
                mae = float(np.mean(np.abs(b + a * r - yt)))
                if mae < best_mae - 1e-9:
                    best_mae = mae
                    best_a = float(a)
            scale[h, v] = best_a
    return scale


def _metrics(
    pred: np.ndarray, target: np.ndarray, last_hist: np.ndarray,
    c_per_agent: Optional[int] = None,
    quantiles: Optional[np.ndarray] = None,
    quantile_levels: Optional[Sequence[float]] = None,
) -> dict:
    """Per-horizon and per-variable metrics in original scale.

    pred/target: [N,H,C]; last_hist: [N,C];
    quantiles: optional [N,H,C,Q] (sorted) in original scale.
    Definitions follow ``docs/15_PREDICTION_METRICS.md``.
    """
    n, h, c = target.shape
    levels = tuple(float(v) for v in (
        quantile_levels if quantile_levels is not None else (0.1, 0.5, 0.9)
    ))
    per_h = []
    for hh in range(h):
        yt = target[:, hh, :]
        yp = pred[:, hh, :]
        rec = dict(
            horizon=hh + 1,
            mae=_mae(yt, yp),
            rmse=_rmse(yt, yp),
            smape=_smape(yt, yp),
            persistence_mae=_mae(yt, last_hist),
            skill=_skill(yt, yp, last_hist),
        )
        if quantiles is not None:
            q = quantiles[:, hh, :, :]
            lo = q[..., 0]
            hi = q[..., -1]
            rec["coverage"] = _picp(yt, lo, hi)
            rec["interval_width"] = _mpiw(lo, hi)
            rec["interval_score"] = _interval_score(
                yt, lo, hi, alpha=2.0 * levels[0]
            )
            rec["pinball"] = _pinball_by_level(yt, q, levels)
            rec["pinball_mean"] = float(
                np.mean(list(rec["pinball"].values()))
            )
        per_h.append(rec)
    # per-variable (pooled over horizons), using the collector channel layout
    per_v = []
    names = ["density", "speed", "queue", "dist"]
    for name, idx in zip(names, _variable_indices(c, c_per_agent)):
        if len(idx) == 0:
            continue
        yt = target[:, :, idx]
        yp = pred[:, :, idx]
        base = last_hist[:, idx]
        base_rep = np.repeat(base[:, None, :], h, axis=1)
        per_v.append(dict(
            variable=name,
            mae=_mae(yt, yp),
            rmse=_rmse(yt, yp),
            persistence_mae=_mae(yt, base_rep),
            skill=_skill(yt, yp, base_rep),
        ))
    base_all = np.repeat(last_hist[:, None, :], h, axis=1)
    out = dict(
        per_horizon=per_h,
        per_variable=per_v,
        overall_mae=_mae(pred, target),
        overall_persistence_mae=_mae(target, base_all),
        overall_skill=_skill(target, pred, base_all),
    )
    if quantiles is not None:
        lo = quantiles[..., 0]
        hi = quantiles[..., -1]
        out["coverage"] = _picp(target, lo, hi)
        out["interval_width"] = _mpiw(lo, hi)
        out["interval_score"] = _interval_score(
            target, lo, hi, alpha=2.0 * levels[0]
        )
        out["pinball"] = _pinball_by_level(target, quantiles, levels)
        out["pinball_mean"] = float(np.mean(list(out["pinball"].values())))
    return out


def _split_masks(n: int, val_frac: float,
                 episode_ids: Optional[np.ndarray]):
    """Chronological-by-episode split, avoiding overlapping-window leakage."""
    if (episode_ids is not None and len(episode_ids) == n
            and len(np.unique(episode_ids)) >= 2):
        eps = np.unique(episode_ids)
        n_val = max(1, int(round(len(eps) * val_frac)))
        n_val = min(n_val, len(eps) - 1)
        val_eps = set(eps[-n_val:].tolist())
        val_mask = np.array([int(e) in val_eps for e in episode_ids])
        train_mask = ~val_mask
        if train_mask.any() and val_mask.any():
            return train_mask, val_mask
    n_train = max(1, int(n * (1.0 - val_frac)))
    n_train = min(n_train, n - 1)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[:n_train] = True
    val_mask = ~train_mask
    return train_mask, val_mask


def _split_mask(n: int, split: str, val_frac: float,
                episode_ids: Optional[np.ndarray]):
    if split == "all":
        return np.ones(n, dtype=bool)
    train_mask, val_mask = _split_masks(n, val_frac, episode_ids)
    if split == "train":
        return train_mask
    if split == "val":
        return val_mask
    raise ValueError(f"unknown split: {split}")


def train_ga_acp(
    data_path: str,
    ckpt_path: str,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_frac: float = 0.2,
    n_actions: int = DEFAULT_N_ACTIONS,
    d_model: int = 64,
    n_heads: int = 4,
    num_layers: int = 2,
    dropout: float = 0.1,
    use_graph: bool = True,
    use_action: bool = True,
    residual: bool = True,
    calibrate: bool = True,
    pressure_weight: float = 0.0,
    pressure_rank_weight: float = 0.0,
    init_ckpt: Optional[str] = None,
    seed: int = 42,
    device: Optional[str] = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    X, Y, A, meta = load_npz(data_path)
    N, L, C = X.shape
    H = Y.shape[1]
    n_tl, c_per_tl = _infer_layout(C, meta.get("C_per_agent"))
    if A is None:
        A = np.zeros((N, H, n_actions), dtype=np.float32)
    if A.shape[0] != N or A.shape[1] != H:
        raise ValueError(f"A shape {A.shape} incompatible with X/Y")
    n_actions = int(A.shape[2])

    P = None
    P0 = None
    with np.load(data_path) as _d:
        if "P" in _d.files:
            P = np.asarray(_d["P"], dtype=np.float32)
        if "P0" in _d.files:
            P0 = np.asarray(_d["P0"], dtype=np.float32)
    if P is not None and (P.ndim != 3 or P.shape[0] != N
                          or P.shape[1] != H or P.shape[2] != n_tl):
        raise ValueError(
            f"P shape {P.shape} incompatible with (N,H,n_tl)="
            f"({N},{H},{n_tl})"
        )
    if P is not None and P0 is not None:
        if P0.shape != (N, n_tl):
            raise ValueError(f"P0 shape {P0.shape} != ({N},{n_tl})")
        # Pressure head predicts the action-induced change, not the
        # state-dominated absolute pressure.
        P = P - P0[:, None, :]
    pressure_dim = int(P.shape[2]) if P is not None else 0
    if pressure_weight <= 0.0:
        pressure_dim = 0
    pair_ids = None
    branch = None
    with np.load(data_path) as _d:
        if "pair_id" in _d.files and "branch" in _d.files:
            pair_ids = np.asarray(_d["pair_id"], dtype=np.int64)
            branch = np.asarray(_d["branch"], dtype=np.int8)

    train_mask, val_mask = _split_masks(N, val_frac, meta.get("episode_ids"))
    Xtr, Ytr, Atr = X[train_mask], Y[train_mask], A[train_mask]
    Xva, Yva, Ava = X[val_mask], Y[val_mask], A[val_mask]
    Ptr = P[train_mask] if pressure_dim > 0 else None
    pressure_norm = None
    if Ptr is not None:
        p_mean = float(Ptr.mean())
        p_std = float(max(Ptr.std(), 1e-3))
        Ptr = (Ptr - p_mean) / p_std
        pressure_norm = {"mean": p_mean, "std": p_std}

    pair_dl = None
    if (pressure_rank_weight > 0 and P is not None and pressure_norm
            and pair_ids is not None and branch is not None):
        pair_X, pair_A0, pair_A1, pair_P0, pair_P1 = [], [], [], [], []
        for pid in np.unique(pair_ids[train_mask]):
            rows = np.where((pair_ids == pid) & train_mask)[0]
            if len(rows) != 2:
                continue
            i0 = rows[branch[rows] == 0]
            i1 = rows[branch[rows] == 1]
            if len(i0) != 1 or len(i1) != 1:
                continue
            i0, i1 = int(i0[0]), int(i1[0])
            pair_X.append(X[i0])
            pair_A0.append(A[i0])
            pair_A1.append(A[i1])
            pair_P0.append((P[i0] - p_mean) / p_std)
            pair_P1.append((P[i1] - p_mean) / p_std)
        if pair_X:
            pair_ds = TensorDataset(
                torch.from_numpy(np.stack(pair_X)),
                torch.from_numpy(np.stack(pair_A0)),
                torch.from_numpy(np.stack(pair_A1)),
                torch.from_numpy(np.stack(pair_P0)),
                torch.from_numpy(np.stack(pair_P1)),
            )
            pair_dl = DataLoader(
                pair_ds, batch_size=batch_size, shuffle=True, drop_last=False
            )
            print(f"[ga_acp] pressure ranking pairs: {len(pair_X)}")

    mean = Xtr.reshape(-1, C).mean(axis=0)
    std = np.maximum(Xtr.reshape(-1, C).std(axis=0), 1e-3)
    Xtr_n = (Xtr - mean) / std
    Ytr_n = (Ytr - mean) / std
    Xva_n = (Xva - mean) / std
    Yva_n = (Yva - mean) / std

    # Actions mix binary TL switches and continuous CAV acceleration; normalize
    # per action dimension so the action encoder sees comparable scales.
    a_mean = Atr.reshape(-1, Atr.shape[-1]).mean(axis=0)
    a_std = np.maximum(Atr.reshape(-1, Atr.shape[-1]).std(axis=0), 1e-3)
    Atr_n = (Atr - a_mean) / a_std
    Ava_n = (Ava - a_mean) / a_std

    cfg = GAACPConfig(
        input_dim=C, past_len=L, horizon=H, n_tl=n_tl, c_per_tl=c_per_tl,
        n_actions=n_actions, d_model=d_model, n_heads=n_heads,
        num_layers=num_layers, dropout=dropout,
        use_graph=use_graph, use_action=use_action, residual=residual,
        pressure_dim=pressure_dim,
    )
    model = GAACP(cfg).to(device)
    if init_ckpt:
        payload = torch.load(
            init_ckpt, map_location=device, weights_only=False
        )
        missing, unexpected = model.load_state_dict(
            payload["state_dict"], strict=False
        )
        print(
            f"[ga_acp] warm-start {init_ckpt}: "
            f"missing={list(missing)} unexpected={list(unexpected)}"
        )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    tensors = [
        torch.from_numpy(Xtr_n), torch.from_numpy(Ytr_n),
        torch.from_numpy(Atr_n),
    ]
    if Ptr is not None:
        tensors.append(torch.from_numpy(Ptr))
    ds = TensorDataset(*tensors)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    best_val = None
    best_state = None
    best_metrics = None
    history = []
    reporter = None
    try:
        from RetroMend.utils.progress import ProgressReporter
        pred_name = Path(str(ckpt_path)).name
        reporter = ProgressReporter(
            name=f"train:{pred_name}", total=epochs, unit="epoch",
            kind="predict", key=pred_name,
        )
    except Exception:
        reporter = None
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        n_seen = 0
        for batch in dl:
            pb = None
            if len(batch) == 4:
                xb, yb, ab, pb = batch
            else:
                xb, yb, ab = batch
            xb = xb.to(device); yb = yb.to(device); ab = ab.to(device)
            out = model(xb, ab)
            loss = pinball_loss(out.quantiles, yb, cfg.quantiles)
            if pb is not None and pressure_weight > 0:
                pb = pb.to(device)
                pred_p = out.aux["pressure"]
                loss = loss + pressure_weight * ((pred_p - pb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)
        if pair_dl is not None:
            for xb, a0b, a1b, p0b, p1b in pair_dl:
                xb = xb.to(device)
                a0b = a0b.to(device); a1b = a1b.to(device)
                p0b = p0b.to(device); p1b = p1b.to(device)
                q0 = model(xb, a0b).aux["pressure"]
                q1 = model(xb, a1b).aux["pressure"]
                diff_act = p1b - p0b
                diff_pred = q1 - q0
                valid = diff_act.abs() > 0.05
                if not bool(valid.any()):
                    continue
                rank = F.softplus(
                    -torch.sign(diff_act[valid]) * diff_pred[valid]
                ).mean()
                mse = ((q0 - p0b) ** 2).mean() + ((q1 - p1b) ** 2).mean()
                loss = (pressure_weight * mse
                        + pressure_rank_weight * rank)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.item()) * xb.size(0)
                n_seen += xb.size(0)
        train_loss = total / max(1, n_seen)

        # validation in original scale
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xva), batch_size):
                xb = torch.from_numpy(Xva_n[i:i + batch_size]).to(device)
                ab = torch.from_numpy(Ava_n[i:i + batch_size]).to(device)
                preds.append(model(xb, ab).mean.cpu().numpy())
        pred = np.concatenate(preds, axis=0) if preds else np.zeros_like(Yva)
        pred = pred * std + mean
        last_hist = Xva[:, -1, :]
        m = _metrics(pred, Yva, last_hist, meta.get("C_per_agent"))
        val_mae = m["overall_mae"]
        history.append(dict(epoch=ep, train_loss=train_loss, val_mae=val_mae))
        print(f"[ga_acp] ep{ep:02d} loss={train_loss:.5f} val_mae={val_mae:.5f}")
        if reporter is not None:
            reporter.update(
                ep, epoch=ep, train_loss=train_loss, val_mae=val_mae,
            )
        if best_val is None or val_mae < best_val:
            best_val = val_mae
            best_metrics = m
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    if reporter is not None:
        reporter.finish()

    if best_state is not None:
        model.load_state_dict(best_state)

    # Recompute validation predictions with the selected best state, then fit
    # a residual shrinkage factor; alpha=0 falls back to persistence.
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xva), batch_size):
            xb = torch.from_numpy(Xva_n[i:i + batch_size]).to(device)
            ab = torch.from_numpy(Ava_n[i:i + batch_size]).to(device)
            preds.append(model(xb, ab).mean.cpu().numpy())
    pred_raw = np.concatenate(preds, axis=0) if preds else np.zeros_like(Yva)
    pred_raw = pred_raw * std + mean
    last_hist = Xva[:, -1, :]
    raw_metrics = _metrics(
        pred_raw, Yva, last_hist, meta.get("C_per_agent")
    )
    scale = None
    final_metrics = raw_metrics
    if residual and calibrate:
        scale = _calibrate_residual_scale(
            pred_raw, Yva, last_hist, C, meta.get("C_per_agent")
        )
        pred_cal = _apply_residual_scale(
            pred_raw, last_hist, scale, C, meta.get("C_per_agent")
        )
        final_metrics = _metrics(
            pred_cal, Yva, last_hist, meta.get("C_per_agent")
        )

    ckpt = {
        "config": asdict(cfg),
        "state_dict": model.state_dict(),
        "norm": {"mean": mean, "std": std},
        "action_norm": {"mean": a_mean, "std": a_std},
        "pressure_norm": pressure_norm,
        "meta": meta,
        "val_frac": val_frac,
        "residual_scale": scale,
        "val_metrics": final_metrics,
        "val_metrics_raw": raw_metrics,
        "history": history,
    }
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)
    print(f"[ga_acp] saved -> {ckpt_path}")
    return ckpt


def evaluate_ga_acp(
    data_path: str,
    ckpt_path: str,
    batch_size: int = 256,
    device: Optional[str] = None,
    split: str = "val",
    val_frac: Optional[float] = None,
) -> dict:
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    X, Y, A, meta = load_npz(data_path)
    N, L, C = X.shape
    H = Y.shape[1]
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = config_from_payload(payload)
    model = GAACP(cfg).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    mean = payload["norm"]["mean"]
    std = payload["norm"]["std"]
    if A is None:
        A = np.zeros((N, H, cfg.n_actions), dtype=np.float32)
    if val_frac is None:
        val_frac = float(payload.get("val_frac", 0.2))
    mask = _split_mask(N, split, val_frac, meta.get("episode_ids"))
    X, Y, A = X[mask], Y[mask], A[mask]
    if len(X) == 0:
        raise ValueError(f"split={split!r} selected no samples")
    N = len(X)
    a_norm = payload.get("action_norm")
    if a_norm is not None:
        A = (A - a_norm["mean"]) / a_norm["std"]
    Xn = (X - mean) / std
    preds = []
    qs = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            xb = torch.from_numpy(Xn[i:i + batch_size]).to(device)
            ab = torch.from_numpy(A[i:i + batch_size]).to(device)
            out = model(xb, ab)
            preds.append(out.mean.cpu().numpy())
            qs.append(out.quantiles.cpu().numpy())
    pred = np.concatenate(preds, axis=0) * std + mean
    quantiles = (np.concatenate(qs, axis=0)
                 * std[None, None, :, None]
                 + mean[None, None, :, None])
    base = X[:, -1, :]
    scale = payload.get("residual_scale")
    if scale is not None:
        pred = _apply_residual_scale(
            pred, base, np.asarray(scale, dtype=np.float32),
            C, meta.get("C_per_agent"),
        )
    m = _metrics(
        pred, Y, base, meta.get("C_per_agent"), quantiles=quantiles,
        quantile_levels=cfg.quantiles,
    )
    m["n"] = int(N)
    m["split"] = split
    return m


def save_metrics(metrics: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                          encoding="utf-8")
