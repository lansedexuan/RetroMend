"""Lightweight progress files shared by every long-running experiment.

Each reporter writes one atomic JSON file under ``artifacts/progress/``:
``{kind}:{key}.json``.  ``scripts/ops/progress.py`` reads those files (plus
``artifacts/runs/*/train.log`` as a fallback for older RL runs) and renders a
live terminal progress bar.

Environment variables:
  COTVTS_PROGRESS=0       disable writing (useful for tests/CI)
  COTVTS_PROGRESS_DIR=... override the output directory
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = ROOT / "artifacts" / "progress"
_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def progress_dir() -> Path:
    return Path(os.getenv("COTVTS_PROGRESS_DIR") or DEFAULT_DIR)


def _safe(text: str) -> str:
    return _SAFE_RE.sub("_", str(text)).strip("_")[:120] or "run"


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts))


class ProgressReporter:
    """Write ``done/total`` and metrics for one experiment.

    ``update`` is throttled so per-step calls are cheap; ``finish`` always
    writes.  All writes are atomic so the viewer never reads a partial file.
    """

    def __init__(
        self,
        name: str,
        total: int,
        unit: str = "it",
        kind: str = "run",
        key: Optional[str] = None,
        metrics: Optional[dict] = None,
    ) -> None:
        self.name = str(name)
        self.total = max(0, int(total or 0))
        self.unit = str(unit)
        self.kind = str(kind)
        self.key = _safe(key or f"{self.kind}_{os.getpid()}")
        self.started = time.time()
        self.updated = self.started
        self.done = 0
        self.status = "running"
        self.metrics = dict(metrics or {})
        self.path = progress_dir() / f"{_safe(self.kind)}_{self.key}.json"
        self._last_write = 0.0
        if os.getenv("COTVTS_PROGRESS") == "0":
            self._enabled = False
        elif (os.getenv("COTVTS_PROGRESS") is None
              and os.getenv("PYTEST_CURRENT_TEST")):
            # Unit tests train tiny models; don't pollute the live viewer.
            self._enabled = False
        else:
            self._enabled = True
        if self._enabled:
            self._write()

    def update(self, done: Optional[int] = None, **metrics) -> None:
        if done is not None:
            try:
                self.done = max(0, int(done))
            except Exception:
                pass
        if metrics:
            self.metrics.update(metrics)
        now = time.time()
        if self._enabled and (now - self._last_write >= 1.0):
            self._write(now)

    def finish(self, status: str = "finished", **metrics) -> None:
        self.status = str(status)
        if metrics:
            self.metrics.update(metrics)
        if self.status == "finished" and self.total > 0:
            self.done = self.total
        if self._enabled:
            self._write(time.time(), force=True)

    def fail(self, **metrics) -> None:
        self.finish("failed", **metrics)

    def _write(self, now: Optional[float] = None, force: bool = False) -> None:
        now = time.time() if now is None else now
        if not force and now - self._last_write < 1.0:
            return
        self._last_write = now
        self.updated = now
        payload = {
            "name": self.name,
            "kind": self.kind,
            "done": int(self.done),
            "total": int(self.total),
            "unit": self.unit,
            "status": self.status,
            "started_at": _iso(self.started),
            "updated_at": _iso(now),
            "started_ts": self.started,
            "updated_ts": now,
            "elapsed_s": max(0.0, now - self.started),
            "pid": os.getpid(),
            "metrics": self.metrics,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
        except Exception:
            # Progress reporting must never break an experiment.
            pass
