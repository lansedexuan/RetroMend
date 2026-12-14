"""Tests for the shared progress reporter and terminal viewer."""
import json
from importlib.machinery import SourceFileLoader
from pathlib import Path

from RetroMend.utils.progress import ProgressReporter

ROOT = Path(__file__).resolve().parents[1]
viewer = SourceFileLoader(
    "cotvts_progress_viewer", str(ROOT / "scripts" / "ops" / "progress.py")
).load_module()


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("COTVTS_PROGRESS_DIR", str(tmp_path))
    monkeypatch.setenv("COTVTS_PROGRESS", "1")


def test_reporter_writes_and_finishes(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    rep = ProgressReporter(
        name="unit test", total=10, unit="iter", kind="rl", key="test",
    )
    rep.update(3, episode_reward_mean=-12.5)
    rep.finish("running")  # force a write without marking completion
    data = json.loads(rep.path.read_text(encoding="utf-8"))
    assert data["name"] == "unit test"
    assert data["done"] == 3 and data["total"] == 10
    assert data["status"] == "running"
    assert data["metrics"]["episode_reward_mean"] == -12.5

    rep.finish()
    data = json.loads(rep.path.read_text(encoding="utf-8"))
    assert data["status"] == "finished"
    assert data["done"] == 10


def test_viewer_collect_and_render(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    rep = ProgressReporter(
        name="collect:demo", total=4, unit="episode", kind="collect",
        key="demo",
    )
    rep.update(2, episode=2)
    rep.finish("running")

    entries = viewer.collect(stale_s=300)
    assert any(e["name"] == "collect:demo" for e in entries)
    text = viewer.render(entries)
    assert "collect:demo" in text
    assert "2/4" in text
    assert "50.0%" in text
