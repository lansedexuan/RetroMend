#!/usr/bin/env python
"""Safe, human-confirmed cleanup of old training artifacts.

Default command is read-only ``scan``.  Real deletion is intentionally
two-phase and interactive:

  scan   -> JSON manifest + console table (no changes)
  apply  -> move manifest entries into .trash/cleanup_<token>/ (TTY only)
  purge  -> delete one quarantine directory after a grace period (TTY only)

Claude must only run ``scan``/``list``.  See docs/16_STORAGE_CLEANUP.md.

Safety properties:
  * no auto/yes/quiet bypass for apply/purge;
  * manifest hash + typed confirmation phrase;
  * re-stat every candidate before moving;
  * protected dirs, registry/config references, latest N, min age floor,
    symlinks/hardlinks, cross-device moves, and active training processes
    are all refused;
  * quarantine never deletes immediately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
TRASH = ROOT / ".trash"
AUDIT_DIR = ROOT / "artifacts" / "cleanup"
AUDIT_LOG = AUDIT_DIR / "cleanup.log.jsonl"

DEFAULT_KEEP_NEWEST = 10
DEFAULT_MIN_AGE_DAYS = 30
MIN_AGE_FLOOR_DAYS = 7
DEFAULT_MIN_SIZE_MB = 100
DEFAULT_GRACE_DAYS = 7
MIN_GRACE_DAYS = 3

PROTECTED_DIRS = [
    ROOT / p for p in (
        "src", "configs", "docs", "results", "experiments", "manifests",
        "data", "scenarios", "tests", "checkpoints", ".git",
    )
]

ACTIVE_PATTERNS = (
    "train_ppo1.py", "run_experiment.py", "evaluate.py", "evaluate_run.py",
    "collect_dataset.py", "collect_counterfactual.py", "train_ga_acp.py",
    "sumo ",
)


def _now() -> float:
    return time.time()


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def _last_used(st: os.stat_result) -> float:
    # Age is based on mtime (last content write).  atime is routinely
    # refreshed by indexers/backups and made every old run look "new".
    return float(st.st_mtime)


def _dir_stats(path: Path) -> tuple[float, int, float]:
    """Return (size_bytes, file_count, max_last_used) without following links."""
    size = 0
    count = 0
    newest = _last_used(path.lstat())
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = [d for d in dirnames
                       if not Path(dirpath, d).is_symlink()]
        for name in filenames:
            p = Path(dirpath, name)
            try:
                st = p.lstat()
            except OSError:
                continue
            if p.is_symlink():
                continue
            size += int(st.st_size)
            count += 1
            newest = max(newest, _last_used(st))
    return float(size), count, newest


def _active_processes() -> list[str]:
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "args"], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return []
    hits = []
    for line in out.splitlines():
        low = line.lower()
        if "storage_cleanup.py" in low or "ps -eo args" in low:
            continue
        if any(pat.lower() in low for pat in ACTIVE_PATTERNS):
            hits.append(line.strip())
    return hits


def _git_tracked() -> list[str]:
    try:
        out = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def _walk_refs(obj, out: list[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _walk_refs(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _walk_refs(v, out)
    elif isinstance(obj, str):
        s = obj.strip()
        if "/" in s and not s.startswith(("http://", "https://")):
            out.append(s)


def _protected_refs() -> list[Path]:
    refs: list[Path] = []
    registry = ROOT / "experiments" / "registry.yaml"
    if registry.exists():
        try:
            _walk_refs(yaml.safe_load(registry.read_text(encoding="utf-8")),
                       refs)
        except Exception:
            pass
    for cfg in sorted((ROOT / "configs" / "experiments").glob("*.yaml")):
        try:
            data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
            for item in (data.get("env_vars") or {}).values():
                if isinstance(item, str) and item.endswith((".pt", ".pth")):
                    refs.append(item)
        except Exception:
            continue
    out = []
    for s in refs:
        p = Path(s)
        if not p.is_absolute():
            p = ROOT / p
        try:
            out.append(p.resolve())
        except OSError:
            out.append(p)
    return out


def _protected(path: Path, refs: list[Path],
               tracked: list[str]) -> Optional[str]:
    try:
        real = path.resolve()
    except OSError:
        return "resolve-failed"
    for p in PROTECTED_DIRS:
        if real == p or p in real.parents:
            return f"protected-dir:{p}"
    for ref in refs:
        if real == ref or ref in real.parents or real in ref.parents:
            return f"referenced:{ref}"
    try:
        rel = real.relative_to(ROOT).as_posix()
    except ValueError:
        rel = ""
    if rel:
        prefix = rel + "/"
        if any(t == rel or t.startswith(prefix) for t in tracked):
            return "git-tracked"
    if path.is_symlink():
        return "symlink"
    if path.is_file():
        try:
            if path.stat().st_nlink > 1:
                return "hardlink"
        except OSError:
            return "stat-failed"
    return None


def _unit_last_used(path: Path, is_dir: bool) -> float:
    if not is_dir:
        return _last_used(path.lstat())
    return _dir_stats(path)[2]


def _roots() -> list[tuple[str, Path]]:
    # HARD SCOPE (user 2026-12-08): only expired SUMO-training products.
    # Everything else (artifacts/runs, checkpoints, results, data, docs, ...)
    # is out of scope and must never enter a cleanup manifest.
    return [
        ("ray_results", Path.home() / "ray_results"),
        ("output", ROOT / "output"),
    ]


def _scenario_allowed(name: str) -> bool:
    """Only CoTV SUMO scenario outputs; never arbitrary files."""
    low = name.lower()
    return low.startswith("cotv") or "dub_cotv" in low


def _ray_group_allowed(name: str) -> bool:
    """Only CoTV-related Ray experiment groups/dirs."""
    return "cotv" in name.lower()


def _path_in_scope(path: Path, label: str) -> bool:
    root = dict(_roots()).get(label)
    if root is None:
        return False
    try:
        rel = path.relative_to(root)
    except ValueError:
        return False
    if not rel.parts:
        return False
    if label == "output":
        return _scenario_allowed(rel.parts[0])
    if label == "ray_results":
        return (
            _ray_group_allowed(rel.parts[0])
            and _ray_group_allowed(path.name)
        )
    return False


def _collect_candidates(min_age_days: int, keep_newest: int,
                        min_size_mb: int) -> tuple[list[dict], list[dict]]:
    cutoff = _now() - min_age_days * 86400.0
    min_size = min_size_mb * 1024 * 1024
    refs = _protected_refs()
    tracked = _git_tracked()
    candidates: list[dict] = []
    excluded: list[dict] = []

    def consider(path: Path, label: str, keep: bool) -> None:
        try:
            if path.is_symlink():
                excluded.append({"path": str(path), "reason": "symlink"})
                return
            is_dir = path.is_dir()
            last = _unit_last_used(path, is_dir)
            if keep:
                excluded.append({"path": str(path),
                                 "reason": "keep-newest"})
                return
            if last >= cutoff:
                excluded.append({"path": str(path), "reason": "too-new"})
                return
            protected = _protected(path, refs, tracked)
            if protected:
                excluded.append({"path": str(path), "reason": protected})
                return
            if is_dir:
                size, count, _ = _dir_stats(path)
            else:
                st = path.lstat()
                size, count = int(st.st_size), 1
            if size < min_size:
                excluded.append({"path": str(path),
                                 "reason": "below-min-size"})
                return
            candidates.append({
                "path": str(path),
                "root": label,
                "kind": "dir" if is_dir else "file",
                "size": int(size),
                "files": int(count),
                "last_used": last,
                "age_days": round((_now() - last) / 86400.0, 2),
            })
        except OSError as exc:
            excluded.append({"path": str(path),
                             "reason": f"stat-failed:{exc}"})

    for label, root in _roots():
        if not root.exists() or not root.is_dir():
            continue
        if root.is_symlink():
            excluded.append({"root": str(root), "reason": "root-symlink"})
            continue
        if label == "ray_results":
            # Candidate granularity is one experiment dir (PPO_...), not the
            # top-level experiment group, which mixes old and current runs.
            try:
                groups = list(root.iterdir())
            except OSError as exc:
                excluded.append({"root": str(root),
                                 "reason": f"list-failed:{exc}"})
                continue
            for group in groups:
                if not group.is_dir() or group.is_symlink():
                    continue
                if not _ray_group_allowed(group.name):
                    continue
                try:
                    subs = sorted(
                        group.iterdir(),
                        key=lambda p: _unit_last_used(p, p.is_dir()),
                        reverse=True,
                    )
                except OSError as exc:
                    excluded.append({"root": str(group),
                                     "reason": f"list-failed:{exc}"})
                    continue
                for i, path in enumerate(subs):
                    if not _ray_group_allowed(path.name):
                        continue
                    consider(path, label, i < keep_newest)
        elif label == "output":
            # Per-episode outputs are small; evaluate files individually and
            # keep the newest N files per scenario.
            try:
                scenarios = list(root.iterdir())
            except OSError as exc:
                excluded.append({"root": str(root),
                                 "reason": f"list-failed:{exc}"})
                continue
            for scen in scenarios:
                if not scen.is_dir() or scen.is_symlink():
                    continue
                if not _scenario_allowed(scen.name):
                    continue
                try:
                    files = [p for p in scen.rglob("*") if p.is_file()]
                except OSError as exc:
                    excluded.append({"root": str(scen),
                                     "reason": f"list-failed:{exc}"})
                    continue
                files.sort(key=lambda p: _unit_last_used(p, False),
                           reverse=True)
                for i, path in enumerate(files):
                    consider(path, label, i < keep_newest)
        else:
            try:
                entries = sorted(root.iterdir(),
                                 key=lambda p: _unit_last_used(p, p.is_dir()),
                                 reverse=True)
            except OSError as exc:
                excluded.append({"root": str(root),
                                 "reason": f"list-failed:{exc}"})
                continue
            for i, path in enumerate(entries):
                consider(path, label, i < keep_newest)
    return candidates, excluded


def _manifest_token(manifest: dict) -> str:
    base = {
        "settings": manifest.get("settings"),
        "candidates": sorted(
            (c["path"], c["size"], int(c["last_used"]))
            for c in manifest.get("candidates", [])
        ),
    }
    blob = json.dumps(base, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _save_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "candidates" not in data:
        raise ValueError("invalid manifest")
    expected = _manifest_token(data)
    if data.get("token") != expected:
        raise ValueError("manifest token mismatch")
    return data


def _audit(event: str, payload: dict) -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "event": event, **payload}
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cmd_scan(args) -> int:
    if args.min_age_days < MIN_AGE_FLOOR_DAYS:
        print(f"refuse: --min-age-days must be >= {MIN_AGE_FLOOR_DAYS}")
        return 2
    candidates, excluded = _collect_candidates(
        args.min_age_days, args.keep_newest, args.min_size_mb
    )
    total = sum(c["size"] for c in candidates)
    token = _manifest_token({"settings": {
        "min_age_days": args.min_age_days,
        "keep_newest": args.keep_newest,
        "min_size_mb": args.min_size_mb,
    }, "candidates": candidates})
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "min_age_days": args.min_age_days,
            "keep_newest": args.keep_newest,
            "min_size_mb": args.min_size_mb,
        },
        "candidates": candidates,
        "excluded": excluded,
        "total_size": total,
        "token": token,
    }
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = AUDIT_DIR / f"scan_{ts}.json"
    _save_manifest(manifest, out)
    print(f"manifest: {out}")
    print(f"token   : {token[:12]}")
    print(f"candidates: {len(candidates)}  reclaimable: {_human(total)}")
    print(f"{'SIZE':>10s} {'AGE_D':>7s} {'KIND':>5s} PATH")
    for c in sorted(candidates, key=lambda x: x["size"], reverse=True)[:60]:
        print(f"{_human(c['size']):>10s} {c['age_days']:7.1f} "
              f"{c['kind']:>5s} {c['path']}")
    reasons = {}
    for e in excluded:
        reasons[e["reason"].split(":")[0]] = reasons.get(
            e["reason"].split(":")[0], 0) + 1
    print("excluded:", dict(sorted(reasons.items())))
    active = _active_processes()
    if active:
        print(f"WARNING: {len(active)} active training/eval process(es); "
              f"apply will refuse until they finish.")
    return 0


def _verify_manifest_for_apply(manifest: dict) -> list[dict]:
    settings = manifest["settings"]
    min_age = int(settings["min_age_days"])
    if min_age < MIN_AGE_FLOOR_DAYS:
        raise ValueError("manifest min_age_days below floor")
    refs = _protected_refs()
    tracked = _git_tracked()
    checked = []
    for c in manifest["candidates"]:
        path = Path(c["path"])
        if not path.exists():
            raise ValueError(f"candidate disappeared: {path}")
        if path.is_symlink():
            raise ValueError(f"candidate is a symlink: {path}")
        if not _path_in_scope(path, c["root"]):
            raise ValueError(f"candidate outside CoTV SUMO scope: {path}")
        last = _unit_last_used(path, path.is_dir())
        if int(c["last_used"]) != int(last):
            raise ValueError(f"mtime/atime changed: {path}")
        if (_now() - last) < min_age * 86400.0:
            raise ValueError(f"candidate no longer old enough: {path}")
        reason = _protected(path, refs, tracked)
        if reason:
            raise ValueError(f"candidate became protected ({reason}): {path}")
        if path.is_dir():
            size, _, _ = _dir_stats(path)
        else:
            size = int(path.lstat().st_size)
        if size != int(c["size"]):
            raise ValueError(f"size changed: {path}")
        checked.append(c)
    return checked


def cmd_apply(args) -> int:
    if not sys.stdin.isatty():
        print("refuse: apply must run interactively in a terminal (TTY).")
        return 2
    manifest_path = Path(args.manifest).resolve()
    manifest = _load_manifest(manifest_path)
    active = _active_processes()
    if active:
        print("refuse: active training/eval/SUMO process detected:")
        for line in active[:5]:
            print("  ", line)
        return 2
    checked = _verify_manifest_for_apply(manifest)
    total = sum(c["size"] for c in checked)
    token = manifest["token"]
    expected = f"MOVE {token[:12]} {len(checked)} {_human(total)}"
    print(f"About to MOVE {len(checked)} item(s), {_human(total)}, into quarantine.")
    print(f"Type exactly: {expected}")
    got = input("> ").strip()
    if got != expected:
        print("aborted: confirmation phrase mismatch.")
        return 2

    # All checks are done before the first move.
    for c in checked:
        root_map = dict(_roots())
        root = root_map[c["root"]]
        if os.stat(root).st_dev != os.stat(TRASH.parent).st_dev:
            print(f"refuse: cross-device move for {root}")
            return 2
    qdir = TRASH / f"cleanup_{token[:12]}"
    if qdir.exists():
        print(f"refuse: quarantine already exists: {qdir}")
        return 2
    qdir.mkdir(parents=True)
    moved = []
    for c in checked:
        src = Path(c["path"])
        root = dict(_roots())[c["root"]]
        try:
            rel = src.relative_to(root)
        except ValueError:
            print(f"refuse: path escaped root: {src}")
            return 2
        dst = qdir / c["root"] / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            print(f"refuse: destination exists: {dst}")
            return 2
        shutil.move(str(src), str(dst))
        moved.append({**c, "quarantine": str(dst)})
        print(f"moved: {src} -> {dst}")
    _save_manifest({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "token": token,
        "items": moved,
    }, qdir / "MANIFEST.json")
    _audit("apply", {"token": token, "manifest": str(manifest_path),
                     "items": moved})
    print(f"done: {len(moved)} item(s) quarantined at {qdir}")
    print("Space is NOT freed until purge after the grace period.")
    return 0


def cmd_purge(args) -> int:
    if not sys.stdin.isatty():
        print("refuse: purge must run interactively in a terminal (TTY).")
        return 2
    qdir = Path(args.quarantine).resolve()
    try:
        qdir.relative_to(TRASH)
    except ValueError:
        print(f"refuse: not under {TRASH}: {qdir}")
        return 2
    if not qdir.is_dir() or not qdir.name.startswith("cleanup_"):
        print("refuse: not a cleanup quarantine directory.")
        return 2
    age_days = (_now() - qdir.stat().st_mtime) / 86400.0
    if age_days < args.grace_days:
        print(f"refuse: quarantine age {age_days:.1f}d < grace "
              f"{args.grace_days}d")
        return 2
    manifest_path = qdir / "MANIFEST.json"
    if not manifest_path.exists():
        print("refuse: missing MANIFEST.json")
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    total = sum(int(i.get("size", 0)) for i in items)
    token = str(manifest.get("token", ""))[:12]
    expected = f"PURGE {token} {len(items)} {_human(total)}"
    print(f"About to DELETE quarantine {qdir} ({_human(total)}).")
    print(f"Type exactly: {expected}")
    got = input("> ").strip()
    if got != expected:
        print("aborted: confirmation phrase mismatch.")
        return 2
    shutil.rmtree(qdir)
    _audit("purge", {"quarantine": str(qdir), "token": token,
                     "items": items})
    print(f"purged: {qdir}")
    return 0


def cmd_list(args) -> int:
    if not TRASH.exists():
        print("no quarantine directories")
        return 0
    for d in sorted(TRASH.glob("cleanup_*")):
        if not d.is_dir():
            continue
        size, _, _ = _dir_stats(d)
        age = (_now() - d.stat().st_mtime) / 86400.0
        print(f"{d}  {_human(size)}  age={age:.1f}d")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sc = sub.add_parser("scan", help="read-only: list candidates")
    sc.add_argument("--min-age-days", type=int, default=DEFAULT_MIN_AGE_DAYS)
    sc.add_argument("--keep-newest", type=int, default=DEFAULT_KEEP_NEWEST)
    sc.add_argument("--min-size-mb", type=int, default=DEFAULT_MIN_SIZE_MB)
    sc.set_defaults(func=cmd_scan)

    ap = sub.add_parser("apply", help="TTY only: quarantine a manifest")
    ap.add_argument("--manifest", required=True)
    ap.set_defaults(func=cmd_apply)

    pu = sub.add_parser("purge", help="TTY only: delete one quarantine")
    pu.add_argument("--quarantine", required=True)
    pu.add_argument("--grace-days", type=int, default=DEFAULT_GRACE_DAYS)
    pu.set_defaults(func=cmd_purge)

    ls = sub.add_parser("list", help="list quarantine directories")
    ls.set_defaults(func=cmd_list)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
