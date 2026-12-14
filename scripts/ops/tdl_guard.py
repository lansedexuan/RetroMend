#!/usr/bin/env python3
"""Watchdog + telemetry for long TDL trainings (hard-freeze debugging).

Start it next to `train_full.py`; it samples system state every few seconds
and appends one JSON line per sample to a log file, fsyncing each line so the
last sample survives a hard reset / power loss.  If memory pressure becomes
critical it SIGTERMs the training (and its children) before the kernel starts
thrashing.

Only the Python standard library is used, so any python3 works.

Example::

    python scripts/ops/tdl_guard.py --pid 5271 --tag tdl_full_xxx \
        --log artifacts/tscdl/tdl_full_xxx.guard.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WATCH_KEYS = ("MemAvailable", "MemFree", "SwapFree", "Cached", "Dirty")


def read_boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def read_uptime_s() -> float:
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return -1.0


def read_meminfo_mb() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in WATCH_KEYS:
                    out[key] = int(rest.split()[0]) / 1024.0
    except OSError:
        pass
    return out


def read_psi() -> dict:
    result = {}
    for name in ("cpu", "memory", "io"):
        try:
            with open(f"/proc/pressure/{name}") as f:
                result[name] = {}
                for line in f:
                    parts = line.split()
                    d = {}
                    for part in parts[1:]:
                        k, _, v = part.partition("=")
                        d[k] = float(v)
                    result[name][parts[0]] = d
        except OSError:
            continue
    return result


class CpuSampler:
    def __init__(self) -> None:
        self.prev = self._read()

    @staticmethod
    def _read():
        try:
            with open("/proc/stat") as f:
                fields = f.readline().split()[1:]
            vals = [int(x) for x in fields]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return sum(vals), idle
        except (OSError, ValueError, IndexError):
            return None

    def sample(self):
        cur = self._read()
        prev, self.prev = self.prev, cur
        if cur is None or prev is None:
            return None
        dt = cur[0] - prev[0]
        if dt <= 0:
            return None
        return round(100.0 * (1.0 - (cur[1] - prev[1]) / dt), 1)


def read_freqs_mhz() -> dict:
    freqs = []
    for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            freqs.append(int(Path(path).read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    if not freqs:
        return {}
    return {
        "n": len(freqs),
        "min_mhz": round(min(freqs), 1),
        "avg_mhz": round(sum(freqs) / len(freqs), 1),
        "max_mhz": round(max(freqs), 1),
    }


def read_temps_c() -> dict:
    temps = {}
    for hw in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            name = Path(hw, "name").read_text().strip()
        except OSError:
            continue
        for path in glob.glob(f"{hw}/temp*_input"):
            label_path = path.replace("_input", "_label")
            try:
                value = int(Path(path).read_text().strip()) / 1000.0
            except (OSError, ValueError):
                continue
            try:
                label = Path(label_path).read_text().strip()
            except OSError:
                label = Path(path).stem
            temps[f"{name}:{label}"] = round(value, 1)
    return temps


def read_gpu() -> dict:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode != 0:
            return {}
        fields = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {
            "temp_c": float(fields[0]),
            "util_pct": float(fields[1]),
            "mem_used_mb": float(fields[2]),
        }
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


def _proc_stat_fields(path: str):
    try:
        with open(path) as f:
            data = f.read()
        # ppid is field 4 in /proc/<pid>/stat; skip the comm field which may
        # contain spaces/parentheses.
        rest = data.rsplit(")", 1)[1].split()
        return int(rest[1])
    except (OSError, ValueError, IndexError):
        return None


def descendants(pid: int):
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        p = int(entry)
        ppid = _proc_stat_fields(f"/proc/{p}/stat")
        if ppid is None:
            continue
        children.setdefault(ppid, []).append(p)
    result = []
    stack = [pid]
    while stack:
        cur = stack.pop()
        result.append(cur)
        stack.extend(children.get(cur, []))
    return result


def read_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def process_tree_stats(pid: int) -> dict:
    pids = descendants(pid)
    return {
        "n_procs": len(pids),
        "rss_mb": round(sum(read_rss_mb(p) for p in pids), 1),
    }


def sumo_stats() -> dict:
    count = 0
    rss = 0.0
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            comm = Path(f"/proc/{entry}/comm").read_text().strip()
        except OSError:
            continue
        if comm.startswith("sumo"):
            count += 1
            rss += read_rss_mb(int(entry))
    return {"n_procs": count, "rss_mb": round(rss, 1)}


def disk_free_gb(path: str) -> float:
    try:
        st = os.statvfs(path)
        return round(st.f_bavail * st.f_frsize / 1024.0 ** 3, 1)
    except OSError:
        return -1.0


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Guard:
    def __init__(self, args) -> None:
        self.args = args
        self.log_path = Path(args.log)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.train_log = Path(args.train_log) if args.train_log else None
        self.mem_streak = 0
        self.psi_streak = 0
        self.last_stall_warn = 0.0
        self.killed = False

    def emit(self, record: dict) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def kill_training(self, reason: str) -> None:
        self.killed = True
        pids = descendants(self.args.pid)
        self.emit({"event": "GUARD_KILL", "reason": reason, "ts": now_iso(),
                   "pids": pids})
        for sig, wait in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 0.0)):
            for p in pids:
                try:
                    os.kill(p, sig)
                except OSError:
                    pass
            if wait:
                time.sleep(wait)
        self.emit({"event": "GUARD_KILL_DONE", "reason": reason, "ts": now_iso()})

    def run(self) -> int:
        pid = self.args.pid
        header = {
            "event": "GUARD_START",
            "ts": now_iso(),
            "boot_id": read_boot_id(),
            "hostname": os.uname().nodename,
            "kernel": os.uname().release,
            "pid": pid,
            "cmdline": read_cmdline(pid),
            "interval_s": self.args.interval,
            "mem_min_mb": self.args.mem_min_mb,
            "kill_on_mem": self.args.kill_on_mem,
            "train_log": str(self.train_log) if self.train_log else None,
        }
        self.emit(header)

        cpu = CpuSampler()
        boot_id = read_boot_id()
        tick = 0
        while True:
            if not pid_alive(pid):
                self.emit({"event": "GUARD_EXIT", "ts": now_iso(),
                           "reason": "training pid gone", "boot_id": boot_id})
                return 0
            if read_boot_id() != boot_id:
                # The machine rebooted underneath us; nothing to do.
                return 0

            mem = read_meminfo_mb()
            psi = read_psi()
            gpu = read_gpu() if tick % max(self.args.gpu_every, 1) == 0 else {}
            record = {
                "ts": now_iso(),
                "t": round(time.time(), 3),
                "boot_id": boot_id,
                "uptime_s": round(read_uptime_s(), 1),
                "load1": round(os.getloadavg()[0], 2),
                "load5": round(os.getloadavg()[1], 2),
                "cpu_busy_pct": cpu.sample(),
                "mem_avail_mb": round(mem.get("MemAvailable", -1), 1),
                "swap_free_mb": round(mem.get("SwapFree", -1), 1),
                "freq": read_freqs_mhz(),
                "temps_c": read_temps_c(),
                "psi": psi,
                "train": process_tree_stats(pid),
                "sumo": sumo_stats(),
                "gpu": gpu,
                "disk_free_gb": disk_free_gb("."),
            }
            self.emit(record)

            # --- memory guard -------------------------------------------------
            mem_avail = mem.get("MemAvailable", 10 ** 9)
            if mem_avail < self.args.mem_min_mb:
                self.mem_streak += 1
            else:
                self.mem_streak = 0
            psi_full = 0.0
            try:
                psi_full = psi.get("memory", {}).get("full", {}).get("avg10", 0.0)
            except AttributeError:
                pass
            if psi_full > self.args.psi_full_max:
                self.psi_streak += 1
            else:
                self.psi_streak = 0
            if self.args.kill_on_mem and (
                self.mem_streak >= self.args.mem_streak
                or self.psi_streak >= self.args.psi_streak
            ) and not self.killed:
                self.kill_training(
                    f"mem_avail_mb={mem_avail:.0f} psi_mem_full_avg10={psi_full:.1f} "
                    f"(thresholds {self.args.mem_min_mb}MB/{self.args.psi_full_max})"
                )
                return 2

            # --- stall detection (warning only) -------------------------------
            if self.train_log and self.args.stall_sec > 0:
                try:
                    age = time.time() - self.train_log.stat().st_mtime
                except OSError:
                    age = 0.0
                if age > self.args.stall_sec and time.time() - self.last_stall_warn > self.args.stall_sec:
                    self.last_stall_warn = time.time()
                    self.emit({"event": "STALL_WARNING", "ts": now_iso(),
                               "train_log_age_s": round(age, 1)})

            tick += 1
            time.sleep(self.args.interval)


def read_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return " ".join(x.decode("utf-8", "replace") for x in raw if x)
    except OSError:
        return ""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True, help="training pid")
    parser.add_argument("--log", type=str, required=True, help="JSONL telemetry log")
    parser.add_argument("--train-log", type=str, default=None,
                        help="training stdout log, used for stall detection")
    parser.add_argument("--interval", type=float, default=5.0, help="sample period (s)")
    parser.add_argument("--gpu-every", type=int, default=3,
                        help="query nvidia-smi every N samples")
    parser.add_argument("--mem-min-mb", type=float, default=2048.0,
                        help="kill training if MemAvailable stays below this")
    parser.add_argument("--mem-streak", type=int, default=2)
    parser.add_argument("--psi-full-max", type=float, default=60.0,
                        help="kill training if memory PSI full avg10 exceeds this")
    parser.add_argument("--psi-streak", type=int, default=3)
    parser.add_argument("--kill-on-mem", dest="kill_on_mem", action="store_true",
                        default=True)
    parser.add_argument("--no-kill-on-mem", dest="kill_on_mem", action="store_false")
    parser.add_argument("--stall-sec", type=float, default=600.0)
    args = parser.parse_args()

    def _term(signum, _frame):
        try:
            Path(args.log).open("a").write(
                json.dumps({"event": "GUARD_TERM", "signal": signum,
                            "ts": now_iso()}) + "\n"
            )
        finally:
            sys.exit(0)

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    return Guard(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
