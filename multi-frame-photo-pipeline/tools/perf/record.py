#!/usr/bin/env python3
"""Record performance metrics for a pipeline-stage invocation.

Two usage modes:

(1) Library — preferred. ``StageTracker`` is used from within
    ``tools/pipeline/run_set.py`` to wrap each stage's subprocess calls
    in-process. Captures wall time, peak RSS, peak GPU memory, file I/O
    bytes, and writes one JSONL line to ``data/perf_log.jsonl``.

(2) CLI wrapper — exec another command, record its perf around the exec.
    Useful for one-off measurements and for stages invoked outside the
    orchestrator.

Schema (one JSONL line per stage):

    {
      "timestamp": "2026-05-22T17:04:01Z",
      "piece": "muller-octopus-v1",
      "set":   "2026-05-22-shoot-1",
      "stage": "05_base_composite",
      "frame_count":  null,         # set by stage where known
      "refined_kept": null,
      "duration_sec": 412.3,
      "peak_rss_mb":  4821,
      "peak_gpu_mb":  3104,
      "io_read_mb":   1240,
      "io_write_mb":  860,
      "status": "complete"
    }
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PERF_LOG = REPO_ROOT / "data" / "perf_log.jsonl"
DEFAULT_POLL_INTERVAL = 0.5


# ---------- probes ----------


def _try_import_psutil():
    try:
        import psutil  # type: ignore
        return psutil
    except Exception:  # noqa: BLE001
        return None


def _try_import_torch():
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            return torch
    except Exception:  # noqa: BLE001
        pass
    return None


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------- in-process tracker ----------


class StageTracker:
    """Track this Python process plus children for the stage duration.

    Use as: ``t = StageTracker(stage, piece, set_id); t.start(); ...; t.stop()``.
    On stop, appends one JSONL line to ``data/perf_log.jsonl``.

    Best-effort: missing psutil/torch -> fields are None. The tracker spawns
    a daemon poller thread that samples RSS at ``poll_interval`` seconds.
    """

    def __init__(
        self,
        stage: str,
        piece: str,
        set_id: str,
        frame_count: int | None = None,
        refined_kept: int | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        log_path: Path = PERF_LOG,
    ):
        self.stage = stage
        self.piece = piece
        self.set_id = set_id
        self.frame_count = frame_count
        self.refined_kept = refined_kept
        self.poll_interval = poll_interval
        self.log_path = log_path

        self._psutil = _try_import_psutil()
        self._torch = _try_import_torch()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_rss = 0
        self._start_time: float | None = None
        self._start_io: tuple[int, int] | None = None  # (read_bytes, write_bytes)

    def _proc(self):
        if not self._psutil:
            return None
        try:
            return self._psutil.Process(os.getpid())
        except Exception:  # noqa: BLE001
            return None

    def _poll_loop(self) -> None:
        ps = self._psutil
        p = self._proc()
        if not (ps and p):
            return
        while not self._stop.wait(self.poll_interval):
            try:
                children = p.children(recursive=True)
                rss = p.memory_info().rss
                for c in children:
                    try:
                        rss += c.memory_info().rss
                    except (ps.NoSuchProcess, ps.AccessDenied):
                        pass
                if rss > self._peak_rss:
                    self._peak_rss = rss
            except Exception:  # noqa: BLE001
                pass

    def _io_counters_total(self) -> tuple[int, int] | None:
        ps = self._psutil
        p = self._proc()
        if not (ps and p):
            return None
        try:
            io = p.io_counters()
            r, w = io.read_bytes, io.write_bytes
            for c in p.children(recursive=True):
                try:
                    cio = c.io_counters()
                    r += cio.read_bytes
                    w += cio.write_bytes
                except (ps.NoSuchProcess, ps.AccessDenied):
                    pass
            return r, w
        except Exception:  # noqa: BLE001
            return None

    def start(self) -> None:
        self._start_time = time.monotonic()
        self._start_io = self._io_counters_total()
        if self._torch is not None:
            try:
                self._torch.cuda.reset_peak_memory_stats()
            except Exception:  # noqa: BLE001
                pass
        self._stop.clear()
        if self._psutil is not None:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()

    def stop(self, status: str = "complete") -> dict:
        end = time.monotonic()
        duration = round(end - (self._start_time or end), 3)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        peak_gpu_mb = None
        if self._torch is not None:
            try:
                peak_gpu_mb = round(
                    self._torch.cuda.max_memory_allocated() / (1024 * 1024), 1
                )
            except Exception:  # noqa: BLE001
                pass

        io_read_mb = io_write_mb = None
        end_io = self._io_counters_total()
        if self._start_io is not None and end_io is not None:
            io_read_mb = round((end_io[0] - self._start_io[0]) / (1024 * 1024), 1)
            io_write_mb = round((end_io[1] - self._start_io[1]) / (1024 * 1024), 1)

        peak_rss_mb = round(self._peak_rss / (1024 * 1024), 1) if self._peak_rss else None

        record = {
            "timestamp": _utc_now(),
            "piece": self.piece,
            "set": self.set_id,
            "stage": self.stage,
            "frame_count": self.frame_count,
            "refined_kept": self.refined_kept,
            "duration_sec": duration,
            "peak_rss_mb": peak_rss_mb,
            "peak_gpu_mb": peak_gpu_mb,
            "io_read_mb": io_read_mb,
            "io_write_mb": io_write_mb,
            "status": status,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        return record


# ---------- CLI wrapper ----------


def _wrap(args) -> int:
    """Spawn the given command, track its resource usage, log a record."""
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        print("ERR: no command provided after --", file=sys.stderr)
        return 2

    psutil = _try_import_psutil()
    torch = _try_import_torch()
    start = time.monotonic()
    peak_rss = 0
    io_start: tuple[int, int] | None = None

    proc = subprocess.Popen(args.command)
    if psutil is not None:
        try:
            p = psutil.Process(proc.pid)
            try:
                io_start_obj = p.io_counters()
                io_start = (io_start_obj.read_bytes, io_start_obj.write_bytes)
            except Exception:  # noqa: BLE001
                io_start = None

            def poll():
                nonlocal peak_rss
                while proc.poll() is None:
                    try:
                        rss = p.memory_info().rss
                        for c in p.children(recursive=True):
                            try:
                                rss += c.memory_info().rss
                            except Exception:  # noqa: BLE001
                                pass
                        if rss > peak_rss:
                            peak_rss = rss
                    except Exception:  # noqa: BLE001
                        return
                    time.sleep(DEFAULT_POLL_INTERVAL)

            t = threading.Thread(target=poll, daemon=True)
            t.start()
        except Exception:  # noqa: BLE001
            p = None
    rc = proc.wait()
    duration = round(time.monotonic() - start, 3)

    io_read_mb = io_write_mb = None
    if psutil is not None and io_start is not None:
        try:
            # After process exit io_counters fails — read from psutil's last
            # cached value or fall back to None.
            pass
        except Exception:  # noqa: BLE001
            pass

    peak_gpu_mb = None
    if torch is not None:
        try:
            peak_gpu_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        except Exception:  # noqa: BLE001
            pass

    record = {
        "timestamp": _utc_now(),
        "piece": args.piece,
        "set": args.set_id,
        "stage": args.stage,
        "frame_count": args.frame_count,
        "refined_kept": args.refined_kept,
        "duration_sec": duration,
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 1) if peak_rss else None,
        "peak_gpu_mb": peak_gpu_mb,
        "io_read_mb": io_read_mb,
        "io_write_mb": io_write_mb,
        "status": "complete" if rc == 0 else "failed",
    }
    log_path = Path(args.log or PERF_LOG)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record perf metrics for a stage invocation")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--piece", required=True)
    ap.add_argument("--set", dest="set_id", required=True)
    ap.add_argument("--frame-count", type=int, default=None)
    ap.add_argument("--refined-kept", type=int, default=None)
    ap.add_argument("--log", help="Override path for perf_log.jsonl")
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="Command to wrap; prefix with -- to separate flags")
    args = ap.parse_args(argv)
    return _wrap(args)


if __name__ == "__main__":
    sys.exit(main())
