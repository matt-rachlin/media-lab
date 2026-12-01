#!/usr/bin/env python3
"""Run the demo set + write fresh data/perf_baselines.json.

Interactive: shows the proposed baselines before overwriting. Pass
``--yes`` to skip the prompt (suitable for batch).

The demo set is ``pieces/_demo/muller-laid-back-doll-mini``, the same set
used by the smoke test. After the run completes, the script aggregates the
just-recorded perf_log entries and writes ``data/perf_baselines.json``.

CLI:
    python -m tools.perf.calibrate
    python -m tools.perf.calibrate --yes
    python -m tools.perf.calibrate --set pieces/some-other/demo
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PERF_LOG = REPO_ROOT / "data" / "perf_log.jsonl"
BASELINES = REPO_ROOT / "data" / "perf_baselines.json"
DEFAULT_DEMO = REPO_ROOT / "pieces" / "_demo" / "muller-laid-back-doll-mini"


def run_pipeline(set_dir: Path) -> int:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "pipeline" / "run_set.py"),
        str(set_dir),
        "--force",
    ]
    print(f"$ {' '.join(cmd)}")
    return subprocess.call(cmd)


def collect_recent(log_path: Path, since_epoch: float) -> list[dict]:
    if not log_path.is_file():
        return []
    out: list[dict] = []
    for line in log_path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = r.get("timestamp", "")
        try:
            t = time.mktime(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ"))
        except (ValueError, TypeError):
            continue
        if t >= since_epoch:
            out.append(r)
    return out


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    import math
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def build_baselines(records: list[dict]) -> dict:
    by_stage: dict[str, list[float]] = {}
    by_rss: dict[str, list[float]] = {}
    by_gpu: dict[str, list[float]] = {}
    for r in records:
        if r.get("status") != "complete":
            continue
        stage = r.get("stage")
        if not stage:
            continue
        if r.get("duration_sec") is not None:
            by_stage.setdefault(stage, []).append(r["duration_sec"])
        if r.get("peak_rss_mb") is not None:
            by_rss.setdefault(stage, []).append(r["peak_rss_mb"])
        if r.get("peak_gpu_mb") is not None:
            by_gpu.setdefault(stage, []).append(r["peak_gpu_mb"])
    stages = {}
    for stage, durs in sorted(by_stage.items()):
        stages[stage] = {
            "n": len(durs),
            "p50_sec": round(percentile(durs, 50) or 0, 2),
            "p90_sec": round(percentile(durs, 90) or 0, 2),
            "p99_sec": round(percentile(durs, 99) or 0, 2),
            "rss_p90_mb": round(percentile(by_rss.get(stage, []), 90) or 0, 1) or None,
            "gpu_p90_mb": round(percentile(by_gpu.get(stage, []), 90) or 0, 1) or None,
        }
    return {
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": stages,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate perf baselines from a demo run")
    ap.add_argument("--set", dest="set_dir", default=str(DEFAULT_DEMO))
    ap.add_argument("--yes", action="store_true", help="Skip confirmation")
    ap.add_argument("--no-run", action="store_true",
                    help="Skip the pipeline run; just aggregate the existing log")
    args = ap.parse_args(argv)

    set_dir = Path(args.set_dir).expanduser().resolve()
    if not args.no_run and not set_dir.is_dir():
        print(f"set dir not found: {set_dir}", file=sys.stderr)
        return 2

    since = time.time()
    if not args.no_run:
        rc = run_pipeline(set_dir)
        if rc != 0:
            print(f"pipeline run exited {rc}; aborting calibration", file=sys.stderr)
            return rc
    else:
        # Use everything in the log when --no-run.
        since = 0.0

    records = collect_recent(PERF_LOG, since)
    if not records:
        print("no records found in perf_log; nothing to baseline", file=sys.stderr)
        return 1
    proposed = build_baselines(records)

    print("\nProposed baselines:")
    print(json.dumps(proposed, indent=2))

    if BASELINES.is_file():
        try:
            existing = json.loads(BASELINES.read_text())
            print("\nExisting baselines (calibrated_at):", existing.get("calibrated_at"))
        except json.JSONDecodeError:
            pass

    if not args.yes:
        try:
            ans = input("\nOverwrite data/perf_baselines.json? [y/N] ").strip().lower()
        except EOFError:
            ans = "n"
        if ans != "y":
            print("aborted; no changes written")
            return 0

    BASELINES.parent.mkdir(parents=True, exist_ok=True)
    BASELINES.write_text(json.dumps(proposed, indent=2))
    print(f"wrote {BASELINES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
