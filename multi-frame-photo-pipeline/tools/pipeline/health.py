#!/usr/bin/env python3
"""Pipeline health check for an image-set.

Usage:
    python health.py <set-dir>
    python health.py <set-dir> --max-age-secs 300
    python health.py <set-dir> --json

Exit codes:
    0  OK     — no running, no failed, no stale stages.
    1  WARN   — one or more stages are running but heartbeat is stale.
    2  FAIL   — one or more stages are marked failed.

Stale (likely-crashed) detection: a stage with status='running' whose
``last_heartbeat`` (or ``started_at`` if missing) is older than
``--max-age-secs`` (default 300 = 5 minutes). The pipeline orchestrator
should refresh ``last_heartbeat`` periodically; if it doesn't, the
process is presumed dead.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest as mf  # noqa: E402

EXIT_OK = 0
EXIT_WARN = 1
EXIT_FAIL = 2


def _resolve(arg: str) -> Path:
    p = Path(arg)
    if p.is_absolute() or p.exists():
        return p.resolve()
    # Try relative to workspace's pieces/
    repo_root = Path(__file__).resolve().parents[2]
    pieces = repo_root / "pieces" / arg
    if pieces.exists():
        return pieces.resolve()
    return p.resolve()


def assess(set_dir, max_age_secs: int = mf.DEFAULT_STALE_SECS) -> dict:
    set_dir = Path(set_dir)
    m = mf.load(set_dir)
    if not m:
        return {
            "set_dir": str(set_dir),
            "status": "FAIL",
            "reason": "no manifest.json",
            "stale": [],
            "failed": [],
        }
    stale = mf.stale_stages(m, max_age_secs=max_age_secs)
    failed = mf.failed_stages(m)
    if failed:
        status = "FAIL"
    elif stale:
        status = "WARN"
    else:
        status = "OK"
    return {
        "set_dir": str(set_dir),
        "status": status,
        "stale": [{"stage": s, "age_secs": a} for s, a in stale],
        "failed": failed,
        "max_age_secs": max_age_secs,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Health check for an image-set")
    ap.add_argument("set_dir", help="Image-set dir or '<piece>/<set>'")
    ap.add_argument("--max-age-secs", type=int, default=mf.DEFAULT_STALE_SECS,
                    help="Heartbeat age above which a running stage is stale "
                         f"(default {mf.DEFAULT_STALE_SECS})")
    ap.add_argument("--json", action="store_true", help="JSON output")
    args = ap.parse_args(argv)

    set_dir = _resolve(args.set_dir)
    rep = assess(set_dir, max_age_secs=args.max_age_secs)

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"{rep['status']:5s} {rep['set_dir']}")
        if rep.get("reason"):
            print(f"  reason: {rep['reason']}")
        for s in rep.get("stale", []):
            print(f"  STALE  {s['stage']} (age={s['age_secs']}s > "
                  f"{rep['max_age_secs']}s)")
        for f in rep.get("failed", []):
            print(f"  FAILED {f}")

    if rep["status"] == "OK":
        return EXIT_OK
    if rep["status"] == "WARN":
        return EXIT_WARN
    return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
