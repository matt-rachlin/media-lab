#!/usr/bin/env python3
"""Run a single pipeline stage on one image-set.

Usage:
    python run_stage.py <piece>/<set> <stage-name> [-- extra args ...]
    python run_stage.py path/to/set 05_base_composite
    python run_stage.py path/to/set 06_feature_layer --feature opals

Used for re-running or testing a stage in isolation. Manifest state is
updated (running -> complete/failed). Stdout+stderr captured to
``<set_dir>/logs/<stage>_<timestamp>.log``.
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest as mf  # noqa: E402
from run_set import (  # noqa: E402
    REPO_ROOT,
    resolve_set_dir,
    run_subprocess,
    stage_script,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run one pipeline stage")
    ap.add_argument("set",
                    help="Image-set: '<piece>/<set>' (under pieces/) or a path")
    ap.add_argument("stage", help="Stage name, e.g. 05_base_composite")
    ap.add_argument("extra", nargs=argparse.REMAINDER,
                    help="Extra args forwarded to the stage script")
    args = ap.parse_args(argv)

    set_dir = resolve_set_dir(args.set)
    if not set_dir.is_dir():
        print(f"set dir does not exist: {set_dir}", file=sys.stderr)
        return 2
    if args.stage not in mf.STAGES:
        print(f"unknown stage: {args.stage}. Known: {mf.STAGES}",
              file=sys.stderr)
        return 2

    script = stage_script(args.stage)
    if not script.exists():
        print(f"stage script not found: {script}", file=sys.stderr)
        return 3

    log_dir = set_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    log_path = log_dir / f"{args.stage}_{ts}.log"

    extra = list(args.extra or [])
    # Strip leading "--" sentinel if present (argparse REMAINDER quirk).
    if extra and extra[0] == "--":
        extra = extra[1:]

    cmd = [sys.executable, str(script), "--set-dir", str(set_dir)] + extra
    print(f"set_dir : {set_dir}")
    print(f"log     : {log_path}")
    print(f"cmd     : {' '.join(shlex.quote(c) for c in cmd)}")

    mf.mark_stage_running(set_dir, args.stage)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    with open(log_path, "w") as log_fh:
        log_fh.write(f"# run_stage {args.stage} {ts} set_dir={set_dir}\n")
        rc = run_subprocess(cmd, log_fh, env=env)

    if rc != 0:
        mf.mark_stage_failed(set_dir, args.stage, f"subprocess exit={rc}")
        print(f"FAIL {args.stage} (exit={rc}). See {log_path}", file=sys.stderr)
        return rc

    # If the stage didn't update its own status, mark complete here.
    m = mf.load(set_dir)
    if mf.stage_status(m, args.stage) != "complete":
        mf.mark_stage_complete(set_dir, args.stage, outputs=[])
    print(f"OK {args.stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
