#!/usr/bin/env python3
"""Run the full pipeline (or a slice of it) on one image-set.

Usage:
    python run_set.py <piece>/<set>                  # full run, skipping completed
    python run_set.py <piece>/<set> --from 03_align  # resume from a stage
    python run_set.py <piece>/<set> --to 05_base_composite  # stop after
    python run_set.py <piece>/<set> --force          # rerun all (clobber)
    python run_set.py <piece>/<set> --dry-run        # show plan only

Walks canonical stages in order; for each stage runs
``pipelines/<stage>.py --set-dir <set_dir>`` as a subprocess. Stdout+stderr
are captured to ``<set_dir>/logs/run_<timestamp>.log``. Manifest is updated
after each stage (running / complete / failed). Exits non-zero on first
failure with a message indicating which stage failed and how to resume.

For stage ``06_feature_layer`` the orchestrator iterates manifest.features
and invokes the stage once per feature with ``--feature <name>``.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest as mf  # noqa: E402
import version as pv  # noqa: E402

# Operational hooks: perf recording + notify. Import via the package
# path; tolerate absence so partially-bootstrapped checkouts still run.
REPO_ROOT_FOR_OPS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_OPS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_OPS))
try:
    from tools.perf import record as _perf_record  # noqa: E402
except Exception:  # noqa: BLE001
    _perf_record = None  # type: ignore
try:
    from tools.shared.notify import notify_long_task_complete  # noqa: E402
except Exception:  # noqa: BLE001
    def notify_long_task_complete(task, duration_sec, outcome="ok", extra=None):  # type: ignore
        return None

REPO_ROOT = Path(__file__).resolve().parents[2]  # multi-frame-photo-pipeline/
PIPELINES_DIR = REPO_ROOT / "pipelines"
PIECES_DIR = REPO_ROOT / "pieces"


def resolve_set_dir(arg: str) -> Path:
    """Accept either an absolute path or a 'piece/set' shorthand."""
    p = Path(arg)
    if p.is_absolute():
        return p
    # Try relative to cwd first, then under pieces/.
    if p.exists():
        return p.resolve()
    pieces_p = PIECES_DIR / arg
    if pieces_p.exists():
        return pieces_p.resolve()
    # Return the pieces path even if missing so we get a clear error downstream.
    return pieces_p.resolve()


def stage_script(stage_name: str) -> Path:
    return PIPELINES_DIR / f"{stage_name}.py"


def stages_to_run(start: str | None, end: str | None) -> list:
    stages = list(mf.STAGES)
    if start:
        if start not in stages:
            raise SystemExit(f"unknown --from stage: {start}")
        stages = stages[stages.index(start):]
    if end:
        if end not in mf.STAGES:
            raise SystemExit(f"unknown --to stage: {end}")
        end_idx = mf.STAGES.index(end)
        stages = [s for s in stages if mf.STAGES.index(s) <= end_idx]
    return stages


def run_subprocess(cmd: list, log_fh, env: dict | None = None) -> int:
    """Run cmd, stream stdout+stderr to log_fh (and also print)."""
    log_fh.write(f"\n$ {' '.join(shlex.quote(c) for c in cmd)}\n")
    log_fh.flush()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        log_fh.write(line)
        log_fh.flush()
    proc.wait()
    log_fh.write(f"(exit={proc.returncode})\n")
    log_fh.flush()
    return proc.returncode


class _Heartbeat:
    """Background thread that refreshes ``last_heartbeat`` on a running stage.

    The orchestrator runs one of these per stage invocation. Crash recovery
    relies on the heartbeat going stale to detect a dead process.
    """

    def __init__(self, set_dir: Path, stage_name: str, interval_secs: int = 30):
        self.set_dir = set_dir
        self.stage_name = stage_name
        self.interval = max(1, int(interval_secs))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        # Join briefly so the final heartbeat write finishes.
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        # First beat is implicit (mark_stage_running set it). Subsequent
        # beats refresh until stop() is called or the stage transitions.
        while not self._stop.wait(self.interval):
            try:
                mf.heartbeat(self.set_dir, self.stage_name)
            except Exception:  # noqa: BLE001 - heartbeat must not crash orchestrator
                pass


def invocations_for_stage(stage_name: str, set_dir: Path, manifest: dict,
                          extra_args: list) -> list:
    """Return list of argv lists to run for this stage.

    Most stages run once; 06_feature_layer runs once per feature.
    """
    script = stage_script(stage_name)
    base = [sys.executable, str(script), "--set-dir", str(set_dir)] + extra_args
    if stage_name == "06_feature_layer":
        feats = manifest.get("features") or []
        if not feats:
            # No features: emit one no-op call so the stage can decide / skip.
            return [base]
        return [base + ["--feature", f["name"]] for f in feats]
    return [base]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run pipeline on an image-set")
    ap.add_argument(
        "set",
        help="Image-set: either '<piece>/<set>' (under pieces/) or an absolute/relative path",
    )
    ap.add_argument("--from", dest="start", help="Start at this stage")
    ap.add_argument("--to", dest="end", help="Stop after this stage")
    ap.add_argument("--force", action="store_true",
                    help="Rerun stages even if already complete")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print plan; do not execute")
    ap.add_argument("--extra-args", default="",
                    help="Extra args appended to every stage subprocess")
    ap.add_argument("--heartbeat-interval", default="30s",
                    help="Heartbeat refresh interval (e.g. 30s, 1m, 90). "
                         "Default 30s. Set to 0 to disable.")
    args = ap.parse_args(argv)

    # Parse heartbeat interval ("30s" / "2m" / int seconds)
    hb_raw = str(args.heartbeat_interval).strip().lower()
    if hb_raw.endswith("m"):
        hb_secs = int(float(hb_raw[:-1]) * 60)
    elif hb_raw.endswith("s"):
        hb_secs = int(float(hb_raw[:-1]))
    else:
        hb_secs = int(float(hb_raw))

    set_dir = resolve_set_dir(args.set)
    if not set_dir.is_dir():
        print(f"set dir does not exist: {set_dir}", file=sys.stderr)
        return 2

    manifest = mf.load(set_dir)
    if not manifest:
        # Auto-init from path: pieces/<piece>/<set>
        try:
            piece, set_name = set_dir.parent.name, set_dir.name
        except Exception:
            piece, set_name = "unknown", set_dir.name
        manifest = mf.init(set_dir, piece, set_name)
        print(f"initialized manifest at {set_dir / 'manifest.json'}")

    stages = stages_to_run(args.start, args.end)
    extra_args = shlex.split(args.extra_args) if args.extra_args else []

    log_dir = set_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    log_path = log_dir / f"run_{ts}.log"

    print(f"set_dir : {set_dir}")
    print(f"log     : {log_path}")
    print(f"stages  : {', '.join(stages)}")
    if args.dry_run:
        print("(dry-run; not executing)")
        for s in stages:
            status = mf.stage_status(manifest, s)
            tag = "(skip; complete)" if status == "complete" and not args.force else ""
            cmds = invocations_for_stage(s, set_dir, manifest, extra_args)
            for c in cmds:
                print(f"  {s} {tag}: {' '.join(shlex.quote(x) for x in c)}")
        return 0

    run_start_mono = time.monotonic()
    with open(log_path, "w") as log_fh:
        log_fh.write(f"# run_set start {ts} set_dir={set_dir}\n")
        log_fh.write(f"# stages: {stages}\n")

        for stage in stages:
            # Reload manifest in case the previous stage mutated features etc.
            manifest = mf.load(set_dir) or manifest
            status = mf.stage_status(manifest, stage)
            if status == "complete" and not args.force:
                msg = f"== {stage}: skip (already complete)"
                print(msg)
                log_fh.write(msg + "\n")
                continue
            if not stage_script(stage).exists():
                msg = (f"FAIL {stage}: script not found at {stage_script(stage)}. "
                       f"Pipelines are being built in parallel; this stage script "
                       f"is not yet available.")
                print(msg, file=sys.stderr)
                log_fh.write(msg + "\n")
                mf.mark_stage_failed(set_dir, stage, "script not found")
                print(f"\nTo resume after pipeline script lands:\n"
                      f"  python {Path(__file__).name} {args.set} --from {stage}")
                return 3

            cmds = invocations_for_stage(stage, set_dir, manifest, extra_args)
            print(f"\n== {stage}: {len(cmds)} invocation(s)")
            log_fh.write(f"\n== {stage}: {len(cmds)} invocation(s)\n")
            mf.mark_stage_running(set_dir, stage)

            # Capture pipeline_version block on stage 01 (write-once).
            if stage == "01_inspect":
                try:
                    pv.capture(set_dir, force=False)
                    log_fh.write("  pipeline_version block captured\n")
                except Exception as e:  # noqa: BLE001
                    log_fh.write(f"  WARN pv.capture failed: {e}\n")

            env = os.environ.copy()
            env["PYTHONPATH"] = (str(REPO_ROOT) + os.pathsep +
                                 env.get("PYTHONPATH", ""))

            # Start heartbeat thread (if enabled).
            beat = None
            if hb_secs > 0:
                beat = _Heartbeat(set_dir, stage, interval_secs=hb_secs)
                beat.start()

            stage_failed = False
            # Perf measurement around the stage's invocations.
            piece_name = set_dir.parent.name
            set_name = set_dir.name
            perf_tracker = None
            if _perf_record is not None:
                try:
                    perf_tracker = _perf_record.StageTracker(
                        stage=stage, piece=piece_name, set_id=set_name,
                    )
                    perf_tracker.start()
                except Exception as e:  # noqa: BLE001
                    log_fh.write(f"  WARN perf tracker start failed: {e}\n")
                    perf_tracker = None
            try:
                for cmd in cmds:
                    rc = run_subprocess(cmd, log_fh, env=env)
                    if rc != 0:
                        stage_failed = True
                        mf.mark_stage_failed(set_dir, stage,
                                             f"subprocess exit={rc}")
                        msg = (f"\nFAIL stage {stage} (exit={rc}). "
                               f"Inspect {log_path} then resume with:\n"
                               f"  python {Path(__file__).name} {args.set} --from {stage}")
                        print(msg, file=sys.stderr)
                        log_fh.write(msg + "\n")
                        if perf_tracker is not None:
                            try:
                                perf_tracker.stop(status="failed")
                            except Exception:  # noqa: BLE001
                                pass
                        duration_fail = time.monotonic() - run_start_mono
                        notify_long_task_complete(
                            task=f"pipeline {set_dir.parent.name}/{set_dir.name}",
                            duration_sec=duration_fail,
                            outcome=f"fail@{stage}",
                            extra=f"log={log_path}",
                        )
                        return rc
            finally:
                if beat is not None:
                    beat.stop()
                if perf_tracker is not None and not stage_failed:
                    try:
                        perf_tracker.stop(status="complete")
                    except Exception as e:  # noqa: BLE001
                        log_fh.write(f"  WARN perf tracker stop failed: {e}\n")

            # Stage scripts are expected to update manifest.json themselves;
            # if they didn't mark complete, we mark it now as a courtesy.
            manifest = mf.load(set_dir) or {}
            if mf.stage_status(manifest, stage) != "complete":
                mf.mark_stage_complete(set_dir, stage, outputs=[])

        log_fh.write("# run_set done OK\n")

    duration_ok = time.monotonic() - run_start_mono
    print("\nOK pipeline complete")
    notify_long_task_complete(
        task=f"pipeline {set_dir.parent.name}/{set_dir.name}",
        duration_sec=duration_ok,
        outcome="ok",
        extra=f"stages={','.join(stages)}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
