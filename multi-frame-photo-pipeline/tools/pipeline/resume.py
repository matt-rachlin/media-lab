#!/usr/bin/env python3
"""Resume the pipeline from the last incomplete stage.

Usage:
    python resume.py <piece>/<set>
    python resume.py <piece>/<set> --from-stale     # ONLY restart the
                                                    # most-recent stale stage
    python resume.py <piece>/<set> --dry-run

Inspects manifest.json, finds the next non-complete stage (in canonical
order), and dispatches to ``run_set.py`` starting from there.

Crash-recovery behaviour:
  - A stale running stage (no heartbeat refresh for >5 min by default)
    is marked ``failed`` with reason "stale - likely crashed" before
    dispatch. This lets the orchestrator restart it normally.
  - ``--from-stale`` restricts resume to the single most-recent stale
    stage (safety: prevents accidental rerun of stages that completed
    AFTER the stale point on a different process).
  - Outputs of every ``complete`` stage on disk are checked; if any
    are missing, resume refuses (use ``--ignore-missing-outputs`` to
    override after manual inspection).

See ``docs/operations/crash_recovery.md`` for full procedure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest as mf  # noqa: E402
from run_set import main as run_set_main
from run_set import resolve_set_dir  # noqa: E402


def _verify_complete_outputs(set_dir: Path, manifest: dict) -> list[str]:
    """Return a list of '<stage>: <missing path>' for any output of a
    ``complete`` stage that doesn't exist on disk. Empty list = clean."""
    missing: list[str] = []
    for stage_name in mf.STAGES:
        rec = manifest.get("stages", {}).get(stage_name) or {}
        if rec.get("status") != "complete":
            continue
        for out in rec.get("outputs", []) or []:
            if not out:
                continue
            p = Path(out)
            if not p.is_absolute():
                p = set_dir / p
            if not p.exists():
                missing.append(f"{stage_name}: {out}")
    return missing


def _mark_stale_failed(set_dir: Path, manifest: dict,
                      max_age_secs: int) -> list[tuple[str, int]]:
    """Mark stale running stages as failed. Returns the list that was marked."""
    stale = mf.stale_stages(manifest, max_age_secs=max_age_secs)
    for stage_name, age in stale:
        mf.mark_stage_failed(
            set_dir, stage_name,
            f"stale - likely crashed (age={age}s, no heartbeat > {max_age_secs}s)",
        )
    return stale


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Resume pipeline from next incomplete stage")
    ap.add_argument("set", help="Image-set: '<piece>/<set>' or a path")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-stale", action="store_true",
                    help="Only resume the most-recent stale stage "
                         "(safety mode for crash recovery)")
    ap.add_argument("--max-age-secs", type=int, default=mf.DEFAULT_STALE_SECS,
                    help="Heartbeat age threshold for stale detection "
                         f"(default {mf.DEFAULT_STALE_SECS})")
    ap.add_argument("--ignore-missing-outputs", action="store_true",
                    help="Resume even if a complete stage's outputs are missing")
    args = ap.parse_args(argv)

    set_dir = resolve_set_dir(args.set)
    m = mf.load(set_dir)
    if not m:
        print(f"no manifest at {set_dir / 'manifest.json'}; nothing to resume",
              file=sys.stderr)
        return 2

    # 1. Promote stale running stages to failed so they can be restarted.
    stale = _mark_stale_failed(set_dir, m, args.max_age_secs)
    if stale:
        print(f"detected {len(stale)} stale stage(s); marked failed:",
              file=sys.stderr)
        for name, age in stale:
            print(f"  {name}  (age={age}s)", file=sys.stderr)
        m = mf.load(set_dir)  # reload after mutation

    # 2. Corruption check: outputs of complete stages must exist on disk.
    missing = _verify_complete_outputs(set_dir, m)
    if missing and not args.ignore_missing_outputs:
        print("refusing to resume — outputs missing from complete stages:",
              file=sys.stderr)
        for line in missing:
            print(f"  {line}", file=sys.stderr)
        print("\nInvestigate, then re-run with --ignore-missing-outputs to "
              "force, or mark the stage failed manually and rerun without "
              "the flag.", file=sys.stderr)
        return 4

    # 3. Decide which stage to start from.
    if args.from_stale:
        if not stale:
            print("no stale stage detected; --from-stale is a no-op")
            return 0
        # Resume from the EARLIEST stale stage (so all stale stages re-run
        # in canonical order). The spec says "most-recent" — semantically the
        # most-recently-marked-stale, which by canonical order is the latest
        # stage to enter 'running'. Use the latest (highest STAGES index).
        from_stage = max(stale, key=lambda x: mf.STAGES.index(x[0]))[0]
        print(f"resuming ONLY from stale stage: {from_stage}")
        forwarded = [args.set, "--from", from_stage]
    else:
        nxt = mf.next_pending_stage(m)
        if nxt is None:
            last = mf.last_complete_stage(m)
            print(f"all stages complete (last: {last}); nothing to resume")
            return 0
        last = mf.last_complete_stage(m)
        print(f"last complete: {last}; resuming from: {nxt}")
        forwarded = [args.set, "--from", nxt]

    if args.dry_run:
        forwarded.append("--dry-run")
    return run_set_main(forwarded)


if __name__ == "__main__":
    sys.exit(main())
