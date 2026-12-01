#!/usr/bin/env python3
"""One-screen status report for an image-set.

Usage:
    python status.py <piece>/<set>

Prints:
  - Piece / set / created
  - Rotation + classification counts
  - Frame counts at each filter stage
  - Per-stage status (pending/running/complete/failed/skipped)
  - Features list with mask, score, top_n, ghost_check
  - Next stage to run, or final outputs if complete
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest as mf  # noqa: E402
from run_set import resolve_set_dir  # noqa: E402

STATUS_GLYPH = {
    "complete": "[OK]",
    "running":  "[..]",
    "failed":   "[!!]",
    "skipped":  "[--]",
    "pending":  "[  ]",
}


def _row(label, value):
    return f"  {label:<22} {value}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Show pipeline status for one image-set")
    ap.add_argument("set", help="Image-set: '<piece>/<set>' or a path")
    args = ap.parse_args(argv)

    set_dir = resolve_set_dir(args.set)
    if not set_dir.is_dir():
        print(f"set dir does not exist: {set_dir}", file=sys.stderr)
        return 2

    m = mf.load(set_dir)
    if not m:
        print(f"no manifest.json under {set_dir}", file=sys.stderr)
        print("Run: python manifest.py init --piece <P> --set <S> "
              f"--set-dir {set_dir}", file=sys.stderr)
        return 2

    print(f"=== {m.get('piece', '?')} / {m.get('set', '?')} ===")
    print(_row("set_dir:", str(set_dir)))
    print(_row("created:", m.get("created", "?")))
    print(_row("version:", m.get("version", "?")))
    print(_row("rotation:", m.get("rotation", "?")))

    cc = m.get("classification_counts") or m.get("classification") or {}
    if cc and not isinstance(next(iter(cc.values()), None), int):
        # classification is per-frame mapping; collapse to counts
        counts = {}
        for v in cc.values():
            counts[v] = counts.get(v, 0) + 1
        cc = counts
    print("\nclassification:")
    if cc:
        for k in sorted(cc):
            print(_row(f"  {k}:", cc[k]))
    else:
        print(_row("  (none)", ""))

    fr = m.get("frames") or {}
    print("\nframes:")
    if isinstance(fr, dict):
        for k in ("total", "non_uv_for_alignment", "strict_aligned", "refined_kept"):
            if k in fr:
                print(_row(f"  {k}:", fr[k]))
    elif isinstance(fr, list):
        print(_row("  total:", len(fr)))

    print("\nstages:")
    stages = m.get("stages", {})
    for s in mf.STAGES:
        rec = stages.get(s, {"status": "pending"})
        st = rec.get("status", "pending")
        glyph = STATUS_GLYPH.get(st, "[??]")
        extra = ""
        if st == "complete" and rec.get("completed_at"):
            extra = f"  (completed {rec['completed_at']})"
        elif st == "failed":
            extra = f"  ERROR: {rec.get('error', '?')}"
        elif st == "running":
            extra = f"  (started {rec.get('started_at', '?')})"
        print(f"  {glyph} {s}{extra}")

    feats = m.get("features", [])
    print(f"\nfeatures ({len(feats)}):")
    if feats:
        for f in feats:
            ghost = f.get("ghost_check", "-")
            print(_row(
                f"  {f.get('name', '?')}",
                f"mask={f.get('mask', '-')} score={f.get('score', '-')} "
                f"top_n={f.get('top_n', '-')} ghost={ghost}",
            ))
    else:
        print(_row("  (none enumerated)", ""))

    nxt = mf.next_pending_stage(m)
    last = mf.last_complete_stage(m)
    print()
    if nxt is None:
        print("STATE: all stages complete.")
        outs = m.get("outputs") or {}
        if outs:
            print("outputs:")
            for k, v in outs.items():
                exists = (set_dir / v).exists() if v else False
                tag = "OK" if exists else "MISSING"
                print(_row(f"  {k}:", f"{v}  [{tag}]"))
    else:
        print(f"STATE: next stage = {nxt}  (last complete = {last or 'none'})")
        print(f"  resume with: python resume.py {args.set}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
