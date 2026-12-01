#!/usr/bin/env python3
"""Manifest management for image-set pipeline state.

Library + CLI. The manifest tracks per-set state (frames, classification,
features, per-stage completion + outputs, settings, final-output paths).

The schema is documented in ``manifest_schema.md`` in this directory.

Library API (importable):
    manifest.load(set_dir) -> dict
    manifest.save(set_dir, manifest)
    manifest.init(set_dir, piece_name, set_name) -> dict
    manifest.mark_stage_complete(set_dir, stage_name, outputs)
    manifest.mark_stage_failed(set_dir, stage_name, error)
    manifest.mark_stage_running(set_dir, stage_name)
    manifest.validate(manifest) -> list[str]
    manifest.stage_status(manifest, stage_name) -> str

CLI:
    python manifest.py show <set-dir>
    python manifest.py init --piece X --set Y --set-dir <path>
    python manifest.py validate <set-dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable
from pathlib import Path

# Ordered list of canonical pipeline stages. See run_set.py.
STAGES = [
    "01_inspect",
    "02_bgremove",
    "03_align",
    "03_5_drift_check",
    "04_upscale",
    "05_base_composite",
    "06_feature_layer",
    "06_5_ghost_check",
    "07_merge_layers",
    "08_final_grade",
    "09_output",
]

STAGE_STATUSES = {"pending", "running", "complete", "failed", "skipped"}


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _manifest_path(set_dir: Path) -> Path:
    return Path(set_dir) / "manifest.json"


def load(set_dir) -> dict:
    """Load manifest.json from set_dir. Returns {} if missing."""
    p = _manifest_path(Path(set_dir))
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def save(set_dir, manifest: dict) -> None:
    """Validate then write manifest.json atomically."""
    errors = validate(manifest)
    if errors:
        raise ValueError("manifest validation failed:\n  " + "\n  ".join(errors))
    p = _manifest_path(Path(set_dir))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False, default=str))
    tmp.replace(p)


def init(set_dir, piece_name: str, set_name: str) -> dict:
    """Create a new manifest with the canonical skeleton."""
    set_dir = Path(set_dir)
    m = {
        "piece": piece_name,
        "set": set_name,
        "version": "v1",
        "created": _utc_now(),
        "rotation": 0,
        "classification": {},
        "classification_counts": {},
        "frames": {
            "total": 0,
            "non_uv_for_alignment": 0,
            "strict_aligned": 0,
            "refined_kept": 0,
        },
        "features": [],
        "stages": {s: {"status": "pending"} for s in STAGES},
        "settings": {
            "ecc_thresholds": {
                "trans_px": 10,
                "rot_deg": 0.5,
                "scale": 0.015,
                "cc": 0.50,
            },
            "refinement_threshold_px": 1.0,
            "upscale_factor": 2,
            "vignette": {"center": 58, "edge": 22},
            "saturation": {"subject": 0.15, "painted": 0.25, "opal": 0.15},
            "s_curve": 0.10,
        },
        "outputs": {
            "final_tif": f"final/{piece_name}_{set_name}_BR18.tif",
            "final_png": f"final/{piece_name}_{set_name}_BR18.png",
            "final_hq_jpg": f"final/{piece_name}_{set_name}_BR18_hq.jpg",
            "preview_jpg": f"final/{piece_name}_{set_name}_BR18.jpg",
        },
    }
    save(set_dir, m)
    return m


def _ensure_stage(manifest: dict, stage_name: str) -> dict:
    manifest.setdefault("stages", {})
    if stage_name not in manifest["stages"]:
        manifest["stages"][stage_name] = {"status": "pending"}
    return manifest["stages"][stage_name]


def mark_stage_running(set_dir, stage_name: str) -> None:
    m = load(set_dir) or {}
    s = _ensure_stage(m, stage_name)
    s["status"] = "running"
    s["started_at"] = _utc_now()
    s["last_heartbeat"] = _utc_now()
    s.pop("error", None)
    save(set_dir, m)


def heartbeat(set_dir, stage_name: str) -> None:
    """Refresh ``last_heartbeat`` on a running stage. Long-running stages call
    this periodically (e.g. every 30s) so crash detection can distinguish a
    live process from a dead one."""
    m = load(set_dir) or {}
    s = _ensure_stage(m, stage_name)
    # Only update if still marked running; refusing to "revive" a failed/complete
    # stage is intentional.
    if s.get("status") == "running":
        s["last_heartbeat"] = _utc_now()
        save(set_dir, m)


# --------------------------------------------------------------- stale detection

# Stages older than this without a heartbeat are considered stale.
DEFAULT_STALE_SECS = 300  # 5 minutes


def _parse_utc(ts: str | None) -> float | None:
    """Parse our canonical 'YYYY-MM-DDTHH:MM:SSZ' UTC timestamp to epoch seconds."""
    if not ts:
        return None
    try:
        # calendar.timegm treats the struct_time as UTC; time.mktime treats it
        # as local time. We write UTC, so use calendar.timegm.
        import calendar
        return calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ"))
    except (ValueError, TypeError):
        return None


def stale_stages(manifest: dict, now: float | None = None,
                 max_age_secs: int = DEFAULT_STALE_SECS) -> list:
    """Return a list of (stage_name, age_secs) for stages marked 'running'
    whose last_heartbeat (or started_at, if missing) is older than
    ``max_age_secs``. Empty list if none."""
    if now is None:
        now = time.time()
    out = []
    for s in STAGES:
        rec = manifest.get("stages", {}).get(s, {})
        if rec.get("status") != "running":
            continue
        last = _parse_utc(rec.get("last_heartbeat")) or _parse_utc(rec.get("started_at"))
        if last is None:
            # Running but no timestamp at all — treat as stale.
            out.append((s, max_age_secs + 1))
            continue
        age = int(now - last)
        if age > max_age_secs:
            out.append((s, age))
    return out


def failed_stages(manifest: dict) -> list:
    """Return list of stage names currently marked 'failed'."""
    return [s for s in STAGES
            if (manifest.get("stages", {}).get(s) or {}).get("status") == "failed"]


def mark_stage_complete(set_dir, stage_name: str, outputs: Iterable = ()) -> None:
    m = load(set_dir) or {}
    s = _ensure_stage(m, stage_name)
    s["status"] = "complete"
    s["completed_at"] = _utc_now()
    s["outputs"] = [str(o) for o in outputs]
    s.pop("error", None)
    save(set_dir, m)


def mark_stage_failed(set_dir, stage_name: str, error: str) -> None:
    m = load(set_dir) or {}
    s = _ensure_stage(m, stage_name)
    s["status"] = "failed"
    s["failed_at"] = _utc_now()
    s["error"] = str(error)
    save(set_dir, m)


def mark_stage_skipped(set_dir, stage_name: str, reason: str = "") -> None:
    m = load(set_dir) or {}
    s = _ensure_stage(m, stage_name)
    s["status"] = "skipped"
    s["completed_at"] = _utc_now()
    if reason:
        s["notes"] = reason
    save(set_dir, m)


def stage_status(manifest: dict, stage_name: str) -> str:
    return (manifest.get("stages", {}).get(stage_name) or {}).get("status", "pending")


def validate(manifest: dict) -> list:
    """Light schema check. Returns list of error strings (empty == OK)."""
    errors: list = []
    if not isinstance(manifest, dict):
        return ["manifest is not a dict"]
    for k in ("piece", "set"):
        if k not in manifest or not manifest[k]:
            errors.append(f"missing required field: {k}")
    stages = manifest.get("stages", {})
    if not isinstance(stages, dict):
        errors.append("stages must be a dict")
    else:
        for name, rec in stages.items():
            if not isinstance(rec, dict):
                errors.append(f"stages.{name} must be a dict")
                continue
            st = rec.get("status", "pending")
            if st not in STAGE_STATUSES:
                errors.append(
                    f"stages.{name}.status={st!r} not in {sorted(STAGE_STATUSES)}"
                )
    feats = manifest.get("features", [])
    if not isinstance(feats, list):
        errors.append("features must be a list")
    else:
        for i, f in enumerate(feats):
            if not isinstance(f, dict):
                errors.append(f"features[{i}] must be a dict")
                continue
            if "name" not in f:
                errors.append(f"features[{i}] missing 'name'")
    return errors


def last_complete_stage(manifest: dict) -> str | None:
    """Return the last stage marked complete (in canonical STAGES order)."""
    last = None
    for s in STAGES:
        if stage_status(manifest, s) == "complete":
            last = s
    return last


def next_pending_stage(manifest: dict) -> str | None:
    """Return the first non-complete stage in canonical order."""
    for s in STAGES:
        if stage_status(manifest, s) not in ("complete", "skipped"):
            return s
    return None


# ---------------------------------------------------------------- CLI


def _cli_show(args):
    m = load(args.set_dir)
    if not m:
        print(f"no manifest.json under {args.set_dir}", file=sys.stderr)
        return 1
    print(json.dumps(m, indent=2, default=str))
    return 0


def _cli_init(args):
    set_dir = Path(args.set_dir)
    if (set_dir / "manifest.json").exists() and not args.force:
        print(
            f"manifest already exists at {set_dir / 'manifest.json'}; use --force",
            file=sys.stderr,
        )
        return 1
    init(set_dir, args.piece, args.set)
    print(f"initialized manifest at {set_dir / 'manifest.json'}")
    return 0


def _cli_validate(args):
    m = load(args.set_dir)
    if not m:
        print(f"no manifest.json under {args.set_dir}", file=sys.stderr)
        return 1
    errs = validate(m)
    if errs:
        print("INVALID:")
        for e in errs:
            print(f"  - {e}")
        return 1
    print("OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Manage image-set manifest.json")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("show", help="Print manifest as JSON")
    sp.add_argument("set_dir")
    sp.set_defaults(fn=_cli_show)

    sp = sub.add_parser("init", help="Initialize a new manifest")
    sp.add_argument("--piece", required=True)
    sp.add_argument("--set", required=True)
    sp.add_argument("--set-dir", required=True)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=_cli_init)

    sp = sub.add_parser("validate", help="Schema-check a manifest")
    sp.add_argument("set_dir")
    sp.set_defaults(fn=_cli_validate)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
