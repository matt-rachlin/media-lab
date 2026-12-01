#!/usr/bin/env python3
"""manifest.json schema for an image-set.

A manifest lives at `pieces/<piece>/<set>/manifest.json` and tracks the feature
plan and per-stage outputs for the pipeline. This module provides load/save and
minimal schema validation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

REQUIRED_TOP_KEYS = ("schema_version", "piece", "set", "features", "stages")
ALLOWED_FEATURE_KEYS = ("name", "kind", "mask", "source_stack_rank_by", "notes")
ALLOWED_STAGE_KEYS = ("stage", "tool", "inputs", "outputs", "params", "status", "logs")


def empty_manifest(piece: str, set_name: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "piece": piece,
        "set": set_name,
        "features": [],
        "stages": [],
    }


def load(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    validate(data)
    return data


def save(path: str | Path, data: dict[str, Any]) -> None:
    validate(data)
    Path(path).write_text(
        json.dumps(data, indent=2, default=_jsonable), encoding="utf-8"
    )


def _jsonable(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def validate(data: dict[str, Any]) -> None:
    """Raise ValueError if manifest fails schema check."""
    for k in REQUIRED_TOP_KEYS:
        if k not in data:
            raise ValueError(f"manifest missing required key: {k}")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"manifest schema_version={data['schema_version']} != "
            f"expected {SCHEMA_VERSION}"
        )
    if not isinstance(data["features"], list):
        raise ValueError("features must be a list")
    for i, f in enumerate(data["features"]):
        if "name" not in f or "kind" not in f:
            raise ValueError(f"feature[{i}] missing name or kind")
        for k in f:
            if k not in ALLOWED_FEATURE_KEYS:
                raise ValueError(f"feature[{i}] has unknown key: {k}")
    if not isinstance(data["stages"], list):
        raise ValueError("stages must be a list")
    for i, s in enumerate(data["stages"]):
        if "stage" not in s or "tool" not in s:
            raise ValueError(f"stage[{i}] missing stage or tool")
        for k in s:
            if k not in ALLOWED_STAGE_KEYS:
                raise ValueError(f"stage[{i}] has unknown key: {k}")


def add_feature(
    data: dict[str, Any],
    name: str,
    kind: str,
    mask: str | None = None,
    source_stack_rank_by: str | None = None,
    notes: str | None = None,
) -> None:
    f: dict[str, Any] = {"name": name, "kind": kind}
    if mask is not None:
        f["mask"] = mask
    if source_stack_rank_by is not None:
        f["source_stack_rank_by"] = source_stack_rank_by
    if notes is not None:
        f["notes"] = notes
    data["features"].append(f)


def add_stage(
    data: dict[str, Any],
    stage: int | str,
    tool: str,
    inputs: list[str] | None = None,
    outputs: list[str] | None = None,
    params: dict[str, Any] | None = None,
    status: str = "pending",
    logs: str | None = None,
) -> None:
    s: dict[str, Any] = {"stage": stage, "tool": tool, "status": status}
    if inputs is not None:
        s["inputs"] = inputs
    if outputs is not None:
        s["outputs"] = outputs
    if params is not None:
        s["params"] = params
    if logs is not None:
        s["logs"] = logs
    data["stages"].append(s)


# ---------------------------------------------------------------------------
# Pipeline-script compatibility shims.
#
# Pipeline scripts (pipelines/0X_*.py) import:
#   from tools.shared.manifest import load_manifest, save_manifest, record_stage
#
# Those scripts operate on the CANONICAL manifest format defined in
# tools/pipeline/manifest.py (dict-keyed stages, version="v1", etc.) — NOT
# the legacy format that this module's own load/save/validate enforces.
# These shims delegate to tools.pipeline.manifest so the pipelines run
# against the same on-disk schema that run_set.py and the CLI use.
# ---------------------------------------------------------------------------

import time as _time  # noqa: E402


def load_manifest(set_dir) -> dict[str, Any]:
    """Load canonical pipeline manifest from `<set_dir>/manifest.json`."""
    from tools.pipeline import manifest as _pm
    return _pm.load(set_dir)


def save_manifest(set_dir, manifest_data: dict[str, Any]) -> None:
    """Save canonical pipeline manifest to `<set_dir>/manifest.json`."""
    from tools.pipeline import manifest as _pm
    _pm.save(set_dir, manifest_data)


def record_stage(
    manifest_data: dict[str, Any],
    stage: str,
    outputs,
    notes: str = "",
) -> None:
    """Mark a stage complete on the canonical manifest (in-place mutation).

    Matches the inline fallback used by `pipelines/05_base_composite.py`
    and siblings: writes `stages.<stage> = {status, completed_at, outputs,
    notes}`. Caller is responsible for persisting via `save_manifest`.
    """
    manifest_data.setdefault("stages", {})[stage] = {
        "status": "complete",
        "completed_at": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        "outputs": [str(o) for o in outputs],
        "notes": notes,
    }
