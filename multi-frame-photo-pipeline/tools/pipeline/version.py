#!/usr/bin/env python3
"""Pipeline version capture + drift detection.

Captures the canonical PIPELINE_VERSION, the current git short SHA, the
mcam app version, and a best-effort snapshot of model identifiers
(bge-m3 via Ollama, RMBG-2.0 / BiRefNet via Hugging Face cache). The
resulting block is written into ``manifest.pipeline_version`` once per
set, by stage 01.

CLI:
    python version.py capture <set-dir>     # write block (idempotent)
    python version.py show <set-dir>        # print recorded block
    python version.py current               # print live snapshot
    python version.py --check <set-dir>     # drift check (exit 1 on drift)

The CLI is intentionally tolerant: if a probe fails (network down,
Ollama offline, model not yet pulled), the corresponding field is set
to ``null`` rather than aborting. The honest absence is the goal.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Local import — keep self-contained.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manifest as mf  # noqa: E402

REPO_ROOT = HERE.parents[1]  # multi-frame-photo-pipeline/

# ---------- low-level probes ----------


def _read_text(p: Path) -> str | None:
    try:
        return p.read_text()
    except OSError:
        return None


def get_pipeline_version() -> str:
    """Read PIPELINE_VERSION from pipelines/__version__.py."""
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from pipelines.__version__ import PIPELINE_VERSION  # type: ignore
        return PIPELINE_VERSION
    except Exception:
        # Fallback: parse the file directly (avoids import-time side effects).
        p = REPO_ROOT / "pipelines" / "__version__.py"
        txt = _read_text(p) or ""
        for line in txt.splitlines():
            line = line.strip()
            if line.startswith("PIPELINE_VERSION"):
                _, _, rhs = line.partition("=")
                return rhs.strip().strip('"').strip("'")
        return "unknown"


def get_git_sha(repo: Path = REPO_ROOT) -> str | None:
    """Return short git SHA for the workspace, or None if not in a repo."""
    if not (repo / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            return None
        sha = result.stdout.strip()
        return sha or None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def get_mcam_version(repo: Path = REPO_ROOT) -> str | None:
    """Read version = "..." from apps/mcam/pyproject.toml."""
    p = repo / "apps" / "mcam" / "pyproject.toml"
    txt = _read_text(p)
    if not txt:
        return None
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("version") and "=" in s:
            _, _, rhs = s.partition("=")
            return rhs.strip().strip('"').strip("'")
    return None


def get_ollama_model_hash(model_name: str = "bge-m3") -> str | None:
    """Best-effort: ask Ollama for the model's digest. Returns 'name:digest' or None."""
    try:
        result = subprocess.run(
            ["ollama", "show", model_name, "--modelfile"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            return None
        # Parse "FROM <digest>" line
        for line in result.stdout.splitlines():
            line = line.strip()
            if line.upper().startswith("FROM "):
                rest = line[5:].strip()
                # Use the part after the last colon (typical sha256: digest)
                return f"{model_name}:{rest[-16:]}" if rest else f"{model_name}:?"
        return f"{model_name}:present"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def _hf_cache_revision(repo_id: str) -> str | None:
    """Resolve the most-recent cached revision for repo_id in the HF cache.

    Looks under ``$HF_HOME/hub/models--<owner>--<name>/refs/main`` (or
    ``snapshots/<sha>``). Returns the short revision SHA or None.
    """
    hf_home = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_home:
        roots = [Path(hf_home)]
    else:
        roots = [Path.home() / ".cache" / "huggingface" / "hub",
                 Path.home() / ".cache" / "huggingface"]
    folder_name = "models--" + repo_id.replace("/", "--")
    for root in roots:
        cand = root / "hub" / folder_name if (root / "hub").exists() else root / folder_name
        if not cand.exists():
            # Try alternate layout
            cand2 = root / folder_name
            if cand2.exists():
                cand = cand2
        if cand.exists():
            ref = cand / "refs" / "main"
            if ref.exists():
                sha = _read_text(ref)
                if sha:
                    return sha.strip()[:7]
            snaps = cand / "snapshots"
            if snaps.exists():
                children = [c for c in snaps.iterdir() if c.is_dir()]
                if children:
                    # Pick most recently touched.
                    children.sort(key=lambda c: c.stat().st_mtime, reverse=True)
                    return children[0].name[:7]
    return None


def get_model_versions() -> dict:
    """Snapshot model identifiers. Each value may be None on probe failure."""
    embedding = get_ollama_model_hash("bge-m3")
    rmbg_rev = _hf_cache_revision("briaai/RMBG-2.0")
    birefnet_rev = _hf_cache_revision("ZhengPeng7/BiRefNet-matting")
    return {
        "embedding": embedding,
        "rmbg": f"briaai/RMBG-2.0:{rmbg_rev}" if rmbg_rev else None,
        "birefnet": (
            f"ZhengPeng7/BiRefNet-matting:{birefnet_rev}" if birefnet_rev else None
        ),
    }


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def build_version_block() -> dict:
    """Construct the full pipeline_version block from live state."""
    return {
        "version": get_pipeline_version(),
        "git_sha": get_git_sha(),
        "mcam_version": get_mcam_version(),
        "models": get_model_versions(),
        "captured_at": _utc_now(),
    }


# ---------- manifest integration ----------


def capture(set_dir, force: bool = False) -> dict:
    """Write the version block into manifest.pipeline_version (write-once).

    If a block already exists and ``force`` is False, returns the existing
    block unchanged. Otherwise rebuilds it from live state and saves.
    """
    set_dir = Path(set_dir)
    m = mf.load(set_dir)
    if not m:
        raise FileNotFoundError(
            f"no manifest.json at {set_dir / 'manifest.json'}; init it first"
        )
    if not force and m.get("pipeline_version"):
        return m["pipeline_version"]
    block = build_version_block()
    m["pipeline_version"] = block
    mf.save(set_dir, m)
    return block


def check_drift(set_dir) -> dict:
    """Compare manifest's recorded block against current live state.

    Returns a dict with keys:
      ``recorded``  the block read from manifest (or None)
      ``current``   the live snapshot
      ``drift``     dict of differing fields (may be empty)
    """
    set_dir = Path(set_dir)
    m = mf.load(set_dir)
    if not m:
        raise FileNotFoundError(
            f"no manifest.json at {set_dir / 'manifest.json'}"
        )
    recorded = m.get("pipeline_version")
    current = build_version_block()
    drift: dict = {}
    if not recorded:
        drift["__missing__"] = "no pipeline_version block recorded"
    else:
        for k in ("version", "git_sha", "mcam_version"):
            if recorded.get(k) != current.get(k):
                drift[k] = {"recorded": recorded.get(k), "current": current.get(k)}
        rec_models = recorded.get("models", {}) or {}
        cur_models = current.get("models", {}) or {}
        for k in set(rec_models) | set(cur_models):
            r, c = rec_models.get(k), cur_models.get(k)
            if r != c:
                # Don't warn if probe is now failing (current=None) but old value was known
                # — that's a probe failure, not drift. Still report it so the user knows.
                drift.setdefault("models", {})[k] = {"recorded": r, "current": c}
    return {"recorded": recorded, "current": current, "drift": drift}


# ---------- CLI ----------


def _cli_capture(args):
    block = capture(args.set_dir, force=args.force)
    print(json.dumps(block, indent=2))
    return 0


def _cli_show(args):
    m = mf.load(args.set_dir)
    if not m:
        print(f"no manifest at {args.set_dir}", file=sys.stderr)
        return 2
    block = m.get("pipeline_version")
    if not block:
        print("no pipeline_version block in manifest", file=sys.stderr)
        return 1
    print(json.dumps(block, indent=2))
    return 0


def _cli_current(args):
    print(json.dumps(build_version_block(), indent=2))
    return 0


def _cli_check(args):
    res = check_drift(args.set_dir)
    print(json.dumps(res, indent=2))
    if res["drift"]:
        print("DRIFT detected", file=sys.stderr)
        return 1
    print("OK no drift", file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pipeline version capture / drift check")
    sub = ap.add_subparsers(dest="cmd", required=False)

    sp = sub.add_parser("capture", help="Write pipeline_version into manifest")
    sp.add_argument("set_dir")
    sp.add_argument("--force", action="store_true", help="Overwrite existing block")
    sp.set_defaults(fn=_cli_capture)

    sp = sub.add_parser("show", help="Show recorded pipeline_version block")
    sp.add_argument("set_dir")
    sp.set_defaults(fn=_cli_show)

    sp = sub.add_parser("current", help="Show live version block (no manifest)")
    sp.set_defaults(fn=_cli_current)

    sp = sub.add_parser("check", help="Drift-check recorded vs current")
    sp.add_argument("set_dir")
    sp.set_defaults(fn=_cli_check)

    # Top-level --check shortcut for compatibility with spec.
    ap.add_argument("--check", dest="check_path", help="Shortcut for `check <set-dir>`")

    args = ap.parse_args(argv)
    if args.check_path:
        ns = argparse.Namespace(set_dir=args.check_path)
        return _cli_check(ns)
    if not getattr(args, "fn", None):
        ap.print_help()
        return 2
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
