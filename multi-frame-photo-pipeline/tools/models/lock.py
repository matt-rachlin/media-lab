#!/usr/bin/env python3
"""Pin specific model versions/revisions to data/models/manifest.json.

The lock file is the single source of truth for which models the pipeline
depends on. Stage scripts read it (via tools.models.check) before loading
weights; reproducibility procedures consult it when recreating a piece.

Schema (data/models/manifest.json):

    {
      "locked_at": "2026-05-22T17:00:00Z",
      "models": {
        "rmbg-2.0": {
          "source": "hf:briaai/RMBG-2.0",
          "revision": "abc123def4567...",
          "size_mb": 360
        },
        "birefnet-matting": {
          "source": "hf:ZhengPeng7/BiRefNet-matting",
          "revision": "...",
          "size_mb": 200
        },
        "bge-m3": {
          "source": "ollama:bge-m3",
          "tag": "latest",
          "digest": "...",
          "size_mb": 567
        }
      }
    }

CLI:
    python -m tools.models.lock                 # show current lock
    python -m tools.models.lock add <key> --source <s> [--revision/--digest ...]
    python -m tools.models.lock add-from-cache <key> --repo-id <id>     # HF auto-pin
    python -m tools.models.lock add-from-ollama <key> --model <name>    # ollama auto-pin
    python -m tools.models.lock remove <key>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from tools.models.list import hf_cache_root

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = REPO_ROOT / "data" / "models" / "manifest.json"


def load_lock() -> dict:
    if not LOCK_PATH.is_file():
        return {"locked_at": None, "models": {}}
    return json.loads(LOCK_PATH.read_text())


def save_lock(lock: dict) -> None:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock["locked_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    LOCK_PATH.write_text(json.dumps(lock, indent=2))


def cmd_show(args) -> int:
    lock = load_lock()
    print(json.dumps(lock, indent=2))
    return 0


def cmd_add(args) -> int:
    lock = load_lock()
    entry = {"source": args.source}
    if args.revision:
        entry["revision"] = args.revision
    if args.digest:
        entry["digest"] = args.digest
    if args.tag:
        entry["tag"] = args.tag
    if args.size_mb is not None:
        entry["size_mb"] = args.size_mb
    lock["models"][args.key] = entry
    save_lock(lock)
    print(f"locked {args.key}: {entry}")
    return 0


def cmd_remove(args) -> int:
    lock = load_lock()
    if args.key not in lock["models"]:
        print(f"key not found: {args.key}", file=sys.stderr)
        return 1
    del lock["models"][args.key]
    save_lock(lock)
    print(f"removed {args.key}")
    return 0


def _hf_lookup(repo_id: str) -> dict:
    root = hf_cache_root()
    if not root:
        raise SystemExit("HF cache not found; cannot auto-pin")
    folder_name = "models--" + repo_id.replace("/", "--")
    repo_dir = root / folder_name
    if not repo_dir.is_dir():
        raise SystemExit(f"repo not in HF cache: {repo_dir}")
    revision = None
    refs_main = repo_dir / "refs" / "main"
    if refs_main.is_file():
        revision = refs_main.read_text().strip()
    else:
        snaps = repo_dir / "snapshots"
        if snaps.is_dir():
            children = sorted(snaps.iterdir(), key=lambda c: c.stat().st_mtime, reverse=True)
            if children:
                revision = children[0].name
    size = 0
    for f in repo_dir.rglob("*"):
        if f.is_file() and not f.is_symlink():
            try:
                size += f.stat().st_size
            except OSError:
                pass
    return {
        "source": f"hf:{repo_id}",
        "revision": revision,
        "size_mb": round(size / (1024 * 1024), 1) if size else None,
    }


def cmd_add_from_cache(args) -> int:
    info = _hf_lookup(args.repo_id)
    lock = load_lock()
    lock["models"][args.key] = info
    save_lock(lock)
    print(f"locked {args.key}: {info}")
    return 0


def _ollama_lookup(model_name: str) -> dict:
    try:
        result = subprocess.run(
            ["ollama", "show", model_name, "--modelfile"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        raise SystemExit(f"ollama probe failed: {e}")
    if result.returncode != 0:
        raise SystemExit(f"ollama show {model_name!r} failed: {result.stderr.strip()}")
    digest = None
    for line in result.stdout.splitlines():
        s = line.strip()
        if s.upper().startswith("FROM "):
            digest = s[5:].strip()
            break

    # Get size from `ollama list`.
    size_mb = None
    try:
        result2 = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=5, check=False,
        )
        for line in result2.stdout.splitlines()[1:]:
            parts = line.split()
            if parts and parts[0] == model_name:
                try:
                    size_val = float(parts[2])
                    unit = parts[3].upper()
                    if unit.startswith("G"):
                        size_mb = round(size_val * 1024, 1)
                    else:
                        size_mb = round(size_val, 1)
                except (ValueError, IndexError):
                    pass
                break
    except Exception:  # noqa: BLE001
        pass

    return {
        "source": f"ollama:{model_name}",
        "tag": "latest",
        "digest": digest,
        "size_mb": size_mb,
    }


def cmd_add_from_ollama(args) -> int:
    info = _ollama_lookup(args.model)
    lock = load_lock()
    lock["models"][args.key] = info
    save_lock(lock)
    print(f"locked {args.key}: {info}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Manage model lock file")
    sub = ap.add_subparsers(dest="cmd", required=False)

    sp = sub.add_parser("show", help="Show current lock")
    sp.set_defaults(fn=cmd_show)

    sp = sub.add_parser("add", help="Add an explicit lock entry")
    sp.add_argument("key")
    sp.add_argument("--source", required=True, help="e.g. hf:briaai/RMBG-2.0")
    sp.add_argument("--revision")
    sp.add_argument("--digest")
    sp.add_argument("--tag")
    sp.add_argument("--size-mb", type=float)
    sp.set_defaults(fn=cmd_add)

    sp = sub.add_parser("remove", help="Remove a lock entry")
    sp.add_argument("key")
    sp.set_defaults(fn=cmd_remove)

    sp = sub.add_parser("add-from-cache",
                        help="Auto-detect HF cache revision and lock")
    sp.add_argument("key")
    sp.add_argument("--repo-id", required=True)
    sp.set_defaults(fn=cmd_add_from_cache)

    sp = sub.add_parser("add-from-ollama",
                        help="Probe ollama for digest and lock")
    sp.add_argument("key")
    sp.add_argument("--model", required=True)
    sp.set_defaults(fn=cmd_add_from_ollama)

    args = ap.parse_args(argv)
    if not getattr(args, "fn", None):
        return cmd_show(args)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
