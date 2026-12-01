#!/usr/bin/env python3
"""Remove cached models that are NOT in the lock file.

Conservative: requires explicit confirmation. ``--dry-run`` (default)
prints the candidate set; ``--yes`` actually deletes.

CLI:
    python -m tools.models.prune                     # dry-run, list candidates
    python -m tools.models.prune --yes               # actually remove
    python -m tools.models.prune --source hf --yes
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys

from tools.models.list import hf_cache_root, list_hf_models, list_ollama_models
from tools.models.lock import LOCK_PATH


def locked_keys() -> dict:
    if not LOCK_PATH.is_file():
        return {}
    data = json.loads(LOCK_PATH.read_text())
    out = {"hf": set(), "ollama": set()}
    for entry in data.get("models", {}).values():
        s = entry.get("source", "")
        if s.startswith("hf:"):
            out["hf"].add(s[3:])
        elif s.startswith("ollama:"):
            out["ollama"].add(s[7:])
    return out


def hf_candidates() -> list[dict]:
    locked = locked_keys().get("hf", set())
    return [m for m in list_hf_models() if m["name"] not in locked]


def ollama_candidates() -> list[dict]:
    locked = locked_keys().get("ollama", set())
    # Strip ":tag" if present in `ollama list` output
    return [
        m for m in list_ollama_models()
        if m["name"].split(":")[0] not in {n.split(":")[0] for n in locked}
        and m["name"] not in locked
    ]


def remove_hf(name: str) -> None:
    root = hf_cache_root()
    if not root:
        return
    folder = "models--" + name.replace("/", "--")
    p = root / folder
    if p.exists():
        shutil.rmtree(p)


def remove_ollama(name: str) -> int:
    try:
        return subprocess.call(["ollama", "rm", name])
    except FileNotFoundError:
        return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prune cached models not in lock")
    ap.add_argument("--source", choices=("hf", "ollama", "all"), default="all")
    ap.add_argument("--yes", action="store_true",
                    help="Actually remove (default is dry-run)")
    args = ap.parse_args(argv)

    if not LOCK_PATH.is_file():
        print(f"no lock file at {LOCK_PATH}; refusing to prune (would remove everything)",
              file=sys.stderr)
        return 2

    candidates: list[tuple[str, dict]] = []
    if args.source in ("hf", "all"):
        for m in hf_candidates():
            candidates.append(("hf", m))
    if args.source in ("ollama", "all"):
        for m in ollama_candidates():
            candidates.append(("ollama", m))

    if not candidates:
        print("nothing to prune; all cached models are locked")
        return 0

    print("Prune candidates (NOT in lock):")
    total_mb = 0.0
    for src, m in candidates:
        sz = m.get("size_mb") or 0
        total_mb += sz
        print(f"  [{src:<6}] {m['name']:<40} {sz:>9.1f} MB")
    print(f"  total: {total_mb:.1f} MB across {len(candidates)} entries")

    if not args.yes:
        print("\n(dry-run; pass --yes to actually remove)")
        return 0

    for src, m in candidates:
        print(f"removing [{src}] {m['name']}")
        if src == "hf":
            remove_hf(m["name"])
        elif src == "ollama":
            remove_ollama(m["name"])
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
