#!/usr/bin/env python3
"""Survey known ML-model cache locations.

Reports per-model: name, source (HF | Ollama | other), size MB, last accessed.
Covers:
  - $HF_HOME or ~/.cache/huggingface/hub  — repos under models--<owner>--<name>
  - ~/.ollama/models                       — ollama digest-named blobs

CLI:
    python -m tools.models.list
    python -m tools.models.list --json
    python -m tools.models.list --source hf
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _dir_size_bytes(p: Path) -> int:
    total = 0
    for child in p.rglob("*"):
        if child.is_file() and not child.is_symlink():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def _max_atime(p: Path) -> float:
    latest = 0.0
    for child in p.rglob("*"):
        if child.is_file():
            try:
                latest = max(latest, child.stat().st_atime)
            except OSError:
                pass
    return latest


def hf_cache_root() -> Path | None:
    """Resolve the active HF cache hub directory."""
    candidates = []
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]) / "hub")
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        candidates.append(Path(os.environ["HUGGINGFACE_HUB_CACHE"]))
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    for c in candidates:
        if c.is_dir():
            return c
    return None


def list_hf_models(root: Path | None = None) -> list[dict]:
    root = root or hf_cache_root()
    if not root or not root.is_dir():
        return []
    out = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not child.name.startswith("models--"):
            continue
        # models--owner--name
        rest = child.name[len("models--"):]
        repo_id = rest.replace("--", "/", 1)
        revision = None
        refs_main = child / "refs" / "main"
        if refs_main.is_file():
            try:
                revision = refs_main.read_text().strip()
            except OSError:
                pass
        size = _dir_size_bytes(child)
        atime = _max_atime(child)
        out.append({
            "name": repo_id,
            "source": "hf",
            "path": str(child),
            "revision": revision,
            "size_mb": round(size / (1024 * 1024), 1),
            "last_accessed": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(atime)
            ) if atime else None,
        })
    return out


def list_ollama_models() -> list[dict]:
    out = []
    # Prefer the ollama CLI; fall back to filesystem walk on ~/.ollama.
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=10, check=False
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        result = None

    if result and result.returncode == 0:
        lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
        # Header: NAME ID SIZE MODIFIED
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 4:
                continue
            name = parts[0]
            digest = parts[1]
            # Size is two tokens like '567 MB'; pull the numeric prefix.
            try:
                size_val = float(parts[2])
                size_unit = parts[3].upper()
                if size_unit.startswith("G"):
                    size_mb = round(size_val * 1024, 1)
                elif size_unit.startswith("K"):
                    size_mb = round(size_val / 1024, 1)
                else:
                    size_mb = round(size_val, 1)
            except ValueError:
                size_mb = None
            out.append({
                "name": name,
                "source": "ollama",
                "path": None,
                "revision": digest,
                "size_mb": size_mb,
                "last_accessed": None,
            })
        return out

    # Fallback: walk ~/.ollama/models if the CLI is missing.
    root = Path.home() / ".ollama" / "models"
    if not root.is_dir():
        return out
    manifests = root / "manifests"
    if manifests.is_dir():
        for digest_file in manifests.rglob("*"):
            if digest_file.is_file():
                rel = digest_file.relative_to(manifests)
                out.append({
                    "name": rel.as_posix(),
                    "source": "ollama",
                    "path": str(digest_file),
                    "revision": None,
                    "size_mb": round(digest_file.stat().st_size / (1024 * 1024), 1),
                    "last_accessed": None,
                })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Inventory model caches")
    ap.add_argument("--source", choices=("hf", "ollama", "all"), default="all")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rows: list[dict] = []
    if args.source in ("hf", "all"):
        rows.extend(list_hf_models())
    if args.source in ("ollama", "all"):
        rows.extend(list_ollama_models())

    if args.json:
        print(json.dumps({"models": rows}, indent=2))
        return 0

    if not rows:
        print("no models found in known cache locations")
        return 0
    print(f"{'name':<40} {'src':<7} {'size_mb':>10}  {'rev':<10}  last_accessed")
    print("-" * 90)
    for r in rows:
        rev = (r.get("revision") or "")[:10]
        sz = r.get("size_mb")
        sz_str = f"{sz:>10.1f}" if sz is not None else "         -"
        print(f"{r['name'][:40]:<40} {r['source']:<7} {sz_str}  {rev:<10}  {r.get('last_accessed') or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
