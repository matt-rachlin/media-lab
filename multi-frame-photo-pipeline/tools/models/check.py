#!/usr/bin/env python3
"""Verify that locked models exist and match the recorded revision/digest.

Reads ``data/models/manifest.json`` (or another path via ``--against``)
and reports per entry:
  OK         entry resolves and revision matches
  DRIFT      entry resolves but revision differs
  MISSING    entry not present in cache at all

Exit codes:
  0 — all OK
  1 — any DRIFT or MISSING
  2 — manifest unreadable

CLI:
    python -m tools.models.check
    python -m tools.models.check --against data/models/manifest.json
    python -m tools.models.check --json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tools.models.list import hf_cache_root
from tools.models.lock import LOCK_PATH


def _resolve_hf(source: str, recorded_rev: str | None) -> dict:
    # source is "hf:owner/repo"
    repo_id = source.split(":", 1)[1]
    root = hf_cache_root()
    if not root:
        return {"status": "MISSING", "reason": "HF cache not found"}
    folder_name = "models--" + repo_id.replace("/", "--")
    repo_dir = root / folder_name
    if not repo_dir.is_dir():
        return {"status": "MISSING", "reason": f"no cache dir at {repo_dir}"}
    refs_main = repo_dir / "refs" / "main"
    actual_rev = None
    if refs_main.is_file():
        actual_rev = refs_main.read_text().strip()
    else:
        snaps = repo_dir / "snapshots"
        if snaps.is_dir():
            children = sorted(snaps.iterdir(), key=lambda c: c.stat().st_mtime, reverse=True)
            if children:
                actual_rev = children[0].name
    if not actual_rev:
        return {"status": "MISSING", "reason": "no revision found in cache"}
    if recorded_rev and actual_rev != recorded_rev:
        return {
            "status": "DRIFT",
            "recorded": recorded_rev,
            "actual": actual_rev,
        }
    return {"status": "OK", "actual": actual_rev}


def _resolve_ollama(source: str, recorded_digest: str | None) -> dict:
    model_name = source.split(":", 1)[1]
    try:
        result = subprocess.run(
            ["ollama", "show", model_name, "--modelfile"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        return {"status": "MISSING", "reason": f"ollama probe failed: {e}"}
    if result.returncode != 0:
        return {
            "status": "MISSING",
            "reason": f"ollama show failed: {result.stderr.strip()[:120]}",
        }
    actual = None
    for line in result.stdout.splitlines():
        s = line.strip()
        if s.upper().startswith("FROM "):
            actual = s[5:].strip()
            break
    if not actual:
        return {"status": "MISSING", "reason": "no FROM line in modelfile"}
    if recorded_digest and actual != recorded_digest:
        return {
            "status": "DRIFT",
            "recorded": recorded_digest,
            "actual": actual,
        }
    return {"status": "OK", "actual": actual}


def check(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        return {"error": f"manifest not found at {manifest_path}"}
    data = json.loads(manifest_path.read_text())
    results = {}
    for key, entry in data.get("models", {}).items():
        source = entry.get("source", "")
        if source.startswith("hf:"):
            recorded = entry.get("revision")
            results[key] = _resolve_hf(source, recorded)
        elif source.startswith("ollama:"):
            recorded = entry.get("digest")
            results[key] = _resolve_ollama(source, recorded)
        else:
            results[key] = {"status": "MISSING", "reason": f"unknown source {source!r}"}
    return {"manifest": str(manifest_path), "results": results}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify locked model revisions")
    ap.add_argument("--against", default=str(LOCK_PATH))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    report = check(Path(args.against))
    if "error" in report:
        print(report["error"], file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"checking against {report['manifest']}")
        for key, res in report["results"].items():
            status = res["status"]
            detail = ""
            if status == "DRIFT":
                detail = f" recorded={res.get('recorded','')[:12]} actual={res.get('actual','')[:12]}"
            elif status == "MISSING":
                detail = f" ({res.get('reason','?')})"
            elif status == "OK":
                detail = f" rev={res.get('actual','')[:12]}"
            print(f"  {status:<8} {key}{detail}")

    has_issues = any(r["status"] != "OK" for r in report["results"].values())
    return 1 if has_issues else 0


if __name__ == "__main__":
    sys.exit(main())
