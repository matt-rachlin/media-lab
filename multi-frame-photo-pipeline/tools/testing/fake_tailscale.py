#!/usr/bin/env python3
"""Fake `tailscale` CLI for cabinet PR-5 / PR-10 tests.

Mocks the slice of `tailscale file cp <path> <target>:` behaviour that the
cabinet taildrop handler relies on (see
`apps/cabinet/backend/app/jobs/handlers/taildrop.py`). The real binary copies
a file to another Tailscale node's Taildrop inbox; for tests we instead drop
a sentinel + write a record line.

Expected argv shape (mirrors the production handler):

    tailscale file cp <abs-source-path> <target>:

We accept any reasonable variant (extra global flags, alternate spellings)
via `parse_known_args` so the contract assertion lives in the production
handler's unit test (`test_taildrop.py`), not here.

Outputs:
  - Creates `$CABINET_FAKE_TAILSCALE_SENTINEL/<basename>` (empty file) so
    Playwright tests can poll for delivery.
  - Appends a JSONL record to `$CABINET_FAKE_TAILSCALE_LOG` (or
    `$TMPDIR/fake_tailscale.jsonl`) with shape
    `{"source": ..., "target": ..., "ts": ...}` for post-hoc audit.

Failure modes:
  - `CABINET_FAKE_TAILSCALE_FAIL=1` → exit 2 with a non-empty stderr line
    (lets tests exercise the failure path without rewriting the handler).

Usage from the E2E orchestrator:

    chmod +x tools/testing/fake_tailscale.py
    export CABINET_FAKE_TAILSCALE=$PWD/tools/testing/fake_tailscale.py
    export CABINET_FAKE_TAILSCALE_SENTINEL=/tmp/cabinet-taildrop-out
    mkdir -p $CABINET_FAKE_TAILSCALE_SENTINEL
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("verb", nargs="?")  # expect "file"
    parser.add_argument("subverb", nargs="?")  # expect "cp"
    parser.add_argument("source", nargs="?")
    parser.add_argument("target", nargs="?")
    args, _rest = parser.parse_known_args(argv)

    if os.environ.get("CABINET_FAKE_TAILSCALE_FAIL") == "1":
        sys.stderr.write("fake_tailscale: simulated failure\n")
        return 2

    if args.verb != "file" or args.subverb != "cp":
        sys.stderr.write(
            f"fake_tailscale: unsupported argv shape "
            f"(verb={args.verb!r} subverb={args.subverb!r})\n"
        )
        return 64

    if not args.source or not args.target:
        sys.stderr.write("fake_tailscale: source and target required\n")
        return 64

    source_path = Path(args.source)
    if not source_path.is_file():
        sys.stderr.write(f"fake_tailscale: source not found: {source_path}\n")
        return 1

    # Target shape is `<name>:` (trailing colon for the Taildrop inbox).
    target = args.target.rstrip(":")

    # Drop a sentinel file the test can poll. Default location is
    # `$TMPDIR/cabinet-taildrop-out/` so the orchestrator can override.
    sentinel_root = Path(
        os.environ.get("CABINET_FAKE_TAILSCALE_SENTINEL")
        or os.path.join(os.environ.get("TMPDIR", "/tmp"), "cabinet-taildrop-out")
    )
    sentinel_root.mkdir(parents=True, exist_ok=True)
    sentinel = sentinel_root / source_path.name
    sentinel.write_bytes(b"")  # zero-byte marker

    # Append an audit record.
    log_path = Path(
        os.environ.get("CABINET_FAKE_TAILSCALE_LOG")
        or os.path.join(os.environ.get("TMPDIR", "/tmp"), "fake_tailscale.jsonl")
    )
    record = {
        "source": str(source_path),
        "target": target,
        "sentinel": str(sentinel),
        "ts": time.time(),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    # Real `tailscale file cp` prints a short progress line; we mimic the
    # success shape so callers that grep stdout don't have to special-case.
    sys.stdout.write(f"Sent {source_path.name} to {target}\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
