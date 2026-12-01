#!/usr/bin/env python3
"""Fake `claude` CLI for cabinet PR-4 / PR-10 tests.

Mimics the slice of `claude -p ... --output-format stream-json
--include-partial-messages` behaviour that the cabinet job runner relies on:

    1. Accepts the spec §6.1 argv shape (we do NOT enforce every flag here —
       the test asserting argv shape lives in test_claude_subprocess.py and
       inspects the Popen args list directly).
    2. Emits a scripted sequence of newline-delimited stream-json frames to
       stdout, sleeping between them so the runner's incremental parse +
       WS-broadcast path is exercised.
    3. Exits with a configurable exit code.

Scenarios live as JSONL files in `tools/testing/fake_claude_scenarios/`:

    success.jsonl    — 9 stage tool_use frames + final assistant_message; exit 0
    failure.jsonl    — 3 stage frames then a python traceback on stderr; exit 2
    timeout.jsonl    — emits a frame and then sleeps forever (runner must SIGTERM)
    cancel.jsonl     — same as timeout (cancel is operator-initiated SIGTERM)
    empty.jsonl      — no frames; immediate exit 0 (degenerate)

Each scenario JSONL entry has shape:
    {"sleep_ms": 50, "stream": "stdout"|"stderr", "frame": <object-or-string>, "exit": <int>?}

If "frame" is an object it is json.dumps()'d before write. If "frame" is a
string it is written verbatim (handy for emitting partial / garbled bytes).
A trailing entry with "exit" sets the process exit code and stops the loop.
A "sleep_forever" key on any entry blocks on a long sleep until SIGTERM.

Usage from a test:

    subprocess.Popen([
        sys.executable, "tools/testing/fake_claude.py",
        "--scenario", "success",
        "-p", "/process-set foo/bar",
        ...  # any other args; we ignore them
    ])

The scenario lookup honours either a bare name (resolved against the
scenarios dir adjacent to this script) or a full path.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


SCENARIO_DIR = Path(__file__).resolve().parent / "fake_claude_scenarios"


def _parse_argv() -> tuple[str, list[str]]:
    """Pull --scenario out; pass everything else through (we ignore it).

    We deliberately use argparse parse_known_args so the same binary can be
    invoked with the real cabinet-job argv (which has many flags we don't
    care about here) and not blow up on unknown args.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--scenario", default="success")
    parser.add_argument(
        "--cabinet-fake-stage-dir",
        default=None,
        help="If set, emit a tool_use frame mid-scenario whose payload "
        "creates this directory — lets tests assert the runner sees the "
        "stage transition.",
    )
    args, rest = parser.parse_known_args()
    return args.scenario, rest


def _resolve_scenario(name: str) -> Path:
    """Look up the scenario file by name or path."""
    p = Path(name)
    if p.is_file():
        return p
    candidate = SCENARIO_DIR / f"{name}.jsonl"
    if candidate.is_file():
        return candidate
    raise SystemExit(f"fake_claude: scenario not found: {name}")


def _emit(entry: dict, *, extra_stage_dir: Path | None) -> None:
    stream_name = entry.get("stream", "stdout")
    stream = sys.stdout if stream_name == "stdout" else sys.stderr
    if "frame" in entry:
        frame = entry["frame"]
        if isinstance(frame, (dict, list)):
            line = json.dumps(frame)
        else:
            line = str(frame)
        # If the caller asked us to drop a sentinel dir at this point, do it
        # synchronously so the test can poll it.
        if extra_stage_dir is not None and entry.get("drop_sentinel", False):
            try:
                extra_stage_dir.mkdir(parents=True, exist_ok=True)
            except Exception:  # noqa: BLE001 — test-only sentinel
                pass
        stream.write(line + "\n")
        stream.flush()


def main() -> None:
    scenario_name, _passthrough_args = _parse_argv()
    scenario_path = _resolve_scenario(scenario_name)

    # If asked, capture the stage-dir sentinel via env so we can drop a file
    # mid-scenario to give tests something concrete to poll.
    sentinel_env = os.environ.get("CABINET_FAKE_CLAUDE_SENTINEL")
    extra_stage_dir = Path(sentinel_env) if sentinel_env else None

    # Be polite about SIGTERM: stop the scripted loop and exit cleanly. The
    # cabinet runner sends SIGTERM-then-SIGKILL on timeout / cancel.
    _stop = {"flag": False}

    def _on_sigterm(signum: int, _frame: object) -> None:
        _stop["flag"] = True
        # Mirror real-Claude behaviour: emit a short JSON note to stderr so
        # the runner can record the cause.
        try:
            sys.stderr.write(
                json.dumps({"type": "signal", "signum": signum}) + "\n"
            )
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)

    exit_code = 0
    with scenario_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw or raw.startswith("//"):
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError as e:
                sys.stderr.write(f"fake_claude: malformed scenario line: {e}\n")
                continue
            if _stop["flag"]:
                exit_code = entry.get("exit_on_signal", 130)
                break
            sleep_ms = int(entry.get("sleep_ms", 0))
            if sleep_ms > 0:
                # break the sleep into short slices so SIGTERM is responsive
                remaining_ms = sleep_ms
                while remaining_ms > 0 and not _stop["flag"]:
                    step = min(50, remaining_ms)
                    time.sleep(step / 1000.0)
                    remaining_ms -= step
            if _stop["flag"]:
                exit_code = entry.get("exit_on_signal", 130)
                break
            _emit(entry, extra_stage_dir=extra_stage_dir)
            if entry.get("sleep_forever", False):
                # Loop until a signal flips the stop flag.
                while not _stop["flag"]:
                    time.sleep(0.05)
                exit_code = entry.get("exit_on_signal", 130)
                break
            if "exit" in entry:
                exit_code = int(entry["exit"])
                break
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
