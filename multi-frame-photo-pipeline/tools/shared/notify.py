"""User notifications for long-running tasks.

Provides:
    notify(message, level="info") -> Optional[str]
        Emit a desktop notification (notify-send / terminal-notifier) and/or
        append a line to logs/notifications.log. Returns the mechanism used.

    notify_long_task_complete(task, duration_sec, outcome, extra=None)
        Pre-formatted convenience wrapper for pipeline / experiment completion.

Mechanism order (first available wins; all also write to the log):
    1. `notify-send`        Linux desktop (libnotify)
    2. `terminal-notifier`  macOS
    3. logs/notifications.log only

Designed for raw scripts that cannot reach the PushNotification MCP. The
session-level Claude harness still has PushNotification — these helpers
are for `tools/pipeline/run_set.py`, `experiments/harness/runner.py`,
and other subprocess-launched stage scripts.

CLI:
    python -m tools.shared.notify "Session ended"
    python -m tools.shared.notify "Build failed" --level error

Environment knobs:
    MFPP_ROOT       Workspace root (default: /path/to/multi-frame-photo-pipeline)
    MFPP_NOTIFY_DISABLE   If set to "1", suppress desktop notifications
                           (still writes the log line).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(
    os.environ.get("MFPP_ROOT", "/path/to/multi-frame-photo-pipeline")
)
LOG_DIR = WORKSPACE_ROOT / "logs"
LOG_FILE = LOG_DIR / "notifications.log"

VALID_LEVELS = {"info", "success", "warning", "error"}
LEVEL_URGENCY = {
    "info": "normal",
    "success": "normal",
    "warning": "normal",
    "error": "critical",
}


def _now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_log(message: str, level: str) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(f"{_now_iso()}\t{level}\t{message}\n")
    except OSError:
        # Notifications must never fail the calling pipeline.
        pass


def _try_notify_send(message: str, level: str) -> bool:
    if shutil.which("notify-send") is None:
        return False
    urgency = LEVEL_URGENCY.get(level, "normal")
    try:
        subprocess.run(
            [
                "notify-send",
                "--app-name=multi-frame-photo-pipeline",
                f"--urgency={urgency}",
                "multi-frame-photo-pipeline",
                message,
            ],
            check=False,
            timeout=5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _try_terminal_notifier(message: str, level: str) -> bool:
    if shutil.which("terminal-notifier") is None:
        return False
    try:
        subprocess.run(
            [
                "terminal-notifier",
                "-title",
                "multi-frame-photo-pipeline",
                "-message",
                message,
                "-sender",
                "multi-frame-photo-pipeline",
            ],
            check=False,
            timeout=5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def notify(message: str, level: str = "info") -> str | None:
    """Emit a notification. Returns the mechanism used (or 'log' if log-only).

    Never raises. Safe to call from inside any pipeline / harness path.
    """
    if level not in VALID_LEVELS:
        level = "info"
    # Always write the log line first — guarantees a persistent trace.
    try:
        _append_log(message, level)
    except Exception:  # noqa: BLE001
        # Even the log write must not propagate.
        pass

    try:
        if os.environ.get("MFPP_NOTIFY_DISABLE") == "1":
            return "log"
        if _try_notify_send(message, level):
            return "notify-send"
        if _try_terminal_notifier(message, level):
            return "terminal-notifier"
    except Exception:  # noqa: BLE001
        pass
    return "log"


def _fmt_duration(sec: float) -> str:
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    h, rem = divmod(sec, 3600)
    return f"{h}h{rem // 60:02d}m"


def notify_long_task_complete(
    task: str,
    duration_sec: float,
    outcome: str = "ok",
    extra: str | None = None,
) -> str | None:
    """Convenience wrapper for pipeline / experiment completion.

    outcome: 'ok' | 'fail' | string verdict.
    extra:   optional one-line follow-on (e.g. path to output).
    """
    lvl = "success" if outcome.lower() == "ok" else "error"
    parts = [f"{task} done in {_fmt_duration(duration_sec)} ({outcome})"]
    if extra:
        parts.append(extra)
    return notify(" — ".join(parts), level=lvl)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Emit a desktop notification + log line.",
    )
    ap.add_argument("message", nargs="+", help="Notification message")
    ap.add_argument(
        "--level", default="info", choices=sorted(VALID_LEVELS),
    )
    args = ap.parse_args(argv)
    msg = " ".join(args.message)
    used = notify(msg, level=args.level)
    print(f"{used or 'log'}: {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
