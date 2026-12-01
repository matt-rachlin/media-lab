"""Tests for tools/shared/notify.py."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

import tools.shared.notify as nf


def test_notify_writes_log_when_no_desktop(monkeypatch, tmp_path: Path):
    log_dir = tmp_path / "logs"
    log_file = log_dir / "notifications.log"
    monkeypatch.setattr(nf, "LOG_DIR", log_dir)
    monkeypatch.setattr(nf, "LOG_FILE", log_file)
    # Force both desktop notifiers to be unavailable.
    monkeypatch.setattr(nf.shutil, "which", lambda x: None)
    # Disable any environment opt-out.
    monkeypatch.delenv("MFPP_NOTIFY_DISABLE", raising=False)

    used = nf.notify("hello world", level="info")
    assert used == "log"
    assert log_file.exists()
    contents = log_file.read_text()
    assert "hello world" in contents
    assert "info" in contents


def test_notify_disabled_via_env(monkeypatch, tmp_path: Path):
    log_dir = tmp_path / "logs"
    log_file = log_dir / "notifications.log"
    monkeypatch.setattr(nf, "LOG_DIR", log_dir)
    monkeypatch.setattr(nf, "LOG_FILE", log_file)
    monkeypatch.setenv("MFPP_NOTIFY_DISABLE", "1")
    # Even if notify-send "exists", env var should suppress.
    monkeypatch.setattr(nf.shutil, "which", lambda x: "/usr/bin/notify-send")
    used = nf.notify("quiet please")
    assert used == "log"
    assert log_file.exists()
    assert "quiet please" in log_file.read_text()


def test_notify_long_task_complete_includes_duration(monkeypatch, tmp_path: Path):
    log_dir = tmp_path / "logs"
    log_file = log_dir / "notifications.log"
    monkeypatch.setattr(nf, "LOG_DIR", log_dir)
    monkeypatch.setattr(nf, "LOG_FILE", log_file)
    monkeypatch.setattr(nf.shutil, "which", lambda x: None)
    nf.notify_long_task_complete("piecex/shoot1", 75.0, outcome="ok", extra="stages=01,02")
    contents = log_file.read_text()
    assert "piecex/shoot1" in contents
    assert "1m15s" in contents
    assert "stages=01,02" in contents


def test_notify_never_raises_on_failure(monkeypatch, tmp_path: Path):
    # Even if logging is broken, notify should not raise.
    def boom(*a, **k):
        raise OSError("broken")

    monkeypatch.setattr(nf, "_append_log", boom)
    monkeypatch.setattr(nf.shutil, "which", lambda x: None)
    used = nf.notify("nope")
    # Should still return without exception.
    assert used in (None, "log")
