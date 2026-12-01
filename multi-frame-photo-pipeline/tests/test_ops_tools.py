"""Tests for the operational tooling: perf, models.

These are unit tests with their own tmp dirs — they do not depend on the
demo set and do not write into data/perf_log.jsonl or data/models/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


# ---------------- perf ----------------


def test_perf_stage_tracker_writes_record(tmp_path):
    from tools.perf.record import StageTracker

    log = tmp_path / "perf_log.jsonl"
    t = StageTracker("s1", "piece1", "set1", log_path=log)
    t.start()
    time.sleep(0.05)
    rec = t.stop()
    assert rec["stage"] == "s1"
    assert rec["status"] == "complete"
    assert rec["duration_sec"] >= 0.04
    text = log.read_text().strip()
    assert json.loads(text)["stage"] == "s1"


def test_perf_report_aggregates(tmp_path):
    from tools.perf.report import aggregate, compare

    records = [
        {"stage": "s1", "status": "complete", "duration_sec": 10.0, "peak_rss_mb": 100},
        {"stage": "s1", "status": "complete", "duration_sec": 20.0, "peak_rss_mb": 200},
        {"stage": "s1", "status": "complete", "duration_sec": 30.0, "peak_rss_mb": 300},
        {"stage": "s2", "status": "failed", "duration_sec": 5.0},
        {"stage": "s2", "status": "complete", "duration_sec": 5.0},
    ]
    agg = aggregate(records)
    assert agg["s1"]["n"] == 3
    assert agg["s1"]["p50_sec"] == 20.0
    assert agg["s2"]["n"] == 1  # failed excluded


def test_perf_report_flags_regression():
    from tools.perf.report import compare

    agg = {"s1": {"n": 3, "p50_sec": 30, "p90_sec": 60, "p99_sec": 60}}
    baselines = {"stages": {"s1": {"p90_sec": 20}}}  # 60 >= 20 * 1.5 -> regression
    rows = compare(agg, baselines)
    assert any(r["stage"] == "s1" and r["flag"] == "REGRESSION" for r in rows)


def test_perf_report_no_baseline_no_flag():
    from tools.perf.report import compare

    agg = {"s1": {"n": 1, "p90_sec": 100}}
    rows = compare(agg, baselines={})
    assert all(r["flag"] == "" for r in rows)


def test_perf_calibrate_build_baselines():
    from tools.perf.calibrate import build_baselines

    records = [
        {"stage": "s1", "status": "complete", "duration_sec": 10.0},
        {"stage": "s1", "status": "complete", "duration_sec": 12.0},
        {"stage": "s1", "status": "failed", "duration_sec": 5.0},
    ]
    out = build_baselines(records)
    assert "s1" in out["stages"]
    assert out["stages"]["s1"]["n"] == 2  # failed excluded


# ---------------- models ----------------


def test_models_lock_show_returns_empty_when_missing(tmp_path, monkeypatch):
    from tools.models import lock

    monkeypatch.setattr(lock, "LOCK_PATH", tmp_path / "manifest.json")
    out = lock.load_lock()
    assert out == {"locked_at": None, "models": {}}


def test_models_lock_add_and_remove(tmp_path, monkeypatch):
    from tools.models import lock

    monkeypatch.setattr(lock, "LOCK_PATH", tmp_path / "manifest.json")
    data = lock.load_lock()
    data["models"]["rmbg"] = {"source": "hf:briaai/RMBG-2.0", "revision": "abc"}
    lock.save_lock(data)
    again = lock.load_lock()
    assert "rmbg" in again["models"]
    assert again["models"]["rmbg"]["revision"] == "abc"
    assert again["locked_at"] is not None


def test_models_check_missing_manifest(tmp_path):
    from tools.models.check import check

    res = check(tmp_path / "does_not_exist.json")
    assert "error" in res


def test_models_check_unknown_source(tmp_path):
    from tools.models.check import check

    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"models": {"foo": {"source": "filesystem:/etc/hosts"}}}))
    res = check(p)
    assert res["results"]["foo"]["status"] == "MISSING"
