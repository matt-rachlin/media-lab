#!/usr/bin/env python3
"""Aggregate perf_log.jsonl + flag regressions against baselines.

Inputs:
  data/perf_log.jsonl         — append-only record from tools.perf.record
  data/perf_baselines.json    — committed per-stage baselines (p50, p90, p99)

Output: a markdown-friendly table per stage of recent durations + a
regression flag when current p90 >= (baseline_p90 * regression_factor).

CLI:
    python -m tools.perf.report
    python -m tools.perf.report --since 30d
    python -m tools.perf.report --stage 05_base_composite
    python -m tools.perf.report --json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PERF_LOG = REPO_ROOT / "data" / "perf_log.jsonl"
BASELINES = REPO_ROOT / "data" / "perf_baselines.json"

REGRESSION_FACTOR = 1.5  # current p90 >= baseline p90 * 1.5 => REGRESSION


def parse_since(spec: str) -> float:
    """Parse '30d', '6h', '90m' (or seconds int) into epoch-cutoff."""
    s = spec.strip().lower()
    now = time.time()
    if s.endswith("d"):
        return now - float(s[:-1]) * 86400
    if s.endswith("h"):
        return now - float(s[:-1]) * 3600
    if s.endswith("m"):
        return now - float(s[:-1]) * 60
    if s.endswith("s"):
        return now - float(s[:-1])
    return now - float(s)


def parse_record_ts(rec: dict) -> float:
    ts = rec.get("timestamp", "")
    try:
        return time.mktime(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ"))
    except (ValueError, TypeError):
        return 0.0


def load_records(log_path: Path) -> list[dict]:
    if not log_path.is_file():
        return []
    out: list[dict] = []
    for line in log_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def load_baselines(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[int(k)]
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def aggregate(records: list[dict]) -> dict:
    by_stage: dict[str, list[dict]] = {}
    for r in records:
        if r.get("status") != "complete":
            continue
        dur = r.get("duration_sec")
        if dur is None:
            continue
        by_stage.setdefault(r.get("stage", "?"), []).append(r)
    out = {}
    for stage, rs in by_stage.items():
        durs = [r["duration_sec"] for r in rs]
        rss = [r["peak_rss_mb"] for r in rs if r.get("peak_rss_mb") is not None]
        gpu = [r["peak_gpu_mb"] for r in rs if r.get("peak_gpu_mb") is not None]
        out[stage] = {
            "n": len(rs),
            "p50_sec": percentile(durs, 50),
            "p90_sec": percentile(durs, 90),
            "p99_sec": percentile(durs, 99),
            "rss_p90_mb": percentile(rss, 90) if rss else None,
            "gpu_p90_mb": percentile(gpu, 90) if gpu else None,
        }
    return out


def compare(agg: dict, baselines: dict, factor: float = REGRESSION_FACTOR) -> list[dict]:
    rows = []
    stages = sorted(set(agg) | set(baselines.get("stages", {})))
    for stage in stages:
        cur = agg.get(stage, {})
        base = baselines.get("stages", {}).get(stage, {})
        cur_p90 = cur.get("p90_sec")
        base_p90 = base.get("p90_sec")
        flag = ""
        if cur_p90 is not None and base_p90 is not None:
            if cur_p90 >= base_p90 * factor:
                flag = "REGRESSION"
            elif cur_p90 <= base_p90 * 0.5:
                flag = "IMPROVEMENT"
        rows.append({
            "stage": stage,
            "n": cur.get("n", 0),
            "p50_sec": cur.get("p50_sec"),
            "p90_sec": cur_p90,
            "p99_sec": cur.get("p99_sec"),
            "baseline_p90_sec": base_p90,
            "flag": flag,
        })
    return rows


def render_markdown(rows: list[dict], since_label: str | None) -> str:
    lines = []
    title = "# Performance report"
    if since_label:
        title += f" (since {since_label})"
    lines.append(title)
    lines.append("")
    lines.append("| stage | n | p50s | p90s | p99s | baseline p90s | flag |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for r in rows:
        def fmt(v):
            if v is None:
                return "-"
            return f"{v:.1f}"
        lines.append(
            f"| {r['stage']} | {r['n']} | {fmt(r['p50_sec'])} | "
            f"{fmt(r['p90_sec'])} | {fmt(r['p99_sec'])} | "
            f"{fmt(r['baseline_p90_sec'])} | {r['flag']} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate perf log + flag regressions")
    ap.add_argument("--since", help="e.g. '30d', '6h', '90m'")
    ap.add_argument("--stage", help="Restrict to one stage")
    ap.add_argument("--factor", type=float, default=REGRESSION_FACTOR,
                    help="Regression threshold (current p90 >= baseline p90 * factor)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--log", default=str(PERF_LOG))
    ap.add_argument("--baselines", default=str(BASELINES))
    args = ap.parse_args(argv)

    records = load_records(Path(args.log))
    if args.since:
        cutoff = parse_since(args.since)
        records = [r for r in records if parse_record_ts(r) >= cutoff]
    if args.stage:
        records = [r for r in records if r.get("stage") == args.stage]

    agg = aggregate(records)
    baselines = load_baselines(Path(args.baselines))
    rows = compare(agg, baselines, factor=args.factor)
    if args.stage:
        rows = [r for r in rows if r["stage"] == args.stage]

    if args.json:
        print(json.dumps({"rows": rows, "n_records": len(records)}, indent=2))
    else:
        print(render_markdown(rows, args.since))

    # Exit nonzero if any REGRESSION row.
    return 1 if any(r["flag"] == "REGRESSION" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
