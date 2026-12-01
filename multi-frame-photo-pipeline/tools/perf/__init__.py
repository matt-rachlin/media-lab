"""Performance baseline recording + reporting.

Submodules:
  record     — capture wall time + peak RSS + peak GPU + I/O bytes
  report     — aggregate timings, compare against baselines, flag regressions
  calibrate  — refresh data/perf_baselines.json from a demo-set run
"""
