#!/usr/bin/env python3
"""Canonical QC layer for BR-N outputs.

Computes no-reference IQA scores (TOPIQ-NR, LIQE, optionally MANIQA) on a
finished BR<N> image and, if a previous user-approved baseline is supplied,
classifies the delta as REGRESSION / IMPROVEMENT / WITHIN_NOISE using a
3-sigma rule (per `research/findings/per_agent_2026_05/A10_qa_performance.md`
Finding 3).

NR-IQA scores on glass-art macro are out-of-distribution and **must be used
as relative comparators, not as absolute gates** (A10 Finding 1). With no
baseline, this script records the scores and returns PASS.

CLI:
    python -m pipelines.qc_check \\
        --image <path> \\
        --stage <stage-id> \\
        --br <BR-label> \\
        --manifest <manifest.json> \\
        [--baseline <previous-BR-image>] \\
        [--metrics topiq,liqe[,maniqa]] \\
        [--include-evoquality] \\
        [--json-out <path>]

Exit codes:
    0  PASS / IMPROVEMENT / WITHIN_NOISE
    1  REGRESSION (gate downstream stages)
    2  Hard failure (image missing, all metrics errored, etc.)

JSON output (always written to logs/qc_<stage>_<br>.json under the set dir,
or to --json-out if provided):
    {
      "timestamp": "2026-05-23T20:00:00Z",
      "image_path": "...",
      "baseline_path": "..." | null,
      "stage": "09_output",
      "br": "BR18",
      "device": "cpu" | "cuda",
      "metrics": {
        "topiq_nr": {"score": 0.72, "model_version": "topiq_nr@pyiqa-0.1.15",
                     "error": null,
                     "baseline_score": 0.71 | null,
                     "delta": 0.01 | null,
                     "sigma": 0.04,
                     "per_metric_verdict": "WITHIN_NOISE" | ...},
        ...
      },
      "verdict": "PASS" | "IMPROVEMENT" | "WITHIN_NOISE" | "REGRESSION",
      "verdict_reason": "..."
    }

The manifest update (`stages.<stage>.qc`) mirrors the JSON top-level fields
minus the heavy `metrics` dict (kept compact: just verdict, reason, scores).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any

# Per-metric sigma starting points. A10 Finding 3 — pending the noise-floor
# calibration experiment, treat these as defaults. Update from data when the
# experimenter delivers measured per-metric variance on the reference corpus.
METRIC_NOISE_SIGMA: dict[str, float] = {
    "topiq_nr": 0.04,
    "liqe": 0.05,
    "maniqa": 0.03,
    # Tenengrad ranges roughly 10-200 on this workspace's macro shots; a 5.0
    # sigma is a generous starting floor (~10% of typical 50). Tune from data
    # once the noise-floor calibration experiment runs.
    "tenengrad": 5.0,
    "tenengrad_subject": 5.0,
}

# Higher-is-better for all currently supported metrics. Encoded so future
# lower-is-better additions (NIQE, BRISQUE) compose without special-casing.
METRIC_DIRECTION: dict[str, int] = {
    "topiq_nr": +1,
    "liqe": +1,
    "maniqa": +1,
    "tenengrad": +1,
    "tenengrad_subject": +1,
}

# CLI metric aliases → canonical metric names. Pyiqa-backed metrics share
# their canonical name with pyiqa; local metrics live in LOCAL_METRICS.
METRIC_ALIASES: dict[str, str] = {
    "topiq": "topiq_nr",
    "topiq_nr": "topiq_nr",
    "liqe": "liqe",
    "maniqa": "maniqa",
    "tenengrad": "tenengrad",
    "tenengrad_subject": "tenengrad_subject",
}

DEFAULT_METRICS: tuple[str, ...] = ("topiq_nr", "liqe")

# Non-pyiqa metrics computed from the workspace's shared metric module. Listed
# separately so the model-cache and tensor pipeline can skip them.
LOCAL_METRICS: frozenset[str] = frozenset({"tenengrad", "tenengrad_subject"})

_log = logging.getLogger("pipelines.qc_check")

# Module-level lazy cache for pyiqa metric objects. Loading TOPIQ + LIQE costs
# ~5-10 s each; repeated invocations within the same Python process must reuse
# the loaded weights. Keyed on (metric_name, device). Reset for tests via
# ``_reset_metric_cache()``.
_METRIC_CACHE: dict[tuple[str, str], Any] = {}


def _reset_metric_cache() -> None:
    """Drop all cached pyiqa metrics. Test helper."""
    _METRIC_CACHE.clear()


def _resolve_device(device: str | None = None) -> str:
    """Resolve the torch device.

    Precedence: explicit ``device`` arg > ``MFPP_QC_DEVICE`` env var >
    cuda auto-detect > cpu.
    """
    if device is not None:
        return device
    env_device = os.environ.get("MFPP_QC_DEVICE")
    if env_device:
        return env_device.strip().lower()
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Pure-math verdict computation (unit/property-testable, no torch dependency).
# ---------------------------------------------------------------------------


def per_metric_verdict(
    delta: float | None,
    sigma: float,
    direction: int = +1,
) -> str:
    """Classify a single-metric delta against its noise sigma.

    Parameters
    ----------
    delta
        Current score minus baseline score, or None (metric errored / no
        baseline).
    sigma
        Per-metric noise sigma; must be positive and finite.
    direction
        +1 for higher-is-better metrics, -1 for lower-is-better. Internally
        the delta is multiplied by direction so a positive normalized delta
        always means "improvement".

    Returns
    -------
    str
        One of: ``WITHIN_NOISE``, ``IMPROVEMENT``, ``REGRESSION``, ``UNKNOWN``
        (delta is None).
    """
    if delta is None:
        return "UNKNOWN"
    if not (sigma > 0):
        # Defensive: a non-positive sigma cannot define a threshold.
        return "UNKNOWN"
    normalized = delta * direction
    threshold = 3.0 * sigma
    if abs(normalized) < threshold:
        return "WITHIN_NOISE"
    if normalized >= threshold:
        return "IMPROVEMENT"
    return "REGRESSION"


def verdict_from_deltas(
    deltas: dict[str, float | None],
    sigmas: dict[str, float],
    directions: dict[str, int] | None = None,
) -> tuple[str, str]:
    """Combine per-metric deltas into an overall verdict + human-readable reason.

    Resolution policy:
      - Any per-metric REGRESSION → overall REGRESSION.
      - Else any per-metric IMPROVEMENT → overall IMPROVEMENT.
      - Else if at least one metric had a numeric delta → WITHIN_NOISE.
      - Else (no usable metrics) → PASS (treat as absent baseline).
    """
    directions = directions or {k: METRIC_DIRECTION.get(k, +1) for k in deltas}
    per_metric: dict[str, str] = {}
    for name, delta in deltas.items():
        sigma = sigmas.get(name)
        direction = directions.get(name, +1)
        if sigma is None:
            per_metric[name] = "UNKNOWN"
            continue
        per_metric[name] = per_metric_verdict(delta, sigma, direction)

    if any(v == "REGRESSION" for v in per_metric.values()):
        regressed = [k for k, v in per_metric.items() if v == "REGRESSION"]
        return "REGRESSION", f"metrics regressed: {', '.join(regressed)}"
    if any(v == "IMPROVEMENT" for v in per_metric.values()):
        improved = [k for k, v in per_metric.items() if v == "IMPROVEMENT"]
        return "IMPROVEMENT", f"metrics improved: {', '.join(improved)}"
    if any(v == "WITHIN_NOISE" for v in per_metric.values()):
        return (
            "WITHIN_NOISE",
            "all metrics within +/-3 sigma of baseline",
        )
    return "PASS", "no usable metric deltas (no baseline or all errored)"


# ---------------------------------------------------------------------------
# Metric runner (lazy torch import).
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_metrics(spec: str | list[str] | None) -> list[str]:
    """Normalize a comma- or list-spec into canonical pyiqa names."""
    if spec is None:
        return list(DEFAULT_METRICS)
    if isinstance(spec, str):
        tokens = [t.strip() for t in spec.split(",") if t.strip()]
    else:
        tokens = [t.strip() for t in spec if t and t.strip()]
    resolved: list[str] = []
    for t in tokens:
        canonical = METRIC_ALIASES.get(t.lower())
        if canonical is None:
            raise ValueError(f"unknown metric: {t!r}. valid: {sorted(METRIC_ALIASES)}")
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def _read_bgr(path: Path) -> Any:
    """Read an image as BGR uint8 using the shared IO helper."""
    from tools.shared.io import read_image

    return read_image(path)


def _bgr_to_tensor(bgr: Any, device: str) -> Any:
    """Convert BGR uint8 numpy → (1,3,H,W) float32 tensor in [0,1] on device."""
    import cv2
    import numpy as np
    import torch

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def _get_or_build_metric(metric_name: str, device: str) -> Any:
    """Fetch a pyiqa metric from the module cache, building it on first miss.

    Build failures propagate to the caller (`_score_one`) so the per-metric
    try/except can downgrade them to ``{score: null, error: ...}``. We do NOT
    cache failed builds — the next call gets another chance (which is what we
    want, e.g., if a model download eventually succeeds).
    """
    key = (metric_name, device)
    cached = _METRIC_CACHE.get(key)
    if cached is not None:
        return cached
    import pyiqa

    metric = pyiqa.create_metric(metric_name, device=device, as_loss=False)
    _METRIC_CACHE[key] = metric
    return metric


def _score_one(
    metric_name: str,
    tensor: Any,
    device: str,
    pyiqa_version: str,
) -> dict[str, Any]:
    """Build and run one pyiqa metric. Returns {score, model_version, error}.

    Uses the module-level metric cache so repeated calls within a single
    process do not reload the model weights.
    """
    try:
        metric = _get_or_build_metric(metric_name, device)
        value = float(metric(tensor).item())
        return {
            "score": value,
            "model_version": f"{metric_name}@pyiqa-{pyiqa_version}",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — never crash the QC run
        _log.warning("metric %s failed: %s", metric_name, exc)
        return {
            "score": None,
            "model_version": f"{metric_name}@pyiqa-{pyiqa_version}",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _score_tenengrad(
    bgr: Any,
    mask: Any | None,
    name: str,
) -> dict[str, Any]:
    """Compute Tenengrad sharpness inside an optional mask. Workspace-trusted.

    Reuses ``tools.shared.metrics.tenengrad`` per workspace policy (do not
    reimplement core metrics). Returns the same ``{score, model_version, error}``
    shape as the pyiqa metrics so downstream code is uniform.
    """
    try:
        from tools.shared.metrics import tenengrad

        value = float(tenengrad(bgr, mask=mask))
        return {
            "score": value,
            "model_version": f"{name}@tools.shared.metrics",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        _log.warning("metric %s failed: %s", name, exc)
        return {
            "score": None,
            "model_version": f"{name}@tools.shared.metrics",
            "error": f"{type(exc).__name__}: {exc}",
        }


def score_image(
    image_path: Path,
    metric_names: list[str],
    *,
    device: str | None = None,
    silhouette_mask: Any | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Score an image with the given metrics.

    Supports two metric families:
      * pyiqa NR-IQA metrics (``topiq_nr``, ``liqe``, ``maniqa``, ...)
      * local workspace metrics (``tenengrad``, ``tenengrad_subject``) computed
        via ``tools.shared.metrics`` — no torch model load.

    ``tenengrad_subject`` requires ``silhouette_mask`` (uint8 binary, H×W); if
    absent it errors with a clear message rather than silently falling back to
    full-frame Tenengrad.

    Returns
    -------
    (results, device)
        ``results`` is ``{metric_name: {score, model_version, error}}``.
        ``device`` is the actual torch device used (``"cuda"`` or ``"cpu"``).
    """
    device = _resolve_device(device)

    bgr = _read_bgr(image_path)

    # Lazy: only import pyiqa / torch if a remote metric was requested.
    needs_pyiqa = any(n not in LOCAL_METRICS for n in metric_names)
    pyiqa_version = "unused"
    tensor: Any = None
    if needs_pyiqa:
        import pyiqa

        pyiqa_version = getattr(pyiqa, "__version__", "unknown")
        tensor = _bgr_to_tensor(bgr, device)

    results: dict[str, dict[str, Any]] = {}
    for name in metric_names:
        if name == "tenengrad":
            results[name] = _score_tenengrad(bgr, None, name)
        elif name == "tenengrad_subject":
            if silhouette_mask is None:
                results[name] = {
                    "score": None,
                    "model_version": f"{name}@tools.shared.metrics",
                    "error": "ValueError: silhouette_mask required for tenengrad_subject",
                }
            else:
                results[name] = _score_tenengrad(bgr, silhouette_mask, name)
        else:
            results[name] = _score_one(name, tensor, device, pyiqa_version)
    return results, device


# ---------------------------------------------------------------------------
# --set-dir auto-discovery helpers.
# ---------------------------------------------------------------------------


# Per-stage BR label preferences, in priority order. Set-dir auto-discovery
# looks for the first matching label per stage. Stage 6 (per-feature layers)
# is intentionally absent — a single stage emits one layer per feature so
# auto-discovery is ambiguous; caller must pass --image explicitly.
STAGE_BR_PREFERENCE: dict[str, tuple[str, ...]] = {
    "05_base_composite": ("BR9",),
    "07_merge_layers": ("BR17",),
    "08_final_grade": ("BR18",),
    "09_output": ("BR18", "BR17"),
}

# Map short --stage tokens (05/06/07/09) to canonical stage ids.
STAGE_SHORT_ALIASES: dict[str, str] = {
    "05": "05_base_composite",
    "06": "06_feature_layer",
    "07": "07_merge_layers",
    "08": "08_final_grade",
    "09": "09_output",
}

_BR_NUMBER_RE = re.compile(r"BR(\d+)", re.IGNORECASE)


def _canonical_stage(stage: str) -> str:
    """Map a short stage alias to its canonical id; passthrough if already canonical."""
    return STAGE_SHORT_ALIASES.get(stage, stage)


def _infer_br_from_path(image_path: Path) -> str:
    """Pull the highest-BR token from a filename (e.g. ``BR18``).

    Falls back to ``BR?`` if no token is found — callers can override.
    """
    match = _BR_NUMBER_RE.search(image_path.name)
    if not match:
        return "BR?"
    return f"BR{int(match.group(1))}"


def _resolve_set_dir(set_dir_token: Path) -> Path:
    """Resolve a ``--set-dir`` token to an absolute set directory.

    Accepts:
      * absolute path to a set dir,
      * relative path of form ``pieces/<piece>/<set>`` or ``<piece>/<set>``,
        resolved against the workspace root (parent of ``pipelines/``).
    """
    if set_dir_token.is_absolute() and set_dir_token.exists():
        return set_dir_token
    if set_dir_token.exists():
        return set_dir_token.resolve()
    # Try workspace-relative resolution.
    workspace = Path(__file__).resolve().parents[1]
    for candidate in (
        workspace / set_dir_token,
        workspace / "pieces" / set_dir_token,
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"could not resolve --set-dir {set_dir_token!r}; tried "
        f"{set_dir_token}, {workspace / set_dir_token}, "
        f"{workspace / 'pieces' / set_dir_token}"
    )


def _discover_image_for_stage(set_dir: Path, stage: str) -> tuple[Path, str]:
    """Find the latest BR image in ``set_dir/final/`` for ``stage``.

    Strategy:
      1. Honor STAGE_BR_PREFERENCE if defined for this stage; use the first
         matching ``BR<N>`` label whose ``*.png`` or ``*.tif`` exists.
      2. Otherwise fall back to "max BR number among final/*.png".
      3. Raise FileNotFoundError with a clear message if nothing is found.
    """
    final_dir = set_dir / "final"
    if not final_dir.is_dir():
        # Some legacy datasets used final_best/.
        legacy = set_dir / "final_best"
        if legacy.is_dir():
            final_dir = legacy
        else:
            raise FileNotFoundError(f"no final/ (or final_best/) directory in {set_dir}")

    preferred_labels = STAGE_BR_PREFERENCE.get(stage, ())
    candidates: list[Path] = sorted(final_dir.glob("*.png")) + sorted(final_dir.glob("*.tif"))
    if not candidates:
        raise FileNotFoundError(f"no .png/.tif under {final_dir}")

    # Try preferred labels first.
    for label in preferred_labels:
        for c in candidates:
            if label.lower() in c.name.lower():
                return c, label

    # Fall back: pick the candidate with the highest BR number.
    best: tuple[int, Path] | None = None
    for c in candidates:
        m = _BR_NUMBER_RE.search(c.name)
        if not m:
            continue
        n = int(m.group(1))
        if best is None or n > best[0]:
            best = (n, c)
    if best is not None:
        return best[1], f"BR{best[0]}"

    # Last resort: the first candidate, with BR? label.
    return candidates[0], "BR?"


def _load_silhouette_mask(set_dir: Path) -> Any | None:
    """Attempt to load the union/base silhouette mask for ``tenengrad_subject``.

    Probes a small list of conventional locations; returns ``None`` if none
    exist (callers handle the None — tenengrad_subject becomes an error
    metric, full-frame Tenengrad still runs).
    """
    candidates = [
        set_dir / "masks" / "2x" / "silhouette.png",
        set_dir / "masks" / "silhouette.png",
        set_dir / "masks" / "2x" / "subject.png",
        set_dir / "masks" / "subject.png",
    ]
    for p in candidates:
        if p.exists():
            try:
                import cv2

                mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                return mask
            except Exception as exc:  # noqa: BLE001
                _log.warning("failed to load silhouette %s: %s", p, exc)
                continue
    return None


# ---------------------------------------------------------------------------
# Manifest update.
# ---------------------------------------------------------------------------


def _update_manifest(
    manifest_path: Path,
    stage: str,
    payload: dict[str, Any],
) -> None:
    """Write the QC verdict into ``stages.<stage>`` on the canonical manifest.

    Writes two entries:

    * ``stages.<stage>.qc`` — the latest result, overwritten on each rerun
      (idempotent for the *latest* QC pass).
    * ``stages.<stage>.qc_history[]`` — append-only log; one entry per call.
      Mirrors the compact payload and adds the JSON path so a reviewer can
      retrieve the full record.

    The piece-level ``manifest.version_log`` is reserved for BR-bump events
    per ``docs/sops/photography/feedback_iteration.md`` and is *not* touched
    here. See ``docs/rfc/qc_check_supplement.md`` for the rationale.
    """
    from tools.shared.manifest import load_manifest, save_manifest

    set_dir = manifest_path.parent
    manifest = load_manifest(set_dir)
    stages = manifest.setdefault("stages", {})
    stage_block = stages.setdefault(stage, {})
    # Preserve any existing stage status/outputs; the qc block sits beside them.
    stage_block["qc"] = payload
    history = stage_block.setdefault("qc_history", [])
    if isinstance(history, list):
        history.append(
            {
                "timestamp": payload.get("timestamp"),
                "br": payload.get("br"),
                "verdict": payload.get("verdict"),
                "verdict_reason": payload.get("verdict_reason"),
                "json_path": payload.get("json_path"),
                "baseline_path": payload.get("baseline_path"),
            }
        )
    save_manifest(set_dir, manifest)


def _compact_payload_for_manifest(
    full_payload: dict[str, Any],
) -> dict[str, Any]:
    """Strip heavy fields (per-metric model versions, errors) for manifest storage."""
    metrics_compact = {}
    for name, m in full_payload.get("metrics", {}).items():
        metrics_compact[name] = {
            "score": m.get("score"),
            "delta": m.get("delta"),
            "per_metric_verdict": m.get("per_metric_verdict"),
        }
    return {
        "timestamp": full_payload["timestamp"],
        "stage": full_payload["stage"],
        "br": full_payload["br"],
        "verdict": full_payload["verdict"],
        "verdict_reason": full_payload["verdict_reason"],
        "baseline_path": full_payload.get("baseline_path"),
        "json_path": full_payload.get("json_path"),
        "metrics": metrics_compact,
    }


# ---------------------------------------------------------------------------
# Top-level run.
# ---------------------------------------------------------------------------


def run_qc(
    image_path: Path,
    stage: str,
    br: str,
    *,
    manifest_path: Path | None = None,
    baseline_path: Path | None = None,
    metrics: list[str] | None = None,
    include_evoquality: bool = False,
    json_out: Path | None = None,
    sigmas: dict[str, float] | None = None,
    silhouette_mask: Any | None = None,
) -> dict[str, Any]:
    """Run the full QC layer. Returns the payload that was written to JSON.

    ``silhouette_mask`` (uint8 H×W binary) feeds the ``tenengrad_subject``
    metric when present; if absent and ``tenengrad_subject`` is requested,
    that single metric errors out with a clear message.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")
    metrics = metrics or list(DEFAULT_METRICS)
    sigmas = sigmas or dict(METRIC_NOISE_SIGMA)

    from tools.shared.notify import notify

    notify(f"qc_check: scoring {image_path.name} ({stage}/{br})", level="info")
    _log.info("scoring %s with metrics=%s", image_path, metrics)

    current, device = score_image(image_path, metrics, silhouette_mask=silhouette_mask)

    baseline_results: dict[str, dict[str, Any]] = {}
    if baseline_path is not None:
        if not baseline_path.exists():
            raise FileNotFoundError(f"baseline not found: {baseline_path}")
        _log.info("baseline %s", baseline_path)
        baseline_results, _ = score_image(
            baseline_path,
            metrics,
            device=device,
            silhouette_mask=silhouette_mask,
        )

    metrics_out: dict[str, dict[str, Any]] = {}
    deltas: dict[str, float | None] = {}
    for name in metrics:
        cur = current.get(name, {})
        base = baseline_results.get(name, {}) if baseline_path else {}
        cur_score = cur.get("score")
        base_score = base.get("score")
        delta: float | None
        if baseline_path is None or cur_score is None or base_score is None:
            delta = None
        else:
            delta = cur_score - base_score
        sigma = sigmas.get(name, METRIC_NOISE_SIGMA.get(name, 0.05))
        direction = METRIC_DIRECTION.get(name, +1)
        pmv = per_metric_verdict(delta, sigma, direction)
        metrics_out[name] = {
            "score": cur_score,
            "baseline_score": base_score if baseline_path else None,
            "delta": delta,
            "sigma": sigma,
            "direction": direction,
            "per_metric_verdict": pmv,
            "model_version": cur.get("model_version"),
            "error": cur.get("error"),
        }
        deltas[name] = delta

    # EvoQuality is deferred; record placeholder if requested.
    if include_evoquality:
        metrics_out["evoquality"] = {
            "score": None,
            "baseline_score": None,
            "delta": None,
            "sigma": None,
            "direction": +1,
            "per_metric_verdict": "UNKNOWN",
            "model_version": "evoquality@deferred",
            "error": "not_implemented (A10 Finding 1)",
        }
        # do not include in deltas dict — verdict logic ignores it.

    if baseline_path is None:
        verdict, reason = "PASS", "no baseline provided; scores recorded only"
    elif all(d is None for d in deltas.values()):
        verdict, reason = "PASS", "baseline supplied but all metrics errored"
    else:
        # Filter to metrics with valid deltas; UNKNOWN cells don't affect verdict.
        live_deltas = {k: v for k, v in deltas.items() if v is not None}
        live_sigmas = {k: sigmas.get(k, METRIC_NOISE_SIGMA.get(k, 0.05)) for k in live_deltas}
        live_dirs = {k: METRIC_DIRECTION.get(k, +1) for k in live_deltas}
        verdict, reason = verdict_from_deltas(live_deltas, live_sigmas, live_dirs)

    payload: dict[str, Any] = {
        "timestamp": _now_iso(),
        "image_path": str(image_path),
        "baseline_path": str(baseline_path) if baseline_path else None,
        "stage": stage,
        "br": br,
        "device": device,
        "metrics": metrics_out,
        "verdict": verdict,
        "verdict_reason": reason,
    }

    # Resolve the JSON output path.
    if json_out is None:
        # Derive from the manifest if available; else drop next to the image.
        if manifest_path is not None:
            logs_dir = manifest_path.parent / "logs"
        else:
            logs_dir = image_path.parent / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        json_out = logs_dir / f"qc_{stage}_{br}.json"
    else:
        json_out.parent.mkdir(parents=True, exist_ok=True)

    payload["json_path"] = str(json_out)
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log.info("wrote %s (verdict=%s)", json_out, verdict)
    notify(
        f"qc_check: {br} {verdict} — {reason}",
        level="error" if verdict == "REGRESSION" else "info",
    )

    if manifest_path is not None:
        try:
            _update_manifest(
                manifest_path,
                stage,
                _compact_payload_for_manifest(payload),
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("manifest update failed: %s", exc)
            payload["manifest_update_error"] = f"{type(exc).__name__}: {exc}"

    return payload


def run_qc_for_set_dir(
    set_dir: Path,
    stage: str,
    *,
    baseline_path: Path | None = None,
    metrics: list[str] | None = None,
    include_evoquality: bool = False,
    sigmas: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Auto-discovery entrypoint: locate the BR image + silhouette inside a set dir."""
    set_dir = _resolve_set_dir(set_dir)
    canonical = _canonical_stage(stage)
    image_path, br = _discover_image_for_stage(set_dir, canonical)
    manifest_path = set_dir / "manifest.json"
    if not manifest_path.exists():
        manifest_path_for_run: Path | None = None
        _log.warning("no manifest.json at %s; manifest update skipped", set_dir)
    else:
        manifest_path_for_run = manifest_path

    silhouette = _load_silhouette_mask(set_dir)
    requested_metrics = metrics or list(DEFAULT_METRICS)
    # Tenengrad metrics auto-add when set-dir is used (matches spec's tabular output).
    auto_metrics = ["tenengrad"]
    if silhouette is not None:
        auto_metrics.append("tenengrad_subject")
    full_metrics = requested_metrics + [m for m in auto_metrics if m not in requested_metrics]

    return run_qc(
        image_path=image_path,
        stage=canonical,
        br=br,
        manifest_path=manifest_path_for_run,
        baseline_path=baseline_path,
        metrics=full_metrics,
        include_evoquality=include_evoquality,
        sigmas=sigmas,
        silhouette_mask=silhouette,
    )


def _write_crash_log(
    stage: str,
    br: str,
    set_dir: Path | None,
    image_path: Path | None,
    exc: BaseException,
) -> Path | None:
    """Persist a traceback to ``logs/qc_<stage>_<br>.log`` for forensic review.

    Best-effort: returns the path on success, ``None`` if even the log write
    fails (in which case the original exception is still propagated by the
    caller).
    """
    try:
        if set_dir is not None:
            logs_dir = set_dir / "logs"
        elif image_path is not None:
            logs_dir = image_path.parent / "logs"
        else:
            return None
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"qc_{stage}_{br}.log"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{_now_iso()}] qc_check crashed: {type(exc).__name__}: {exc}\n")
            f.write(traceback.format_exc())
            f.write("\n")
        return log_path
    except Exception:  # noqa: BLE001 — never crash inside crash-logging
        return None


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipelines.qc_check",
        description=(
            "Canonical QC layer: TOPIQ-NR + LIQE (+ optional MANIQA) "
            "NR-IQA scoring with 3-sigma regression check against a baseline. "
            "Tenengrad sharpness baseline (full-frame + subject-masked) is "
            "computed automatically in --set-dir mode."
        ),
    )
    # --image and --set-dir are alternative entry points. Argparse can't
    # express a mutually-exclusive *required* group cleanly when both sides
    # have side-arguments (br, stage), so the constraint is enforced in main().
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="path to a single image to QC (TIF/PNG/JPG). Mutually exclusive with --set-dir.",
    )
    parser.add_argument(
        "--set-dir",
        type=Path,
        default=None,
        help=(
            "set directory under pieces/<piece>/<set>. Auto-discovers the "
            "latest BR image for --stage and an optional silhouette mask. "
            "Mutually exclusive with --image."
        ),
    )
    parser.add_argument(
        "--stage",
        required=True,
        help=(
            "stage id, e.g. 05_base_composite, 09_output. Short aliases accepted: 05/06/07/08/09."
        ),
    )
    parser.add_argument(
        "--br",
        default=None,
        help=(
            "BR label, e.g. BR9, BR17, BR18. Required with --image; "
            "inferred from filename in --set-dir mode."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json to update with stages.<stage>.qc (optional, --image only).",
    )
    parser.add_argument(
        "--baseline",
        "--reference",
        dest="baseline",
        type=Path,
        default=None,
        help="previous BR image to compare against (optional). --reference is an alias.",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help=(
            "comma-separated list (default: topiq,liqe). Valid: "
            "topiq, liqe, maniqa, tenengrad, tenengrad_subject."
        ),
    )
    parser.add_argument(
        "--include-evoquality",
        action="store_true",
        help="record an EvoQuality placeholder (deferred per A10).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="explicit JSON path; default logs/qc_<stage>_<br>.json.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="set logging to INFO.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # Mode validation: exactly one of --image, --set-dir must be supplied.
    if args.image is None and args.set_dir is None:
        parser.error("one of --image or --set-dir is required")
    if args.image is not None and args.set_dir is not None:
        parser.error("--image and --set-dir are mutually exclusive")
    if args.image is not None and not args.br:
        parser.error("--br is required with --image (e.g. --br BR18)")

    try:
        metrics = _resolve_metrics(args.metrics)
    except ValueError as exc:
        parser.error(str(exc))

    # Resolve stage early so crash-log path naming is consistent across modes.
    canonical_stage = _canonical_stage(args.stage)
    # Best-effort BR + set_dir for crash logging; refined below.
    crash_br = args.br or "BR?"
    crash_set_dir: Path | None = None
    crash_image: Path | None = args.image

    try:
        if args.set_dir is not None:
            # Refine crash-log targets before we run, so even a crash inside
            # discovery writes somewhere sensible.
            try:
                crash_set_dir = _resolve_set_dir(args.set_dir)
            except FileNotFoundError:
                crash_set_dir = None
            payload = run_qc_for_set_dir(
                set_dir=args.set_dir,
                stage=args.stage,
                baseline_path=args.baseline,
                metrics=metrics,
                include_evoquality=args.include_evoquality,
            )
            crash_br = payload.get("br", crash_br)
        else:
            payload = run_qc(
                image_path=args.image,
                stage=canonical_stage,
                br=args.br,
                manifest_path=args.manifest,
                baseline_path=args.baseline,
                metrics=metrics,
                include_evoquality=args.include_evoquality,
                json_out=args.json_out,
            )
    except FileNotFoundError as exc:
        _log.error("%s", exc)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        _log.exception("qc_check failed: %s", exc)
        crash_log = _write_crash_log(canonical_stage, crash_br, crash_set_dir, crash_image, exc)
        if crash_log is not None:
            print(
                f"error: {type(exc).__name__}: {exc} (traceback: {crash_log})",
                file=sys.stderr,
            )
        else:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    verdict = payload["verdict"]
    print(json.dumps(payload, indent=2))
    return 1 if verdict == "REGRESSION" else 0


if __name__ == "__main__":
    sys.exit(main())
