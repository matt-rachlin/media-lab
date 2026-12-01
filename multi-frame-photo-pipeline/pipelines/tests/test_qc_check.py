"""Tests for ``pipelines/qc_check.py``.

Layered:
  * Unit / pure-math: verdict_from_deltas, per_metric_verdict (the heart of
    the regression logic, fully testable without torch).
  * CLI smoke: --help exits 0 without touching torch; missing --image fails
    cleanly.
  * Manifest update: stages.<stage>.qc block lands on a synthetic manifest.
  * Integration (marked @pytest.mark.slow, opt-in): real pyiqa score on a
    tiny synthetic image.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

WORKSPACE = Path(__file__).resolve().parents[2]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from pipelines import qc_check  # noqa: E402

# ---------------------------------------------------------------------------
# Pure-math: per_metric_verdict
# ---------------------------------------------------------------------------


class TestPerMetricVerdict:
    def test_zero_delta_is_within_noise(self):
        assert qc_check.per_metric_verdict(0.0, 0.04) == "WITHIN_NOISE"

    def test_none_delta_is_unknown(self):
        assert qc_check.per_metric_verdict(None, 0.04) == "UNKNOWN"

    def test_just_below_threshold_is_within_noise(self):
        # threshold = 3 * 0.04 = 0.12. delta=0.119 → within.
        assert qc_check.per_metric_verdict(0.119, 0.04) == "WITHIN_NOISE"

    def test_just_above_threshold_positive_is_improvement(self):
        assert qc_check.per_metric_verdict(0.121, 0.04) == "IMPROVEMENT"

    def test_just_above_threshold_negative_is_regression(self):
        assert qc_check.per_metric_verdict(-0.121, 0.04) == "REGRESSION"

    def test_direction_negative_flips_meaning(self):
        # For a lower-is-better metric, a *negative* raw delta is improvement.
        assert qc_check.per_metric_verdict(-0.20, 0.04, direction=-1) == "IMPROVEMENT"
        assert qc_check.per_metric_verdict(+0.20, 0.04, direction=-1) == "REGRESSION"

    def test_zero_sigma_returns_unknown(self):
        # Defensive guard: a zero sigma cannot define a threshold.
        assert qc_check.per_metric_verdict(0.1, 0.0) == "UNKNOWN"

    @pytest.mark.parametrize(
        "delta,sigma,expected",
        [
            (0.0, 0.04, "WITHIN_NOISE"),
            (0.05, 0.04, "WITHIN_NOISE"),  # 1.25 sigma
            (0.10, 0.04, "WITHIN_NOISE"),  # 2.5 sigma
            (0.12, 0.04, "IMPROVEMENT"),  # exactly 3 sigma -> improvement
            (-0.12, 0.04, "REGRESSION"),
            (0.30, 0.05, "IMPROVEMENT"),  # 6 sigma
            (-0.30, 0.05, "REGRESSION"),
        ],
    )
    def test_threshold_sweep(self, delta, sigma, expected):
        assert qc_check.per_metric_verdict(delta, sigma) == expected

    @pytest.mark.parametrize("sigma", [0.01, 0.04, 0.05, 0.1, 0.5])
    def test_symmetry_under_sign_flip(self, sigma):
        # Property: per_metric_verdict(d) and per_metric_verdict(-d) must be
        # opposites *for any |d| outside the noise band* (IMPROVEMENT ↔
        # REGRESSION), and equal inside the noise band (WITHIN_NOISE).
        for d in [
            0.0,
            0.5 * sigma,
            sigma,
            2.0 * sigma,
            2.999 * sigma,
            3.0 * sigma,
            3.001 * sigma,
            5 * sigma,
        ]:
            pos = qc_check.per_metric_verdict(d, sigma)
            neg = qc_check.per_metric_verdict(-d, sigma)
            if pos == "WITHIN_NOISE":
                assert neg == "WITHIN_NOISE"
            elif pos == "IMPROVEMENT":
                assert neg == "REGRESSION"
            elif pos == "REGRESSION":
                assert neg == "IMPROVEMENT"

    @pytest.mark.parametrize("delta", [-1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0])
    @pytest.mark.parametrize("sigma", [0.01, 0.04, 0.05, 0.1])
    def test_property_threshold_is_3_sigma_exactly(self, delta, sigma):
        # Property: result depends only on (abs(delta) >= 3*sigma) and sign(delta).
        v = qc_check.per_metric_verdict(delta, sigma)
        if abs(delta) < 3 * sigma:
            assert v == "WITHIN_NOISE"
        elif delta >= 3 * sigma:
            assert v == "IMPROVEMENT"
        else:
            assert v == "REGRESSION"


# ---------------------------------------------------------------------------
# Pure-math: verdict_from_deltas
# ---------------------------------------------------------------------------


class TestVerdictFromDeltas:
    SIGMAS = {"topiq_nr": 0.04, "liqe": 0.05}

    def test_all_within_noise(self):
        v, _ = qc_check.verdict_from_deltas(
            {"topiq_nr": 0.05, "liqe": 0.05},
            self.SIGMAS,
        )
        assert v == "WITHIN_NOISE"

    def test_any_regression_dominates(self):
        v, reason = qc_check.verdict_from_deltas(
            {"topiq_nr": 0.20, "liqe": -0.20},
            self.SIGMAS,
        )
        # liqe regressed by 4 sigma; topiq improved by 5 sigma → REGRESSION wins.
        assert v == "REGRESSION"
        assert "liqe" in reason

    def test_improvement_promotes_when_no_regression(self):
        v, reason = qc_check.verdict_from_deltas(
            {"topiq_nr": 0.20, "liqe": 0.05},
            self.SIGMAS,
        )
        assert v == "IMPROVEMENT"
        assert "topiq_nr" in reason

    def test_all_none_deltas_is_pass(self):
        # No baseline / all metrics errored.
        v, _ = qc_check.verdict_from_deltas(
            {"topiq_nr": None, "liqe": None},
            self.SIGMAS,
        )
        assert v == "PASS"

    def test_mixed_none_and_within_noise(self):
        v, _ = qc_check.verdict_from_deltas(
            {"topiq_nr": None, "liqe": 0.02},
            self.SIGMAS,
        )
        assert v == "WITHIN_NOISE"

    def test_lower_is_better_direction(self):
        # If we register a lower-is-better metric, a positive delta is regression.
        sigmas = {"niqe": 0.5}
        dirs = {"niqe": -1}
        v, _ = qc_check.verdict_from_deltas({"niqe": 2.0}, sigmas, dirs)
        assert v == "REGRESSION"
        v2, _ = qc_check.verdict_from_deltas({"niqe": -2.0}, sigmas, dirs)
        assert v2 == "IMPROVEMENT"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class TestResolveMetrics:
    def test_default(self):
        assert qc_check._resolve_metrics(None) == list(qc_check.DEFAULT_METRICS)

    def test_comma_string(self):
        assert qc_check._resolve_metrics("topiq,liqe") == ["topiq_nr", "liqe"]

    def test_alias_topiq_maps_to_topiq_nr(self):
        assert qc_check._resolve_metrics("topiq") == ["topiq_nr"]

    def test_dedup_preserves_order(self):
        assert qc_check._resolve_metrics("topiq,liqe,topiq_nr") == ["topiq_nr", "liqe"]

    def test_case_insensitive(self):
        assert qc_check._resolve_metrics("TOPIQ,LIQE,Maniqa") == [
            "topiq_nr",
            "liqe",
            "maniqa",
        ]

    def test_rejects_unknown(self):
        with pytest.raises(ValueError, match="unknown metric"):
            qc_check._resolve_metrics("totallymadeup")

    def test_accepts_list(self):
        assert qc_check._resolve_metrics(["topiq", "liqe"]) == ["topiq_nr", "liqe"]


class TestCompactPayload:
    def test_strips_heavy_fields(self):
        full = {
            "timestamp": "t",
            "stage": "09_output",
            "br": "BR18",
            "verdict": "PASS",
            "verdict_reason": "ok",
            "baseline_path": None,
            "json_path": "/tmp/x.json",
            "metrics": {
                "topiq_nr": {
                    "score": 0.7,
                    "delta": None,
                    "per_metric_verdict": "UNKNOWN",
                    "model_version": "topiq_nr@pyiqa-0.1.15",
                    "error": None,
                    "sigma": 0.04,
                    "direction": 1,
                    "baseline_score": None,
                },
            },
        }
        compact = qc_check._compact_payload_for_manifest(full)
        assert compact["metrics"]["topiq_nr"] == {
            "score": 0.7,
            "delta": None,
            "per_metric_verdict": "UNKNOWN",
        }
        assert "model_version" not in compact["metrics"]["topiq_nr"]
        assert compact["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def _run_cli(*args, env=None):
    """Invoke the module via subprocess (so we exercise the real entry-point)."""
    cmd = [
        sys.executable,
        "-m",
        "pipelines.qc_check",
        *args,
    ]
    full_env = {"PYTHONPATH": str(WORKSPACE), "MFPP_NOTIFY_DISABLE": "1"}
    if env:
        full_env.update(env)
    import os

    base = os.environ.copy()
    base.update(full_env)
    return subprocess.run(cmd, capture_output=True, text=True, env=base, cwd=str(WORKSPACE))


def test_help_exits_zero():
    result = _run_cli("--help")
    assert result.returncode == 0
    assert "Canonical QC layer" in result.stdout
    assert "--baseline" in result.stdout


def test_missing_image_fails_cleanly():
    result = _run_cli(
        "--image",
        "/tmp/does-not-exist.png",
        "--stage",
        "09_output",
        "--br",
        "BR18",
    )
    assert result.returncode == 2
    assert "image not found" in (result.stderr + result.stdout)


def test_missing_required_arg_errors():
    result = _run_cli("--stage", "09_output", "--br", "BR18")
    assert result.returncode != 0
    assert "required" in result.stderr.lower() or "--image" in result.stderr


# ---------------------------------------------------------------------------
# Manifest update (no torch needed: stub score_image)
# ---------------------------------------------------------------------------


def _write_synthetic_set(tmp_path: Path) -> tuple[Path, Path]:
    """Build a minimal set dir with a manifest and a synthetic image."""
    set_dir = tmp_path / "synthetic-set"
    (set_dir / "logs").mkdir(parents=True, exist_ok=True)
    (set_dir / "final").mkdir(parents=True, exist_ok=True)
    manifest = {
        "piece": "synthetic",
        "set": "test-set",
        "version": "v1",
        "rotation": 0,
        "features": [],
        "stages": {},
    }
    manifest_path = set_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # tiny PNG so read_image succeeds
    import cv2

    img = (np.random.default_rng(0).integers(0, 255, (16, 16, 3))).astype(np.uint8)
    image_path = set_dir / "final" / "synthetic_BR18.png"
    cv2.imwrite(str(image_path), img)
    return manifest_path, image_path


def test_run_qc_writes_json_and_manifest(monkeypatch, tmp_path):
    manifest_path, image_path = _write_synthetic_set(tmp_path)

    def fake_score_image(path, metric_names, *, device=None, **_kwargs):
        return (
            {n: {"score": 0.7, "model_version": f"{n}@stub", "error": None} for n in metric_names},
            "cpu",
        )

    monkeypatch.setattr(qc_check, "score_image", fake_score_image)
    payload = qc_check.run_qc(
        image_path=image_path,
        stage="09_output",
        br="BR18",
        manifest_path=manifest_path,
        baseline_path=None,
        metrics=["topiq_nr", "liqe"],
    )

    assert payload["verdict"] == "PASS"
    assert payload["device"] == "cpu"
    assert payload["metrics"]["topiq_nr"]["score"] == 0.7
    assert payload["metrics"]["liqe"]["score"] == 0.7
    # JSON file landed where the manifest implies.
    json_path = manifest_path.parent / "logs" / "qc_09_output_BR18.json"
    assert json_path.exists()
    on_disk = json.loads(json_path.read_text())
    assert on_disk["verdict"] == "PASS"

    # Manifest was updated.
    updated = json.loads(manifest_path.read_text())
    qc_block = updated["stages"]["09_output"]["qc"]
    assert qc_block["verdict"] == "PASS"
    assert qc_block["br"] == "BR18"
    assert "topiq_nr" in qc_block["metrics"]
    # Compact form: model_version stripped.
    assert "model_version" not in qc_block["metrics"]["topiq_nr"]


def test_run_qc_baseline_within_noise(monkeypatch, tmp_path):
    manifest_path, image_path = _write_synthetic_set(tmp_path)
    baseline_path = image_path  # same image → delta ≈ 0

    call_count = {"n": 0}

    def fake_score_image(path, metric_names, *, device=None, **_kwargs):
        # Return slightly different scores on consecutive calls so we exercise
        # the *delta* path but stay within 3*sigma.
        call_count["n"] += 1
        offset = 0.0 if call_count["n"] == 1 else 0.01  # well below 3*0.04
        return (
            {
                n: {"score": 0.7 + offset, "model_version": f"{n}@stub", "error": None}
                for n in metric_names
            },
            "cpu",
        )

    monkeypatch.setattr(qc_check, "score_image", fake_score_image)
    payload = qc_check.run_qc(
        image_path=image_path,
        stage="09_output",
        br="BR18",
        manifest_path=manifest_path,
        baseline_path=baseline_path,
        metrics=["topiq_nr", "liqe"],
    )
    assert payload["verdict"] == "WITHIN_NOISE"
    for name in ("topiq_nr", "liqe"):
        assert payload["metrics"][name]["delta"] is not None
        assert payload["metrics"][name]["per_metric_verdict"] == "WITHIN_NOISE"


def test_run_qc_regression_returns_exit_path(monkeypatch, tmp_path):
    manifest_path, image_path = _write_synthetic_set(tmp_path)

    # Baseline scores 1.0; current scores 0.5 → delta = -0.5, way below -3*sigma.
    state = {"baseline_done": False}

    def fake_score_image(path, metric_names, *, device=None, **_kwargs):
        # The first call inside run_qc is the *current* image; the second is
        # the baseline. Return high for baseline, low for current.
        if not state["baseline_done"]:
            state["baseline_done"] = True
            return (
                {
                    n: {"score": 0.5, "model_version": f"{n}@stub", "error": None}
                    for n in metric_names
                },
                "cpu",
            )
        return (
            {n: {"score": 1.0, "model_version": f"{n}@stub", "error": None} for n in metric_names},
            "cpu",
        )

    monkeypatch.setattr(qc_check, "score_image", fake_score_image)
    payload = qc_check.run_qc(
        image_path=image_path,
        stage="09_output",
        br="BR18",
        manifest_path=manifest_path,
        baseline_path=image_path,  # path is the same, but stubbed scoring diverges
        metrics=["topiq_nr"],
    )
    assert payload["verdict"] == "REGRESSION"
    assert payload["metrics"]["topiq_nr"]["per_metric_verdict"] == "REGRESSION"


def test_evoquality_flag_records_placeholder(monkeypatch, tmp_path):
    manifest_path, image_path = _write_synthetic_set(tmp_path)

    def fake_score_image(path, metric_names, *, device=None, **_kwargs):
        return (
            {n: {"score": 0.7, "model_version": f"{n}@stub", "error": None} for n in metric_names},
            "cpu",
        )

    monkeypatch.setattr(qc_check, "score_image", fake_score_image)
    payload = qc_check.run_qc(
        image_path=image_path,
        stage="09_output",
        br="BR18",
        manifest_path=manifest_path,
        baseline_path=None,
        metrics=["topiq_nr"],
        include_evoquality=True,
    )
    assert "evoquality" in payload["metrics"]
    assert payload["metrics"]["evoquality"]["score"] is None
    assert "not_implemented" in payload["metrics"]["evoquality"]["error"]


def test_metric_failure_does_not_crash(monkeypatch, tmp_path):
    manifest_path, image_path = _write_synthetic_set(tmp_path)

    def fake_score_image(path, metric_names, *, device=None, **_kwargs):
        out = {}
        for n in metric_names:
            if n == "liqe":
                out[n] = {
                    "score": None,
                    "model_version": f"{n}@stub",
                    "error": "OutOfMemoryError: simulated",
                }
            else:
                out[n] = {"score": 0.7, "model_version": f"{n}@stub", "error": None}
        return out, "cpu"

    monkeypatch.setattr(qc_check, "score_image", fake_score_image)
    payload = qc_check.run_qc(
        image_path=image_path,
        stage="09_output",
        br="BR18",
        manifest_path=manifest_path,
        metrics=["topiq_nr", "liqe"],
    )
    # PASS because no baseline; verdict logic must not crash on the None liqe.
    assert payload["verdict"] == "PASS"
    assert payload["metrics"]["liqe"]["error"]


# ---------------------------------------------------------------------------
# Integration (real pyiqa). Slow: downloads models on first run.
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_pyiqa_round_trip(tmp_path):
    """End-to-end with real pyiqa. Skipped unless --runslow."""
    pytest.importorskip("pyiqa")
    pytest.importorskip("torch")
    manifest_path, image_path = _write_synthetic_set(tmp_path)
    payload = qc_check.run_qc(
        image_path=image_path,
        stage="09_output",
        br="BR18",
        manifest_path=manifest_path,
        metrics=["topiq_nr"],
    )
    assert payload["verdict"] == "PASS"
    assert payload["metrics"]["topiq_nr"]["score"] is not None


# ---------------------------------------------------------------------------
# Supplement (RFC: qc_check_supplement.md):
#   * tenengrad / tenengrad_subject local metrics
#   * --set-dir auto-discovery
#   * module-level metric cache
#   * MFPP_QC_DEVICE env var
#   * crash log on score_image failure
#   * stages.<stage>.qc_history append
# ---------------------------------------------------------------------------


def _make_synthetic_bgr(seed: int = 0, size: int = 64) -> np.ndarray:
    """Deterministic noisy BGR image small enough for fast tests."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (size, size, 3)).astype(np.uint8)


class TestResolveDevice:
    def test_explicit_arg_wins(self, monkeypatch):
        monkeypatch.setenv("MFPP_QC_DEVICE", "cuda")
        assert qc_check._resolve_device("cpu") == "cpu"

    def test_env_var_overrides_autodetect(self, monkeypatch):
        # We don't know if cuda is present; force the env path.
        monkeypatch.setenv("MFPP_QC_DEVICE", "cpu")
        assert qc_check._resolve_device() == "cpu"

    def test_env_var_lowercased_and_stripped(self, monkeypatch):
        monkeypatch.setenv("MFPP_QC_DEVICE", "  CPU  ")
        assert qc_check._resolve_device() == "cpu"

    def test_no_env_no_arg_falls_back_to_torch(self, monkeypatch):
        monkeypatch.delenv("MFPP_QC_DEVICE", raising=False)
        # torch is heavy but available in the runtime venv; this is a smoke
        # check that the autodetect branch resolves to one of the two values.
        try:
            device = qc_check._resolve_device()
        except ImportError:
            pytest.skip("torch not available in this venv")
        assert device in {"cuda", "cpu"}


class TestMetricCache:
    def setup_method(self):
        qc_check._reset_metric_cache()

    def test_second_call_hits_cache(self, monkeypatch):
        # Spy on pyiqa.create_metric without touching the real library.
        calls = {"n": 0}

        class FakeMetric:
            def __call__(self, _tensor):
                class T:
                    def item(self):
                        return 0.5

                return T()

        def fake_create_metric(name, device=None, as_loss=False):
            calls["n"] += 1
            return FakeMetric()

        fake_pyiqa = type(sys)("pyiqa")
        fake_pyiqa.create_metric = fake_create_metric
        monkeypatch.setitem(sys.modules, "pyiqa", fake_pyiqa)

        m1 = qc_check._get_or_build_metric("topiq_nr", "cpu")
        m2 = qc_check._get_or_build_metric("topiq_nr", "cpu")
        assert m1 is m2
        assert calls["n"] == 1  # only one build for two fetches

    def test_failed_build_not_cached(self, monkeypatch):
        # If construction raises, the cache stays empty so a retry can succeed.
        attempts = {"n": 0}

        def failing_create_metric(name, device=None, as_loss=False):
            attempts["n"] += 1
            raise RuntimeError("simulated download failure")

        fake_pyiqa = type(sys)("pyiqa")
        fake_pyiqa.create_metric = failing_create_metric
        monkeypatch.setitem(sys.modules, "pyiqa", fake_pyiqa)

        with pytest.raises(RuntimeError):
            qc_check._get_or_build_metric("topiq_nr", "cpu")
        with pytest.raises(RuntimeError):
            qc_check._get_or_build_metric("topiq_nr", "cpu")
        assert attempts["n"] == 2  # second call retried, did not return cached

    def test_different_devices_keyed_independently(self, monkeypatch):
        calls = []

        class FakeMetric:
            def __init__(self, device):
                self.device = device

        def fake_create_metric(name, device=None, as_loss=False):
            calls.append((name, device))
            return FakeMetric(device)

        fake_pyiqa = type(sys)("pyiqa")
        fake_pyiqa.create_metric = fake_create_metric
        monkeypatch.setitem(sys.modules, "pyiqa", fake_pyiqa)

        m_cpu = qc_check._get_or_build_metric("topiq_nr", "cpu")
        m_cuda = qc_check._get_or_build_metric("topiq_nr", "cuda")
        assert m_cpu is not m_cuda
        assert len(calls) == 2


class TestTenengradMetric:
    """tenengrad / tenengrad_subject reuse tools.shared.metrics.tenengrad."""

    def test_tenengrad_score_matches_shared(self):
        from tools.shared.metrics import tenengrad

        bgr = _make_synthetic_bgr(seed=1)
        expected = float(tenengrad(bgr))
        # Same input → same output. Determinism is part of the metric contract.
        got = qc_check._score_tenengrad(bgr, None, "tenengrad")
        assert got["error"] is None
        assert got["score"] == pytest.approx(expected, rel=1e-6)
        assert "tools.shared.metrics" in got["model_version"]

    def test_tenengrad_subject_uses_mask(self):
        from tools.shared.metrics import tenengrad

        bgr = _make_synthetic_bgr(seed=2)
        # Center crop mask: only the central 32x32 contributes.
        mask = np.zeros((bgr.shape[0], bgr.shape[1]), dtype=np.uint8)
        mask[16:48, 16:48] = 255
        expected = float(tenengrad(bgr, mask=mask))
        got = qc_check._score_tenengrad(bgr, mask, "tenengrad_subject")
        assert got["score"] == pytest.approx(expected, rel=1e-6)

    def test_tenengrad_subject_without_mask_returns_clear_error(self):
        bgr = _make_synthetic_bgr(seed=3)
        results, _device = (
            qc_check.score_image.__wrapped__(  # type: ignore[attr-defined]
                *(),  # not used — we call score_image directly below instead
            )
            if False
            else (None, None)
        )  # noqa: SIM108 — keep this as a no-op
        # Direct: call score_image with no mask; tenengrad_subject must error.
        # (Use the real score_image; no pyiqa is needed for purely local metrics.)
        import cv2

        tmp = Path("/tmp/qc_supp_no_mask.png")
        cv2.imwrite(str(tmp), bgr)
        try:
            results, _ = qc_check.score_image(
                tmp,
                ["tenengrad_subject"],
                device="cpu",
                silhouette_mask=None,
            )
            assert results["tenengrad_subject"]["score"] is None
            assert "silhouette_mask required" in results["tenengrad_subject"]["error"]
        finally:
            tmp.unlink(missing_ok=True)

    def test_local_metrics_skip_pyiqa_import(self, monkeypatch):
        # If the only requested metrics are local, score_image must not try
        # to import pyiqa. We assert this by removing pyiqa from sys.modules
        # and substituting a sentinel that explodes on attribute access.
        class Boom:
            def __getattr__(self, name):
                raise AssertionError(f"pyiqa.{name} accessed but no pyiqa metric requested")

        monkeypatch.setitem(sys.modules, "pyiqa", Boom())
        import cv2

        bgr = _make_synthetic_bgr(seed=4)
        tmp = Path("/tmp/qc_supp_local_only.png")
        cv2.imwrite(str(tmp), bgr)
        try:
            results, _ = qc_check.score_image(tmp, ["tenengrad"], device="cpu")
            assert results["tenengrad"]["score"] is not None
            assert results["tenengrad"]["error"] is None
        finally:
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# --set-dir auto-discovery
# ---------------------------------------------------------------------------


class TestStageAliases:
    @pytest.mark.parametrize(
        "short,canonical",
        [
            ("05", "05_base_composite"),
            ("07", "07_merge_layers"),
            ("08", "08_final_grade"),
            ("09", "09_output"),
            ("09_output", "09_output"),
            ("custom_unknown", "custom_unknown"),
        ],
    )
    def test_canonical_stage(self, short, canonical):
        assert qc_check._canonical_stage(short) == canonical


class TestInferBR:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("piece_set_BR18.png", "BR18"),
            ("piece_set_BR9_hierarchical_2x.tif", "BR9"),
            ("piece_set_BR17_merged.png", "BR17"),
            ("no_br_here.png", "BR?"),
        ],
    )
    def test_infer(self, name, expected):
        assert qc_check._infer_br_from_path(Path(name)) == expected


class TestDiscoverImageForStage:
    def _make_set_dir_with(self, tmp_path: Path, filenames: list[str]) -> Path:
        set_dir = tmp_path / "fake-set"
        (set_dir / "final").mkdir(parents=True)
        import cv2

        img = (np.random.default_rng(0).integers(0, 255, (8, 8, 3))).astype(np.uint8)
        for n in filenames:
            cv2.imwrite(str(set_dir / "final" / n), img)
        return set_dir

    def test_preferred_label_wins(self, tmp_path):
        set_dir = self._make_set_dir_with(
            tmp_path, ["piece_BR9.png", "piece_BR17.png", "piece_BR18.png"]
        )
        path, br = qc_check._discover_image_for_stage(set_dir, "09_output")
        assert br == "BR18"
        assert path.name == "piece_BR18.png"

    def test_max_br_when_no_preferred(self, tmp_path):
        set_dir = self._make_set_dir_with(tmp_path, ["piece_BR3.png", "piece_BR99.png"])
        # Unknown stage → no preference → fall back to max BR.
        path, br = qc_check._discover_image_for_stage(set_dir, "custom_unknown")
        assert br == "BR99"
        assert path.name == "piece_BR99.png"

    def test_legacy_final_best_directory(self, tmp_path):
        set_dir = tmp_path / "legacy-set"
        (set_dir / "final_best").mkdir(parents=True)
        import cv2

        img = (np.random.default_rng(0).integers(0, 255, (8, 8, 3))).astype(np.uint8)
        cv2.imwrite(str(set_dir / "final_best" / "p_BR18.png"), img)
        path, br = qc_check._discover_image_for_stage(set_dir, "09_output")
        assert br == "BR18"
        assert "final_best" in str(path)

    def test_no_final_dir_raises(self, tmp_path):
        set_dir = tmp_path / "empty-set"
        set_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="no final"):
            qc_check._discover_image_for_stage(set_dir, "09_output")

    def test_empty_final_dir_raises(self, tmp_path):
        set_dir = tmp_path / "empty-final"
        (set_dir / "final").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="no .png/.tif"):
            qc_check._discover_image_for_stage(set_dir, "09_output")


class TestResolveSetDir:
    def test_absolute_existing_passthrough(self, tmp_path):
        assert qc_check._resolve_set_dir(tmp_path) == tmp_path

    def test_missing_raises(self, tmp_path):
        bad = tmp_path / "does-not-exist"
        with pytest.raises(FileNotFoundError, match="could not resolve"):
            qc_check._resolve_set_dir(bad)


class TestRunQCForSetDir:
    def test_end_to_end_with_stub(self, monkeypatch, tmp_path):
        """Auto-discover BR + silhouette; run; verify JSON + manifest history."""
        set_dir = tmp_path / "piece" / "set"
        (set_dir / "final").mkdir(parents=True)
        (set_dir / "masks" / "2x").mkdir(parents=True)
        (set_dir / "logs").mkdir(parents=True)

        import cv2

        img = _make_synthetic_bgr(seed=10, size=32)
        cv2.imwrite(str(set_dir / "final" / "piece_BR18.png"), img)
        silhouette = np.zeros((32, 32), dtype=np.uint8)
        silhouette[8:24, 8:24] = 255
        cv2.imwrite(str(set_dir / "masks" / "2x" / "silhouette.png"), silhouette)

        manifest = {
            "piece": "piece",
            "set": "set",
            "version": "v1",
            "rotation": 0,
            "features": [],
            "stages": {},
        }
        manifest_path = set_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

        # Stub pyiqa-backed metrics; let tenengrad metrics flow through real.
        def fake_score_image(path, metric_names, *, device=None, silhouette_mask=None):
            out = {}
            for n in metric_names:
                if n in qc_check.LOCAL_METRICS:
                    out[n] = qc_check._score_tenengrad(
                        qc_check._read_bgr(path),
                        silhouette_mask if n.endswith("subject") else None,
                        n,
                    )
                else:
                    out[n] = {"score": 0.7, "model_version": f"{n}@stub", "error": None}
            return out, "cpu"

        monkeypatch.setattr(qc_check, "score_image", fake_score_image)

        payload = qc_check.run_qc_for_set_dir(
            set_dir=set_dir,
            stage="09",
            baseline_path=None,
            metrics=["topiq_nr", "liqe"],
        )
        assert payload["br"] == "BR18"
        assert payload["stage"] == "09_output"
        assert payload["verdict"] == "PASS"
        # Auto-added tenengrad metrics:
        assert payload["metrics"]["tenengrad"]["score"] is not None
        assert payload["metrics"]["tenengrad_subject"]["score"] is not None
        # JSON landed under set_dir/logs/.
        json_path = set_dir / "logs" / "qc_09_output_BR18.json"
        assert json_path.exists()
        # Manifest has qc + qc_history.
        updated = json.loads(manifest_path.read_text())
        qc_block = updated["stages"]["09_output"]
        assert qc_block["qc"]["verdict"] == "PASS"
        assert isinstance(qc_block["qc_history"], list)
        assert len(qc_block["qc_history"]) == 1
        assert qc_block["qc_history"][0]["br"] == "BR18"


# ---------------------------------------------------------------------------
# qc_history append behaviour
# ---------------------------------------------------------------------------


def test_qc_history_appends_on_rerun(monkeypatch, tmp_path):
    manifest_path, image_path = _write_synthetic_set(tmp_path)

    def fake_score_image(path, metric_names, *, device=None, **_kwargs):
        return (
            {n: {"score": 0.7, "model_version": f"{n}@stub", "error": None} for n in metric_names},
            "cpu",
        )

    monkeypatch.setattr(qc_check, "score_image", fake_score_image)

    for _ in range(3):
        qc_check.run_qc(
            image_path=image_path,
            stage="09_output",
            br="BR18",
            manifest_path=manifest_path,
            metrics=["topiq_nr"],
        )

    updated = json.loads(manifest_path.read_text())
    history = updated["stages"]["09_output"]["qc_history"]
    assert len(history) == 3
    assert all(h["br"] == "BR18" for h in history)
    # The latest qc block is still the most-recent result, not the first.
    assert updated["stages"]["09_output"]["qc"]["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# Crash-log behaviour
# ---------------------------------------------------------------------------


def test_crash_log_written_on_score_image_exception(monkeypatch, tmp_path):
    """A simulated OOM inside score_image must land a .log file."""
    manifest_path, image_path = _write_synthetic_set(tmp_path)

    def crashing_score_image(path, metric_names, *, device=None, **_kwargs):
        raise RuntimeError("simulated OOM during scoring")

    monkeypatch.setattr(qc_check, "score_image", crashing_score_image)

    # main() is the layer that owns the crash-log path; invoke it directly.
    rc = qc_check.main(
        [
            "--image",
            str(image_path),
            "--stage",
            "09_output",
            "--br",
            "BR18",
            "--manifest",
            str(manifest_path),
        ]
    )
    assert rc == 2
    # The log lives under the image's logs/ when --set-dir is absent.
    log_path = image_path.parent / "logs" / "qc_09_output_BR18.log"
    assert log_path.exists()
    contents = log_path.read_text()
    assert "RuntimeError" in contents
    assert "simulated OOM" in contents


def test_main_requires_image_or_set_dir():
    # parser.error calls sys.exit(2) → SystemExit; main() never returns.
    with pytest.raises(SystemExit) as ei:
        qc_check.main(["--stage", "09_output"])
    assert ei.value.code == 2


def test_main_image_and_set_dir_mutually_exclusive(tmp_path):
    set_dir = tmp_path / "set"
    set_dir.mkdir()
    image_path = tmp_path / "img.png"
    import cv2

    cv2.imwrite(str(image_path), _make_synthetic_bgr(seed=99, size=8))
    with pytest.raises(SystemExit):
        qc_check.main(
            [
                "--image",
                str(image_path),
                "--set-dir",
                str(set_dir),
                "--stage",
                "09_output",
                "--br",
                "BR18",
            ]
        )


def test_main_image_requires_br(tmp_path):
    image_path = tmp_path / "img.png"
    import cv2

    cv2.imwrite(str(image_path), _make_synthetic_bgr(seed=100, size=8))
    with pytest.raises(SystemExit):
        qc_check.main(["--image", str(image_path), "--stage", "09_output"])
