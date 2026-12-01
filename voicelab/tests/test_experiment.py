from __future__ import annotations

import wave
from pathlib import Path

import pytest

import voicelab.experiment as experiment_mod
from voicelab.detect import Detection, GestureDetector
from voicelab.experiment import GestureResult, run


class FakeDetector(GestureDetector):
    """Scripted scores keyed by filename stem, so the experiment logic can be
    tested without loading a 350 MB classifier.

    Relies on ``load_audio`` being patched to hand back the stem instead of
    samples, which keeps the fake independent of call ordering.
    """

    def __init__(self, table: dict[str, dict[str, float]]) -> None:
        super().__init__()
        self.table = table

    def detect(self, audio: object, gestures: list[str] | None = None) -> dict[str, Detection]:
        scores = self.table[str(audio)]
        return {
            g: Detection(gesture=g, peak_score=s, peak_position=0.5, window_scores=(s,))
            for g, s in scores.items()
        }


@pytest.fixture(autouse=True)
def _stem_instead_of_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiment_mod, "load_audio", lambda path: Path(path).stem)


def _silent_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(b"\x00\x00" * 1600)


def _make(directory: Path, *stems: str) -> None:
    for stem in stems:
        _silent_wav(directory / f"{stem}.wav")


def test_variant_suffix_is_scored_against_the_base_gesture(tmp_path: Path) -> None:
    _make(
        tmp_path,
        "control_s0",
        "control_s1",
        "laugh_s0",
        "laugh_s1",
        "laugh-span_s0",
        "laugh-span_s1",
    )
    table = {
        "control_s0": {"laugh": 0.01},
        "control_s1": {"laugh": 0.01},
        "laugh_s0": {"laugh": 0.50},
        "laugh_s1": {"laugh": 0.50},
        "laugh-span_s0": {"laugh": 0.60},
        "laugh-span_s1": {"laugh": 0.60},
    }
    results = {r.gesture: r for r in run(tmp_path, detector=FakeDetector(table))}

    assert results["laugh-span"].scored_as == "laugh"
    assert results["laugh"].scored_as == "laugh"
    assert results["laugh-span"].mean_delta == pytest.approx(0.59)
    assert results["laugh"].mean_delta == pytest.approx(0.49)


def test_undetectable_label_raises_rather_than_scoring_zero(tmp_path: Path) -> None:
    # A silent 0.0 would read as "the tag did nothing", which is a very
    # different claim from "this cannot be measured".
    _make(tmp_path, "control_s0", "kazoo_s0")
    with pytest.raises(ValueError, match="not a .*detectable gesture"):
        run(tmp_path, detector=FakeDetector({}))


def test_missing_control_raises(tmp_path: Path) -> None:
    _make(tmp_path, "laugh_s0")
    with pytest.raises(ValueError, match="no control"):
        run(tmp_path, detector=FakeDetector({}))


def test_gesture_absent_from_detections_scores_zero_not_crash(tmp_path: Path) -> None:
    _make(tmp_path, "control_s0", "cough_s0")
    table: dict[str, dict[str, float]] = {"control_s0": {}, "cough_s0": {}}
    results = {r.gesture: r for r in run(tmp_path, detector=FakeDetector(table))}
    assert results["cough"].mean_delta == pytest.approx(0.0)


def test_consistency_requires_all_seeds_to_agree() -> None:
    mixed = GestureResult(
        gesture="laugh",
        scored_as="laugh",
        seeds=2,
        mean_tagged=0.3,
        mean_control=0.1,
        deltas=(0.5, -0.1),
    )
    assert not mixed.consistent
    assert not mixed.fired(0.15)

    agreed = GestureResult(
        gesture="laugh",
        scored_as="laugh",
        seeds=2,
        mean_tagged=0.3,
        mean_control=0.1,
        deltas=(0.25, 0.15),
    )
    assert agreed.consistent
    assert agreed.fired(0.15)
