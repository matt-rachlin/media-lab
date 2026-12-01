"""Batch differential experiment over a directory of generated samples.

Expects the naming convention produced by the generation rig:

    control_s{seed}.wav             the carrier sentence with no tag
    {gesture}_s{seed}.wav           the same sentence with the gesture tagged
    {gesture}-{variant}_s{seed}.wav a variant tag form for the same gesture,
                                    e.g. laugh-span for <laughter>..</laughter>

For each gesture we compare its score in the tagged clip against the same
score in that seed's control, then average the delta across seeds. Averaging
matters: these models are stochastic, and a single pair can move either way
on sampling noise alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from voicelab.detect import GESTURE_TO_AUDIOSET, GestureDetector, load_audio
from voicelab.transcribe import AsrDelta, Transcriber, normalise

_SAMPLE = re.compile(r"^(?P<name>.+)_s(?P<seed>\d+)\.wav$")


@dataclass(frozen=True)
class GestureResult:
    """Averaged differential outcome for one gesture."""

    gesture: str
    """The label as it appears in filenames, e.g. ``laugh`` or ``laugh-span``."""

    scored_as: str
    """The canonical gesture whose detector score was actually read."""

    seeds: int
    mean_tagged: float
    mean_control: float
    deltas: tuple[float, ...]

    @property
    def mean_delta(self) -> float:
        return self.mean_tagged - self.mean_control

    @property
    def consistent(self) -> bool:
        """Whether every seed moved in the same direction."""
        return all(d > 0 for d in self.deltas) or all(d <= 0 for d in self.deltas)

    def fired(self, min_delta: float) -> bool:
        return self.mean_delta >= min_delta and self.consistent


def _index(directory: Path) -> dict[str, dict[int, Path]]:
    found: dict[str, dict[int, Path]] = {}
    for path in sorted(directory.glob("*.wav")):
        match = _SAMPLE.match(path.name)
        if match is None:
            continue
        found.setdefault(match["name"], {})[int(match["seed"])] = path
    return found


@dataclass(frozen=True)
class AsrResult:
    """ASR-tier outcome for one gesture, across seeds."""

    gesture: str
    deltas: tuple[AsrDelta, ...]

    @property
    def verdicts(self) -> tuple[str, ...]:
        return tuple(d.verdict for d in self.deltas)

    @property
    def verdict(self) -> str:
        """Worst case across seeds, worst first.

        A tag read aloud even once is a real defect; a tag that produces
        nothing on some seeds is unreliable rather than working. Reporting the
        best seed would flatter these models exactly where they are weakest.
        """
        seen = set(self.verdicts)
        for level in ("spoken", "wrong", "none", "changed", "performed", "annotated"):
            if level in seen:
                return level
        return "none"

    @property
    def reliable(self) -> bool:
        return set(self.verdicts) <= {"annotated", "performed"} and "annotated" in set(
            self.verdicts
        )

    @property
    def added_text(self) -> str:
        joined = {" ".join(d.added) for d in self.deltas if d.added}
        return " | ".join(sorted(joined))


def run_asr(
    directory: Path,
    transcriber: Transcriber | None = None,
    control_name: str = "control",
) -> tuple[AsrResult, ...]:
    """Diff each tagged transcript against its seed's control transcript."""
    transcriber = transcriber or Transcriber()
    index = _index(directory)
    controls = index.get(control_name)
    if not controls:
        raise ValueError(f"no {control_name}_s*.wav found in {directory}")

    # Pool every control transcript first: ASR is not stable on the carrier
    # sentence, and a word it only sometimes gets right would otherwise look
    # like the tag added it.
    known_vocabulary = frozenset(
        token for path in controls.values() for token in normalise(transcriber.text(str(path)))
    )

    results: list[AsrResult] = []
    for gesture, by_seed in sorted(index.items()):
        if gesture == control_name:
            continue
        scored_as = gesture.split("-", 1)[0]
        deltas = [
            transcriber.delta(scored_as, str(controls[seed]), str(path), known_vocabulary)
            for seed, path in sorted(by_seed.items())
            if seed in controls
        ]
        if deltas:
            results.append(AsrResult(gesture=gesture, deltas=tuple(deltas)))
    return tuple(results)


def run(
    directory: Path,
    detector: GestureDetector | None = None,
    control_name: str = "control",
) -> tuple[GestureResult, ...]:
    """Score every gesture in ``directory`` against the per-seed control."""
    detector = detector or GestureDetector()
    index = _index(directory)
    controls = index.get(control_name)
    if not controls:
        raise ValueError(f"no {control_name}_s*.wav found in {directory}")

    cache: dict[Path, dict[str, float]] = {}

    def scores(path: Path, gesture: str) -> float:
        if path not in cache:
            det = detector.detect(load_audio(str(path)))
            cache[path] = {g: d.peak_score for g, d in det.items()}
        return cache[path].get(gesture, 0.0)

    results: list[GestureResult] = []
    for gesture, by_seed in sorted(index.items()):
        if gesture == control_name:
            continue
        # "laugh-span" is a variant tag form scored against the "laugh" class.
        scored_as = gesture.split("-", 1)[0]
        if scored_as not in GESTURE_TO_AUDIOSET:
            # Silently scoring 0.0 here would read as "the tag did nothing",
            # which is a very different claim from "we cannot measure this".
            raise ValueError(
                f"sample '{gesture}' scores against '{scored_as}', which is not a "
                f"detectable gesture. Known: {sorted(GESTURE_TO_AUDIOSET)}"
            )
        paired = [(s, p) for s, p in sorted(by_seed.items()) if s in controls]
        if not paired:
            continue
        tagged = [scores(p, scored_as) for _, p in paired]
        control = [scores(controls[s], scored_as) for s, _ in paired]
        if not tagged:
            continue
        results.append(
            GestureResult(
                gesture=gesture,
                scored_as=scored_as,
                seeds=len(paired),
                mean_tagged=sum(tagged) / len(tagged),
                mean_control=sum(control) / len(control),
                deltas=tuple(t - c for t, c in zip(tagged, control, strict=True)),
            )
        )
    return tuple(results)
