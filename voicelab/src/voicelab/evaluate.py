"""Decide whether a gesture tag actually did anything.

The absolute score from an AudioSet classifier is not trustworthy on its own:
thresholds drift per voice and per model, and speech alone can weakly excite
the ``Laughter`` class. So the primary gate here is *differential* - synthesise
the same sentence with and without the tag, and ask whether the tag moved the
score. That controls for both the TTS model's baseline behaviour and the
detector's bias, and it is the comparison that answers "is this tag doing
anything at all".

Absolute scoring is still exposed, for filtering a corpus once a threshold has
been calibrated against known-good and known-bad examples.
"""

from __future__ import annotations

from dataclasses import dataclass

from voicelab.detect import UNSUPPORTED, Detection, GestureDetector, load_audio
from voicelab.tags import ParsedTag, parse

#: Score above which we call a gesture present, absent calibration. This is a
#: starting point, not a validated threshold - use `compare` where possible.
DEFAULT_THRESHOLD = 0.30

#: How far a detected peak may sit from the tag's textual position, as a
#: fraction of clip duration, before we call the placement wrong.
DEFAULT_POSITION_TOLERANCE = 0.35


@dataclass(frozen=True)
class TagVerdict:
    """Outcome for a single expected tag."""

    tag: ParsedTag
    fired: bool
    score: float
    expected_position: float
    actual_position: float
    positioned_well: bool
    supported: bool = True

    @property
    def position_error(self) -> float:
        return abs(self.actual_position - self.expected_position)


@dataclass(frozen=True)
class ClipReport:
    """Outcome for one synthesised clip."""

    text: str
    spoken: str
    verdicts: tuple[TagVerdict, ...]
    unexpected: tuple[Detection, ...]
    """Gestures detected that no tag asked for."""

    @property
    def fired_count(self) -> int:
        return sum(1 for v in self.verdicts if v.fired)

    @property
    def all_fired(self) -> bool:
        return all(v.fired for v in self.verdicts if v.supported)


@dataclass(frozen=True)
class ComparisonVerdict:
    """Differential outcome: tagged clip versus the same line untagged."""

    gesture: str
    tagged_score: float
    untagged_score: float

    @property
    def delta(self) -> float:
        return self.tagged_score - self.untagged_score

    def effective(self, min_delta: float = 0.15) -> bool:
        """Whether the tag measurably changed the audio."""
        return self.delta >= min_delta


def evaluate_clip(
    text: str,
    audio_path: str,
    detector: GestureDetector | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    position_tolerance: float = DEFAULT_POSITION_TOLERANCE,
) -> ClipReport:
    """Check whether each tag in ``text`` shows up in ``audio_path``."""
    detector = detector or GestureDetector()
    parsed = parse(text)
    audio = load_audio(audio_path)

    detections = detector.detect(audio)
    expected = {tag.gesture for tag in parsed.tags}

    verdicts: list[TagVerdict] = []
    for tag in parsed.tags:
        if tag.gesture in UNSUPPORTED:
            verdicts.append(
                TagVerdict(
                    tag=tag,
                    fired=False,
                    score=float("nan"),
                    expected_position=tag.position,
                    actual_position=float("nan"),
                    positioned_well=False,
                    supported=False,
                )
            )
            continue
        det = detections.get(tag.gesture)
        if det is None:
            verdicts.append(
                TagVerdict(
                    tag=tag,
                    fired=False,
                    score=0.0,
                    expected_position=tag.position,
                    actual_position=float("nan"),
                    positioned_well=False,
                )
            )
            continue
        fired = det.peak_score >= threshold
        verdicts.append(
            TagVerdict(
                tag=tag,
                fired=fired,
                score=det.peak_score,
                expected_position=tag.position,
                actual_position=det.peak_position,
                positioned_well=fired
                and abs(det.peak_position - tag.position) <= position_tolerance,
            )
        )

    unexpected = tuple(
        det
        for gesture, det in sorted(detections.items())
        if gesture not in expected and det.peak_score >= threshold
    )
    return ClipReport(
        text=text, spoken=parsed.spoken, verdicts=tuple(verdicts), unexpected=unexpected
    )


def compare(
    tagged_audio: str,
    untagged_audio: str,
    gestures: list[str],
    detector: GestureDetector | None = None,
) -> tuple[ComparisonVerdict, ...]:
    """Score the same line with and without its tag, and report the delta.

    This is the honest test of whether a tag does anything, because it holds
    text, voice and detector constant and varies only the tag.
    """
    detector = detector or GestureDetector()
    tagged = detector.detect(load_audio(tagged_audio), gestures)
    untagged = detector.detect(load_audio(untagged_audio), gestures)
    return tuple(
        ComparisonVerdict(
            gesture=g,
            tagged_score=tagged[g].peak_score if g in tagged else 0.0,
            untagged_score=untagged[g].peak_score if g in untagged else 0.0,
        )
        for g in gestures
    )
