"""Integrity checks on the gesture -> AudioSet mapping.

These run without downloading the model. The measured calibration that
justifies DEFAULT_THRESHOLD lives in ``docs/calibration.md``.
"""

from __future__ import annotations

from voicelab.detect import CONTAMINANT_CLASSES, GESTURE_TO_AUDIOSET, UNSUPPORTED
from voicelab.evaluate import DEFAULT_THRESHOLD
from voicelab.tags import GESTURE_ALIASES


def test_every_detectable_gesture_has_a_tag_alias() -> None:
    # A gesture we can detect but cannot parse out of text is useless.
    assert set(GESTURE_TO_AUDIOSET) <= set(GESTURE_ALIASES)


def test_every_parsed_gesture_is_either_detectable_or_declared_unsupported() -> None:
    # Nothing may fall through silently and look like a model failure.
    uncovered = set(GESTURE_ALIASES) - set(GESTURE_TO_AUDIOSET) - UNSUPPORTED
    assert uncovered == set()


def test_unsupported_and_detectable_are_disjoint() -> None:
    assert not (UNSUPPORTED & set(GESTURE_TO_AUDIOSET))


def test_no_gesture_maps_to_an_empty_class_list() -> None:
    assert all(classes for classes in GESTURE_TO_AUDIOSET.values())


def test_contaminants_are_not_also_gestures() -> None:
    mapped = {name for classes in GESTURE_TO_AUDIOSET.values() for name in classes}
    assert not (set(CONTAMINANT_CLASSES) & mapped)


def test_threshold_sits_between_measured_controls() -> None:
    # Measured on the fixtures described in docs/calibration.md:
    #   clean human laughter -> 0.402
    #   espeak speech        -> 0.002
    measured_positive, measured_negative = 0.402, 0.002
    assert measured_negative < DEFAULT_THRESHOLD < measured_positive
