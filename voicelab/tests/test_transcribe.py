from __future__ import annotations

import pytest

from voicelab.transcribe import (
    AsrDelta,
    added_tokens,
    annotations_in,
    normalise,
    strip_annotations,
)


def _delta(gesture: str, control: str, tagged: str) -> AsrDelta:
    return AsrDelta(
        gesture=gesture,
        control_text=control,
        tagged_text=tagged,
        added=added_tokens(strip_annotations(control), strip_annotations(tagged)),
        annotations=annotations_in(tagged),
        control_annotations=annotations_in(control),
    )


def test_normalise_strips_punctuation_and_case() -> None:
    assert normalise("Well, that is SOMETHING.") == ["well", "that", "is", "something"]


def test_added_tokens_is_a_multiset_difference() -> None:
    added = added_tokens("ha well then", "ha ha ha ha well then")
    assert added.count("ha") == 3


def test_annotation_is_recognised_and_mapped() -> None:
    # Verbatim from the clip a human confirmed contains a laugh.
    assert annotations_in("Well, that is certainly something. (laughs) I really did not") == (
        "laugh",
    )


def test_annotated_gesture_is_the_strong_pass() -> None:
    d = _delta(
        "laugh",
        "Well, that is certainly something. I really did not expect it.",
        "Well, that is certainly something. (laughs) I really did not expect it.",
    )
    assert d.annotated
    assert d.verdict == "annotated"


def test_annotation_present_in_control_does_not_count() -> None:
    # If the untagged control laughs too, the tag proved nothing.
    d = _delta("laugh", "Well (laughs) that is.", "Well (laughs) that is.")
    assert not d.annotated
    assert d.verdict == "none"


def test_wrong_gesture_is_flagged_not_counted_as_success() -> None:
    d = _delta("cough", "Well that is.", "Well (laughs) that is.")
    assert not d.annotated
    assert d.wrong_gesture == ("laugh",)
    assert d.verdict == "wrong"


def test_interjection_fallback_when_whisper_does_not_annotate() -> None:
    d = _delta("shush", "Well that is something.", "Well that is something. Shh,")
    assert d.verdict == "performed"


def test_tag_spoken_aloud_is_a_failure() -> None:
    # CosyVoice read the out-of-vocabulary [sniff] out as the word "Sniff".
    d = _delta("sniff", "Well that is something.", "Well that is something. Sniff,")
    assert d.spoken
    assert d.verdict == "spoken"


def test_annotation_does_not_trigger_spoken() -> None:
    # "(sniffs)" is an annotation, not the model saying the word. Confusing the
    # two is why the channels are diffed separately.
    d = _delta("sniff", "Well that is something.", "Well that is something. (sniffs)")
    assert not d.spoken
    assert d.verdict == "annotated"


def test_strip_annotations_leaves_spoken_words() -> None:
    assert normalise(strip_annotations("Well (laughs) that is")) == ["well", "that", "is"]


def test_no_change_reads_as_none() -> None:
    d = _delta("laugh", "well that is something", "well that is something")
    assert d.verdict == "none"


def test_unrecognised_change_still_reported() -> None:
    d = _delta("laugh", "well that is", "well that is koon")
    assert d.verdict == "changed"


def test_known_vocabulary_suppresses_control_asr_jitter() -> None:
    vocab = frozenset({"well", "while", "that", "is", "certainly", "something"})
    added = added_tokens(
        "while that is certainly something", "well that is certainly something shh", vocab
    )
    assert "well" not in added
    assert added == ("shh",)


@pytest.mark.parametrize("gesture", ["cough", "sniff"])
def test_gesture_name_as_plain_text_is_spoken_not_performed(gesture: str) -> None:
    d = _delta(gesture, "well that is", f"well that is {gesture}")
    assert d.verdict == "spoken"
