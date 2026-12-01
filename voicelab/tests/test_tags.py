from __future__ import annotations

import pytest

from voicelab.tags import canonical_gesture, parse


def test_bracket_tag_is_stripped_and_reported() -> None:
    result = parse("Hi there [chuckle], have you got a minute?")
    assert result.spoken == "Hi there , have you got a minute?"
    assert [t.gesture for t in result.tags] == ["chuckle"]


def test_parenthetical_dia_style() -> None:
    result = parse("Well (laughs) that went badly.")
    assert "laughs" not in result.spoken
    assert [t.gesture for t in result.tags] == ["laugh"]


def test_span_form_keeps_enclosed_text_spoken() -> None:
    result = parse("He said <laughter>that is ridiculous</laughter> and left.")
    assert "that is ridiculous" in result.spoken
    assert "<laughter>" not in result.spoken


def test_unknown_bracket_content_is_left_alone() -> None:
    # Not a gesture we know - must survive into the spoken text rather than
    # being silently swallowed.
    result = parse("The value is [redacted] for now.")
    assert "[redacted]" in result.spoken
    assert result.tags == ()


def test_position_is_fraction_of_spoken_text() -> None:
    early = parse("[sigh] and then a long tail of words follows here.")
    late = parse("A long tail of words comes first and then [sigh]")
    assert early.tags[0].position < 0.2
    assert late.tags[0].position > 0.8


def test_multiple_tags_keep_order_and_distinct_positions() -> None:
    result = parse("[gasp] Really? Well [laugh] that is something.")
    assert [t.gesture for t in result.tags] == ["gasp", "laugh"]
    assert result.tags[0].position < result.tags[1].position


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("laughs", "laugh"),
        ("Laughter", "laugh"),
        ("clear throat", "clear_throat"),
        ("clears throat", "clear_throat"),
        ("chortle", "chuckle"),
        ("nonsense", None),
    ],
)
def test_canonical_gesture_mapping(surface: str, expected: str | None) -> None:
    assert canonical_gesture(surface) == expected


def test_position_never_exceeds_one() -> None:
    result = parse("Short [laugh]")
    assert all(0.0 <= t.position <= 1.0 for t in result.tags)
