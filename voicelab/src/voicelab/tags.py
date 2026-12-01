"""Parse gesture tags out of TTS input text.

Three tag dialects are in use across the models we care about:

    [laugh]                 Chatterbox-Turbo, CosyVoice (bracket)
    (laughs)                Dia (parenthetical)
    <laughter>text</laughter>  CosyVoice (span form)

A parsed tag carries its position as a fraction of the *spoken* text length,
i.e. the tag markup itself is excluded from the offset. That fraction is what
lets us predict roughly where in the audio the gesture should land.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Canonical gesture names, and the surface forms that map onto each.
#: Keys are what we report; values are lowercase surface spellings.
GESTURE_ALIASES: dict[str, frozenset[str]] = {
    "laugh": frozenset({"laugh", "laughs", "laughter", "laughing", "belly laugh"}),
    "chuckle": frozenset({"chuckle", "chuckles", "chuckling", "chortle", "giggle", "giggles"}),
    "sigh": frozenset({"sigh", "sighs", "sighing"}),
    "gasp": frozenset({"gasp", "gasps", "gasping"}),
    "cough": frozenset({"cough", "coughs", "coughing"}),
    "groan": frozenset({"groan", "groans", "groaning"}),
    "sniff": frozenset({"sniff", "sniffs", "sniffle", "sniffles"}),
    "clear_throat": frozenset(
        {"clear throat", "clears throat", "clearing throat", "throat clearing"}
    ),
    "breath": frozenset({"breath", "breathe", "breathing", "inhales", "exhales", "quick_breath"}),
    "sneeze": frozenset({"sneeze", "sneezes"}),
    "whisper": frozenset({"whisper", "whispers", "whispering"}),
    "cry": frozenset({"cry", "cries", "crying", "sobbing"}),
    "shush": frozenset({"shush"}),
}

_SURFACE_TO_CANONICAL: dict[str, str] = {
    surface: canonical for canonical, surfaces in GESTURE_ALIASES.items() for surface in surfaces
}

# Bracket and parenthetical forms. Span forms are handled separately so the
# enclosed text stays in the spoken stream.
_BRACKET = re.compile(r"\[([^\]]{1,32})\]")
_PAREN = re.compile(r"\(([^)]{1,32})\)")
_SPAN_OPEN = re.compile(r"<(\w{1,24})>")
_SPAN_CLOSE = re.compile(r"</(\w{1,24})>")


@dataclass(frozen=True)
class ParsedTag:
    """A gesture tag found in the input text."""

    gesture: str
    """Canonical gesture name, e.g. ``laugh``."""

    surface: str
    """The literal text inside the delimiters, e.g. ``laughs``."""

    position: float
    """Where the tag sits, as a fraction (0.0-1.0) of the spoken text."""


@dataclass(frozen=True)
class ParsedText:
    """Result of stripping tags out of an input string."""

    spoken: str
    """The text with all tag markup removed - what should actually be said."""

    tags: tuple[ParsedTag, ...]


def canonical_gesture(surface: str) -> str | None:
    """Map a surface spelling to a canonical gesture name, or None if unknown."""
    return _SURFACE_TO_CANONICAL.get(surface.strip().lower().replace("_", " "))


def parse(text: str) -> ParsedText:
    """Strip gesture markup from ``text`` and return the tags with positions.

    Unknown bracketed or parenthesised content is left in the spoken text, on
    the assumption that it is real content rather than a tag we failed to
    recognise. Emotion/style tokens such as ``[angry]`` are not gestures and
    are therefore dropped from the spoken text but not reported as tags.
    """
    # Span tags: drop the delimiters, keep the enclosed words spoken.
    text = _SPAN_CLOSE.sub(
        "", _SPAN_OPEN.sub(lambda m: "" if canonical_gesture(m.group(1)) else m.group(0), text)
    )

    out: list[str] = []
    found: list[tuple[str, str, int]] = []
    cursor = 0

    pattern = re.compile(f"{_BRACKET.pattern}|{_PAREN.pattern}")
    for match in pattern.finditer(text):
        inner = match.group(1) if match.group(1) is not None else match.group(2)
        gesture = canonical_gesture(inner)
        out.append(text[cursor : match.start()])
        cursor = match.end()
        if gesture is not None:
            # Offset measured against the spoken text accumulated so far.
            found.append((gesture, inner, sum(len(chunk) for chunk in out)))
        else:
            # Not a gesture we know - keep it verbatim so it still gets spoken.
            out.append(match.group(0))
    out.append(text[cursor:])

    spoken = "".join(out)
    spoken_len = max(len(spoken.strip()), 1)
    tags = tuple(
        ParsedTag(gesture=g, surface=s, position=min(offset / spoken_len, 1.0))
        for g, s, offset in found
    )
    return ParsedText(spoken=spoken.strip(), tags=tags)
