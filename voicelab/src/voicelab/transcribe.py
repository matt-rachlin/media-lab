"""ASR-based gesture detection.

The AudioSet classifier in :mod:`voicelab.detect` is under-sensitive to
*synthetic* gestures - a short TTS-generated laugh is out of distribution for
a classifier trained on natural recordings. See
``docs/diagnosis-chatterbox-tags.md``.

Whisper can name gestures directly, but **only with two settings applied
together**, verified against a clip a human confirmed contains a laugh:

    suppress_tokens=[]      # Whisper suppresses non-speech tokens by default
    initial_prompt=...      # primes it to annotate non-speech at all

Neither alone produces an annotation; both together yield
"...certainly something. (laughs) I really did not expect it at all."
while the untagged control stays clean. That is the whole detector.

We use the `openai-whisper` package rather than the transformers pipeline:
the pipeline demonstrably drops content the former transcribes (it missed a
"Hahaha!" that openai-whisper caught on a clip 2.6 s longer than its
control). It needs `setuptools<81` for `pkg_resources` at build time.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from functools import cached_property
from typing import Any

MODEL_ID = "small.en"
SAMPLE_RATE = 16_000

#: Primes Whisper to annotate non-speech events. Required - see module docstring.
ANNOTATION_PROMPT = "Transcript with non-speech sounds annotated, e.g. (laughs), (sighs), (coughs)."

#: Parenthesised annotation -> canonical gesture.
ANNOTATION_TO_GESTURE: dict[str, str] = {
    "laugh": "laugh",
    "laughs": "laugh",
    "laughter": "laugh",
    "laughing": "laugh",
    "chuckles": "chuckle",
    "chuckle": "chuckle",
    "giggles": "chuckle",
    "sighs": "sigh",
    "sigh": "sigh",
    "gasps": "gasp",
    "gasp": "gasp",
    "coughs": "cough",
    "cough": "cough",
    "coughing": "cough",
    "groans": "groan",
    "groan": "groan",
    "grunts": "groan",
    "sniffs": "sniff",
    "sniff": "sniff",
    "sniffles": "sniff",
    "clears throat": "clear_throat",
    "clearing throat": "clear_throat",
    "throat clearing": "clear_throat",
    "shushes": "shush",
    "shush": "shush",
    "breathes": "breath",
    "inhales": "breath",
    "exhales": "breath",
    "breath": "breath",
    "sneezes": "sneeze",
    "sneeze": "sneeze",
    "whispers": "whisper",
    "whispering": "whisper",
    "cries": "cry",
    "sobs": "cry",
}

#: Fallback: non-lexical spellings Whisper sometimes emits instead of an
#: annotation, e.g. "Shh." for a shush or "Ugh," for a groan.
INTERJECTIONS: dict[str, frozenset[str]] = {
    "laugh": frozenset({"ha", "haha", "hah", "heh", "hehe", "hahaha"}),
    "chuckle": frozenset({"heh", "hah", "hmph"}),
    "sigh": frozenset({"ah", "ahh", "phew"}),
    "gasp": frozenset({"ah", "oh", "ooh"}),
    "cough": frozenset({"ahem", "khh"}),
    "groan": frozenset({"uh", "ugh", "ohh", "urgh"}),
    "sniff": frozenset({"snf"}),
    "clear_throat": frozenset({"ahem", "hem", "koon", "krun", "khm"}),
    "shush": frozenset({"sh", "shh", "shhh", "ssh"}),
    "breath": frozenset({"hah", "huh"}),
    "sneeze": frozenset({"achoo"}),
    "whisper": frozenset(),
    "cry": frozenset({"waa"}),
}

_ANNOTATION = re.compile(r"[(\[]([^)\]]{1,40})[)\]]")

#: A gesture's own name appearing as *plain* text (outside an annotation)
#: means the model read the tag aloud instead of performing it.
_TAG_WORDS: dict[str, frozenset[str]] = {
    "laugh": frozenset({"laugh", "laughter"}),
    "chuckle": frozenset({"chuckle"}),
    "sigh": frozenset({"sigh"}),
    "gasp": frozenset({"gasp"}),
    "cough": frozenset({"cough"}),
    "groan": frozenset({"groan"}),
    "sniff": frozenset({"sniff"}),
    "clear_throat": frozenset({"throat"}),
    "shush": frozenset({"shush"}),
    "breath": frozenset({"breath"}),
    "sneeze": frozenset({"sneeze"}),
    "whisper": frozenset({"whisper"}),
    "cry": frozenset({"cry"}),
}


def strip_annotations(text: str) -> str:
    """Remove parenthesised annotations, leaving only spoken words."""
    return _ANNOTATION.sub(" ", text)


@dataclass(frozen=True)
class AsrDelta:
    """What changed in the transcript when the tag was added."""

    gesture: str
    control_text: str
    tagged_text: str
    added: tuple[str, ...]
    """Word tokens present in the tagged transcript but not the control."""

    annotations: tuple[str, ...] = ()
    """Canonical gestures Whisper explicitly annotated in the tagged clip."""

    control_annotations: tuple[str, ...] = ()

    @property
    def annotated(self) -> bool:
        """Whisper named this gesture in the tagged clip and not the control."""
        return self.gesture in self.annotations and self.gesture not in self.control_annotations

    @property
    def wrong_gesture(self) -> tuple[str, ...]:
        """Gestures annotated that the tag did not ask for."""
        return tuple(
            a for a in self.annotations if a != self.gesture and a not in self.control_annotations
        )

    @property
    def performed(self) -> bool:
        expected = INTERJECTIONS.get(self.gesture, frozenset())
        return any(tok in expected for tok in self.added)

    @property
    def spoken(self) -> bool:
        """The tag's own name appeared as plain speech, not as an annotation -
        i.e. the model read it out instead of performing it."""
        words = _TAG_WORDS.get(self.gesture, frozenset())
        return any(tok in words for tok in self.added)

    @property
    def verdict(self) -> str:
        if self.spoken:
            return "spoken"
        if self.annotated:
            return "annotated"
        if self.wrong_gesture:
            return "wrong"
        if self.performed:
            return "performed"
        if self.added:
            return "changed"
        return "none"


def normalise(text: str) -> list[str]:
    """Lowercase, strip punctuation, split into word tokens."""
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [t for t in re.split(r"\s+", cleaned) if t]


def annotations_in(text: str) -> tuple[str, ...]:
    """Canonical gestures named by parenthesised annotations in ``text``."""
    found = []
    for raw in _ANNOTATION.findall(text):
        gesture = ANNOTATION_TO_GESTURE.get(raw.strip().lower())
        if gesture is not None:
            found.append(gesture)
    return tuple(found)


def added_tokens(
    control: str, tagged: str, known_vocabulary: frozenset[str] | None = None
) -> tuple[str, ...]:
    """Tokens the tagged transcript has that the control does not.

    ``known_vocabulary`` is every word seen across *all* control transcripts;
    ASR is not stable on the carrier sentence itself, and a word it only
    sometimes gets right would otherwise look like the tag added it.
    """
    from collections import Counter

    extra = Counter(normalise(tagged)) - Counter(normalise(control))
    vocab = known_vocabulary or frozenset()
    return tuple(tok for tok, count in extra.items() for _ in range(count) if tok not in vocab)


class Transcriber:
    """Whisper configured to annotate non-speech events."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        prompt: str = ANNOTATION_PROMPT,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.prompt = prompt
        self.device = device

    @cached_property
    def _device(self) -> str:
        if self.device is not None:
            return self.device
        import torch

        # Transcribing a few hundred clips is ~10x faster on GPU, and by the
        # time we are measuring, generation has already finished with it.
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            if free > 2 * 1024**3:
                return "cuda"
        return "cpu"

    @cached_property
    def _model(self) -> Any:
        import whisper

        return whisper.load_model(self.model_id, device=self._device)

    def text(self, audio_path: str) -> str:
        result = self._model.transcribe(
            audio_path,
            fp16=(self._device == "cuda"),
            # Both are required; neither alone yields an annotation.
            suppress_tokens=[],
            initial_prompt=self.prompt,
        )
        return str(result["text"]).strip()

    def delta(
        self,
        gesture: str,
        control_path: str,
        tagged_path: str,
        known_vocabulary: frozenset[str] | None = None,
    ) -> AsrDelta:
        control = self.text(control_path)
        tagged = self.text(tagged_path)
        return AsrDelta(
            gesture=gesture,
            control_text=control,
            tagged_text=tagged,
            # Diff only the spoken words; annotations are a separate channel.
            added=added_tokens(
                strip_annotations(control), strip_annotations(tagged), known_vocabulary
            ),
            annotations=annotations_in(tagged),
            control_annotations=annotations_in(control),
        )
