"""Gesture detection over generated speech, using AST fine-tuned on AudioSet.

AST (``MIT/ast-finetuned-audioset-10-10-0.4593``, BSD-3-Clause) is a supervised
multi-label classifier over AudioSet's 527 classes, which happen to include
almost every paralinguistic gesture the expressive TTS models can emit. We use
it rather than an audio LLM because "did a laugh occur" is a classification
problem, and this answers it cheaply enough to run over an entire corpus.

Position is recovered by running the classifier over overlapping windows and
keeping the per-window scores, so we can tell not just whether the gesture
fired but roughly where.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from numpy.typing import NDArray

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
SAMPLE_RATE = 16_000

#: Canonical gesture -> the AudioSet class names that count as evidence for it.
#: Verified against the model's own ``config.json`` id2label map.
GESTURE_TO_AUDIOSET: dict[str, tuple[str, ...]] = {
    "laugh": ("Laughter", "Belly laugh", "Giggle", "Snicker", "Chuckle, chortle"),
    "chuckle": ("Chuckle, chortle", "Snicker", "Giggle", "Laughter"),
    "sigh": ("Sigh",),
    "gasp": ("Gasp", "Pant"),
    "cough": ("Cough",),
    "groan": ("Groan", "Grunt"),
    "sniff": ("Sniff", "Snort"),
    "clear_throat": ("Throat clearing",),
    "breath": ("Breathing", "Pant", "Wheeze"),
    "sneeze": ("Sneeze",),
    "whisper": ("Whispering",),
    "cry": ("Crying, sobbing", "Whimper", "Wail, moan"),
}

#: Classes that indicate the clip is not clean single-speaker speech at all.
#: Useful as a corpus filter: a "laugh" that is really an audience is not a
#: gesture the TTS produced.
CONTAMINANT_CLASSES: tuple[str, ...] = ("Applause", "Crowd", "Cheering", "Music", "Silence")

#: Gestures we have no AudioSet class for. Reported as unsupported rather than
#: silently scored zero, which would look like a model failure.
UNSUPPORTED: frozenset[str] = frozenset({"shush"})


@dataclass(frozen=True)
class Detection:
    """Evidence for one gesture in one clip."""

    gesture: str
    peak_score: float
    """Highest score across all windows, 0.0-1.0."""

    peak_position: float
    """Where the peak sat, as a fraction of clip duration."""

    window_scores: tuple[float, ...]
    """Per-window scores, in time order."""


class GestureDetector:
    """Windowed AudioSet classification over a speech clip."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        window_seconds: float = 1.6,
        hop_seconds: float = 0.4,
    ) -> None:
        self.model_id = model_id
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds

    @cached_property
    def _pipeline(self) -> tuple[Any, Any]:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            extractor = ASTFeatureExtractor.from_pretrained(self.model_id)
            model = ASTForAudioClassification.from_pretrained(self.model_id)
        model.eval()  # type: ignore[no-untyped-call]
        return extractor, model

    @cached_property
    def _label_index(self) -> dict[str, int]:
        _, model = self._pipeline
        id2label: dict[int, str] = model.config.id2label
        return {label: idx for idx, label in id2label.items()}

    def _windows(self, audio: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        win = int(self.window_seconds * SAMPLE_RATE)
        hop = int(self.hop_seconds * SAMPLE_RATE)
        if len(audio) <= win:
            return [audio]
        starts = range(0, len(audio) - win + 1, hop)
        return [audio[s : s + win] for s in starts]

    def detect(
        self, audio: NDArray[np.float32], gestures: list[str] | None = None
    ) -> dict[str, Detection]:
        """Score ``audio`` (mono, 16 kHz float32) for each requested gesture."""
        import torch

        wanted = list(gestures) if gestures is not None else list(GESTURE_TO_AUDIOSET)
        supported = [g for g in wanted if g in GESTURE_TO_AUDIOSET]
        if not supported:
            return {}

        extractor, model = self._pipeline
        windows = self._windows(audio)

        inputs = extractor([w for w in windows], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        # AudioSet is multi-label, so sigmoid rather than softmax.
        probs = torch.sigmoid(logits).numpy()

        n = len(windows)
        results: dict[str, Detection] = {}
        for gesture in supported:
            idxs = [
                self._label_index[name]
                for name in GESTURE_TO_AUDIOSET[gesture]
                if name in self._label_index
            ]
            if not idxs:
                continue
            per_window = probs[:, idxs].max(axis=1)
            peak = int(per_window.argmax())
            results[gesture] = Detection(
                gesture=gesture,
                peak_score=float(per_window[peak]),
                peak_position=(peak / (n - 1)) if n > 1 else 0.0,
                window_scores=tuple(float(x) for x in per_window),
            )
        return results


def load_audio(path: str) -> NDArray[np.float32]:
    """Read ``path`` as mono float32 at 16 kHz, resampling if needed."""
    import soundfile as sf

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono: NDArray[np.float32] = data.mean(axis=1)
    if rate != SAMPLE_RATE:
        # Linear resample is adequate here: AST works off a mel spectrogram and
        # we are classifying broad events, not measuring fidelity.
        duration = len(mono) / rate
        target_len = int(duration * SAMPLE_RATE)
        mono = np.interp(
            np.linspace(0, len(mono), target_len, endpoint=False),
            np.arange(len(mono)),
            mono,
        ).astype(np.float32)
    return mono
