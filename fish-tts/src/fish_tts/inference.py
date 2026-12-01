from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
import torch
import torchaudio

# fish-speech calls torchaudio.list_audio_backends() which was removed in torchaudio 2.10.
# Patch it before importing fish-speech so ReferenceLoader.__init__ doesn't crash.
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

log = logging.getLogger(__name__)


class TTSEngine:
    def __init__(self, checkpoint_path: Path, compile: bool, half: bool):
        self.checkpoint_path = checkpoint_path
        self.compile = compile
        self.precision = torch.half if half else torch.bfloat16
        self._llama_queue = None
        self._decoder_model = None
        self._engine: TTSInferenceEngine | None = None

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        log.info("Loading model from %s", self.checkpoint_path)
        self._llama_queue = launch_thread_safe_queue(
            checkpoint_path=str(self.checkpoint_path),
            device="cuda",
            precision=self.precision,
            compile=self.compile,
        )
        self._decoder_model = load_decoder_model(
            config_name="modded_dac_vq",
            checkpoint_path=str(self.checkpoint_path / "codec.pth"),
            device="cuda",
        )
        self._engine = TTSInferenceEngine(
            llama_queue=self._llama_queue,
            decoder_model=self._decoder_model,
            precision=self.precision,
            compile=self.compile,
        )
        log.info("Model loaded")

    def unload(self) -> None:
        if not self.is_loaded:
            return
        log.info("Unloading model")
        if self._llama_queue is not None:
            self._llama_queue.put(None)
        self._engine = None
        self._decoder_model = None
        self._llama_queue = None
        torch.cuda.empty_cache()
        gc.collect()
        log.info("Model unloaded")

    def synthesize(
        self,
        text: str,
        reference_audio: bytes | None = None,
        reference_text: str | None = None,
    ) -> tuple[int, np.ndarray]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded — call load() first")

        references = []
        if reference_audio is not None and reference_text is not None:
            references.append(ServeReferenceAudio(audio=reference_audio, text=reference_text))

        request = ServeTTSRequest(
            text=text,
            references=references,
            max_new_tokens=1024,
            chunk_length=200,
            top_p=0.8,
            repetition_penalty=1.1,
            temperature=0.8,
        )

        for result in self._engine.inference(request):
            if result.code == "final":
                return result.audio
            if result.code == "error":
                raise result.error

        raise RuntimeError("Inference produced no output")
