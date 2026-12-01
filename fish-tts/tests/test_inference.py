from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from fish_tts.inference import TTSEngine


@dataclass
class FakeResult:
    code: str
    audio: tuple | None = None
    error: Exception | None = None


@patch("fish_tts.inference.load_decoder_model")
@patch("fish_tts.inference.launch_thread_safe_queue")
@patch("fish_tts.inference.TTSInferenceEngine")
def test_engine_load_unload(mock_engine_cls, mock_launch, mock_load_decoder):
    mock_launch.return_value = MagicMock()
    mock_load_decoder.return_value = MagicMock()
    mock_engine_cls.return_value = MagicMock()

    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    engine.load()
    mock_launch.assert_called_once()
    mock_load_decoder.assert_called_once()
    mock_engine_cls.assert_called_once()
    assert engine.is_loaded

    engine.unload()
    assert not engine.is_loaded


@patch("fish_tts.inference.load_decoder_model")
@patch("fish_tts.inference.launch_thread_safe_queue")
@patch("fish_tts.inference.TTSInferenceEngine")
def test_engine_synthesize(mock_engine_cls, mock_launch, mock_load_decoder):
    mock_launch.return_value = MagicMock()
    mock_load_decoder.return_value = MagicMock()

    fake_audio = np.zeros(44100, dtype=np.float32)
    mock_engine = MagicMock()
    mock_engine.inference.return_value = [FakeResult(code="final", audio=(44100, fake_audio))]
    mock_engine_cls.return_value = mock_engine

    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    engine.load()
    sr, audio = engine.synthesize("Hello world")
    assert sr == 44100
    np.testing.assert_array_equal(audio, fake_audio)


@patch("fish_tts.inference.load_decoder_model")
@patch("fish_tts.inference.launch_thread_safe_queue")
@patch("fish_tts.inference.TTSInferenceEngine")
def test_engine_synthesize_with_reference(mock_engine_cls, mock_launch, mock_load_decoder):
    mock_launch.return_value = MagicMock()
    mock_load_decoder.return_value = MagicMock()

    fake_audio = np.zeros(44100, dtype=np.float32)
    mock_engine = MagicMock()
    mock_engine.inference.return_value = [FakeResult(code="final", audio=(44100, fake_audio))]
    mock_engine_cls.return_value = mock_engine

    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    engine.load()
    sr, audio = engine.synthesize("Hello", reference_audio=b"fake_wav_bytes", reference_text="Hi")
    assert sr == 44100

    # Verify the request passed to the engine had references
    call_args = mock_engine.inference.call_args[0][0]
    assert len(call_args.references) == 1


def test_engine_synthesize_raises_when_not_loaded():
    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    try:
        engine.synthesize("Hello")
        raise AssertionError("Should have raised")
    except RuntimeError as e:
        assert "not loaded" in str(e).lower()
