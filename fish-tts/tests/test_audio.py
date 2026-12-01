from unittest.mock import patch

import numpy as np

from fish_tts.audio import AudioPlayer, find_device


def test_find_device_matches_substring():
    fake_devices = [
        {"name": "Nommo Chroma Analog Stereo", "max_output_channels": 2},
        {"name": "AirPods Pro", "max_output_channels": 2},
        {"name": "Arctis Pro Wireless", "max_output_channels": 2},
    ]
    with patch("fish_tts.audio.sd.query_devices", return_value=fake_devices):
        idx = find_device("AirPods")
        assert idx == 1


def test_find_device_returns_none_when_not_found():
    fake_devices = [
        {"name": "Nommo Chroma Analog Stereo", "max_output_channels": 2},
    ]
    with patch("fish_tts.audio.sd.query_devices", return_value=fake_devices):
        idx = find_device("AirPods")
        assert idx is None


def test_find_device_skips_input_only():
    fake_devices = [
        {"name": "AirPods Pro Input", "max_output_channels": 0},
        {"name": "AirPods Pro", "max_output_channels": 2},
    ]
    with patch("fish_tts.audio.sd.query_devices", return_value=fake_devices):
        idx = find_device("AirPods")
        assert idx == 1


def test_audio_player_play_calls_sounddevice():
    audio = np.zeros(44100, dtype=np.float32)
    with patch("fish_tts.audio.sd") as mock_sd:
        mock_sd.query_devices.return_value = [
            {"name": "AirPods Pro", "max_output_channels": 2},
        ]
        player = AudioPlayer(device_match="AirPods", sample_rate=44100)
        player.play(audio)
        mock_sd.play.assert_called_once()
        mock_sd.wait.assert_called_once()
        call_args = mock_sd.play.call_args
        np.testing.assert_array_equal(call_args[0][0], audio)
        assert call_args[1]["samplerate"] == 44100
        assert call_args[1]["device"] == 0
