from pathlib import Path

from fish_tts.config import load_config


def test_load_config_from_string(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """\
[server]
socket_path = "/run/user/1000/fish-tts.sock"

[model]
checkpoint_path = "/home/user/models/openaudio-s1-mini"
compile = true
half = true

[voice]
reference_audio = "/home/user/ref.wav"
reference_transcript = "Hello there."

[audio]
device_match = "AirPods"
sample_rate = 44100
"""
    )
    config = load_config(config_file)
    assert config.server.socket_path == Path("/run/user/1000/fish-tts.sock")
    assert config.model.checkpoint_path == Path("/home/user/models/openaudio-s1-mini")
    assert config.model.compile is True
    assert config.model.half is True
    assert config.voice.reference_audio == Path("/home/user/ref.wav")
    assert config.voice.reference_transcript == "Hello there."
    assert config.audio.device_match == "AirPods"
    assert config.audio.sample_rate == 44100


def test_load_config_defaults(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """\
[model]
checkpoint_path = "/home/user/models/openaudio-s1-mini"
"""
    )
    config = load_config(config_file)
    assert config.server.socket_path == Path("/run/user/1000/fish-tts.sock")
    assert config.model.compile is True
    assert config.model.half is True
    assert config.voice.reference_audio is None
    assert config.audio.device_match == "AirPods"
    assert config.audio.sample_rate == 44100


def test_config_expands_tilde(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """\
[model]
checkpoint_path = "~/models/openaudio-s1-mini"
"""
    )
    config = load_config(config_file)
    assert "~" not in str(config.model.checkpoint_path)
    assert config.model.checkpoint_path.is_absolute()
