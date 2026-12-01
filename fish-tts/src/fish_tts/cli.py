from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import typer

from fish_tts.audio import AudioPlayer
from fish_tts.config import load_config
from fish_tts.inference import TTSEngine
from fish_tts.server import FishTTSServer

app = typer.Typer(add_completion=False)

CONFIG_OPTION = typer.Option(
    Path("~/.config/fish-tts/config.toml").expanduser(),
    "--config",
    "-c",
    help="Config file path",
)


@app.command()
def serve(config: Path = CONFIG_OPTION) -> None:
    """Start the fish-tts daemon."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(config)

    engine = TTSEngine(
        checkpoint_path=cfg.model.checkpoint_path,
        compile=cfg.model.compile,
        half=cfg.model.half,
    )

    # Pre-load voice reference if configured
    if cfg.voice.reference_audio is not None:
        ref_bytes = cfg.voice.reference_audio.read_bytes()
        original_synthesize = engine.synthesize

        def synthesize_with_ref(text: str) -> tuple:
            return original_synthesize(
                text,
                reference_audio=ref_bytes,
                reference_text=cfg.voice.reference_transcript,
            )

        engine.synthesize = synthesize_with_ref  # type: ignore[assignment]

    player = AudioPlayer(
        device_match=cfg.audio.device_match,
        sample_rate=cfg.audio.sample_rate,
    )
    server = FishTTSServer(cfg.server.socket_path, engine, player)
    asyncio.run(server.start())


if __name__ == "__main__":
    app()
