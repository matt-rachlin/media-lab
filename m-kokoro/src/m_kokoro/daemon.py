from __future__ import annotations

import asyncio
import logging
import signal
import sys
from pathlib import Path

from m_kokoro.audio_output import AudioOutput
from m_kokoro.config import load_config
from m_kokoro.server import Server
from m_kokoro.speech_pipeline import SpeechPipeline

log = logging.getLogger("m_kokoro")


def _parse_args() -> dict:
    import argparse

    parser = argparse.ArgumentParser(description="m-kokoro TTS daemon")
    parser.add_argument("--socket", help="Unix socket path")
    parser.add_argument("--device", help="Audio output device name or index")
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        help="Log level",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path.home() / ".config/m-kokoro/config.toml",
        help="Config file path",
    )
    args = parser.parse_args()

    overrides = {}
    if args.socket:
        overrides["socket_path"] = args.socket
    if args.device:
        overrides["audio_device"] = args.device
    if args.log_level:
        overrides["log_level"] = args.log_level

    return {"config_path": args.config, "overrides": overrides}


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )


async def _run(cfg) -> None:
    audio_output = AudioOutput(
        sample_rate=cfg.sample_rate,
        channels=1,
        block_size=cfg.block_size,
        device=cfg.audio_device,
    )
    pipeline = SpeechPipeline(audio_output=audio_output)
    server = Server(
        socket_path=cfg.socket_path,
        speech_pipeline=pipeline,
        audio_output=audio_output,
        config=cfg,
    )

    loop = asyncio.get_event_loop()
    shutdown_event = asyncio.Event()

    def _signal_handler() -> None:
        log.info("Received shutdown signal")
        shutdown_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _signal_handler)

    audio_output.start()

    log.info("Loading Kokoro model...")
    await asyncio.to_thread(server.load_model)

    await server.start()

    try:
        import sdnotify

        sdnotify.SystemdNotifier().notify("READY=1")
        log.info("Sent sd_notify READY=1")
    except ImportError:
        pass

    log.info("Daemon ready")

    await shutdown_event.wait()

    log.info("Shutting down...")
    pipeline.cancel_all()
    for _ in range(10):
        if audio_output.is_idle():
            break
        await asyncio.sleep(0.1)
    pipeline.stop_all()
    audio_output.stop()
    await server.stop()
    log.info("Shutdown complete")


def main() -> None:
    parsed = _parse_args()
    cfg = load_config(
        config_path=parsed["config_path"],
        overrides=parsed["overrides"],
    )
    _setup_logging(cfg.log_level)
    asyncio.run(_run(cfg))


if __name__ == "__main__":
    main()
