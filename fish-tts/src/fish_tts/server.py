from __future__ import annotations

import asyncio
import logging
from pathlib import Path

log = logging.getLogger(__name__)


class FishTTSServer:
    def __init__(self, socket_path: Path, engine, player):
        self.socket_path = socket_path
        self.engine = engine
        self.player = player
        self._server: asyncio.AbstractServer | None = None
        self._active_client: bool = False
        self._should_stop = asyncio.Event()

    async def start(self) -> None:
        self.socket_path.unlink(missing_ok=True)
        self._server = await asyncio.start_unix_server(
            self._handle_client, path=str(self.socket_path)
        )
        log.info("Listening on %s", self.socket_path)
        async with self._server:
            await self._should_stop.wait()

    def stop(self) -> None:
        self._should_stop.set()
        if self._server is not None:
            self._server.close()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if self._active_client:
            writer.write(b"BUSY\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            return

        self._active_client = True
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self.engine.load)
            writer.write(b"READY\n")
            await writer.drain()

            while True:
                line = await reader.readline()
                if not line:
                    break
                text = line.decode("utf-8").strip()
                if not text:
                    continue
                try:
                    sr, audio = await loop.run_in_executor(None, self.engine.synthesize, text)
                    await loop.run_in_executor(None, self.player.play, audio)
                    writer.write(b"OK\n")
                    await writer.drain()
                except Exception as e:
                    log.exception("Error processing phrase")
                    writer.write(f"ERR: {e}\n".encode())
                    await writer.drain()
        finally:
            self.engine.unload()
            self._active_client = False
            writer.close()
            await writer.wait_closed()
