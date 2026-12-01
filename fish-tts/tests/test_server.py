import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from fish_tts.server import FishTTSServer


@pytest.fixture
def socket_path(tmp_path: Path) -> Path:
    return tmp_path / "test.sock"


@pytest.fixture
def fake_engine():
    engine = MagicMock()
    engine.is_loaded = False
    engine.load = MagicMock(side_effect=lambda: setattr(engine, "is_loaded", True))
    engine.unload = MagicMock(side_effect=lambda: setattr(engine, "is_loaded", False))
    engine.synthesize.return_value = (44100, np.zeros(44100, dtype=np.float32))
    return engine


@pytest.fixture
def fake_player():
    return MagicMock()


@pytest.mark.asyncio
async def test_server_ready_on_connect(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    line = await asyncio.wait_for(reader.readline(), timeout=2)
    assert line == b"READY\n"
    fake_engine.load.assert_called_once()

    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.1)
    fake_engine.unload.assert_called_once()

    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_processes_phrase(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    await reader.readline()  # READY

    writer.write(b"Hello world\n")
    await writer.drain()
    line = await asyncio.wait_for(reader.readline(), timeout=5)
    assert line == b"OK\n"
    fake_engine.synthesize.assert_called_once_with("Hello world")
    fake_player.play.assert_called_once()

    writer.close()
    await writer.wait_closed()
    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_rejects_second_client(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader1, writer1 = await asyncio.open_unix_connection(str(socket_path))
    await reader1.readline()  # READY

    reader2, writer2 = await asyncio.open_unix_connection(str(socket_path))
    line = await asyncio.wait_for(reader2.readline(), timeout=2)
    assert line == b"BUSY\n"

    # Second connection should be closed by server
    data = await reader2.read(1)
    assert data == b""  # EOF

    writer1.close()
    await writer1.wait_closed()
    writer2.close()
    await writer2.wait_closed()
    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_skips_empty_lines(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    await reader.readline()  # READY

    writer.write(b"\n\n")
    await writer.drain()

    writer.write(b"Hello\n")
    await writer.drain()
    line = await asyncio.wait_for(reader.readline(), timeout=5)
    assert line == b"OK\n"
    fake_engine.synthesize.assert_called_once_with("Hello")

    writer.close()
    await writer.wait_closed()
    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_sends_error_on_inference_failure(socket_path, fake_engine, fake_player):
    fake_engine.synthesize.side_effect = RuntimeError("CUDA OOM")
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    await reader.readline()  # READY

    writer.write(b"Hello\n")
    await writer.drain()
    line = await asyncio.wait_for(reader.readline(), timeout=5)
    assert line.startswith(b"ERR: ")

    writer.close()
    await writer.wait_closed()
    server.stop()
    await task
