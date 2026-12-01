from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from pathlib import Path

from m_kokoro.audio_output import AudioOutput
from m_kokoro.config import Config
from m_kokoro.protocol import ProtocolError, parse_message, serialize_message
from m_kokoro.speech_pipeline import SpeechPipeline

log = logging.getLogger(__name__)

VOICES = [
    "af_heart",
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
    "jf_alpha",
    "jf_gongitsune",
    "jf_nezumi",
    "jf_tebukuro",
    "jm_kumo",
    "zf_xiaobei",
    "zf_xiaoni",
    "zf_xiaoxiao",
    "zf_xiaoyi",
    "zm_yunjian",
    "zm_yunxi",
    "zm_yunxia",
    "zm_yunyang",
    "ef_dora",
    "em_alex",
    "em_santa",
    "ff_siwis",
    "hf_alpha",
    "hf_beta",
    "hm_omega",
    "hm_psi",
    "if_sara",
    "im_nicola",
    "pf_dora",
    "pm_alex",
    "pm_santa",
]


class Server:
    def __init__(
        self,
        socket_path: Path,
        speech_pipeline: SpeechPipeline,
        audio_output: AudioOutput,
        config: Config,
    ):
        self._socket_path = socket_path
        self._pipeline = speech_pipeline
        self._audio_output = audio_output
        self._config = config
        self._server: asyncio.AbstractServer | None = None
        self._connections: dict[str, asyncio.StreamWriter] = {}
        self._connection_voices: dict[str, str] = {}
        self._generation_task: asyncio.Task | None = None
        self._inference_lock = asyncio.Lock()
        self._kokoro_pipeline = None
        self._voice = config.voice
        self._speed = config.speed

    async def start(self) -> None:
        self._check_stale_socket()
        self._server = await asyncio.start_unix_server(
            self._handle_connection, path=str(self._socket_path)
        )
        self._generation_task = asyncio.create_task(self._generation_worker())
        log.info("Listening on %s", self._socket_path)

    async def stop(self) -> None:
        if self._generation_task:
            self._generation_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._generation_task
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        for writer in self._connections.values():
            writer.close()
        self._connections.clear()
        if self._socket_path.exists():
            self._socket_path.unlink()
        log.info("Server stopped")

    def load_model(self) -> None:
        from kokoro import KPipeline

        log.info("Loading Kokoro pipeline (lang_code=%s)...", self._config.lang_code)
        self._kokoro_pipeline = KPipeline(lang_code=self._config.lang_code)
        log.info("Kokoro pipeline loaded")

    def _check_stale_socket(self) -> None:
        if not self._socket_path.exists():
            return
        import socket

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(str(self._socket_path))
            sock.close()
            raise RuntimeError("Another m-kokorod instance is already running")
        except ConnectionRefusedError:
            log.info("Removing stale socket file: %s", self._socket_path)
            self._socket_path.unlink()
        except OSError:
            log.info("Removing stale socket file: %s", self._socket_path)
            self._socket_path.unlink()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        conn_id = str(uuid.uuid4())
        self._connections[conn_id] = writer
        log.info("Client connected: %s", conn_id)
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                await self._dispatch(conn_id, line.decode("utf-8").strip())
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("Error handling client %s", conn_id)
        finally:
            self._pipeline.disconnect(conn_id)
            self._connections.pop(conn_id, None)
            self._connection_voices.pop(conn_id, None)
            writer.close()
            log.info("Client disconnected: %s", conn_id)

    async def _dispatch(self, conn_id: str, raw: str) -> None:
        try:
            msg = parse_message(raw)
        except ProtocolError as e:
            await self._send(
                conn_id,
                {"type": "error", "error": "invalid_message", "message": str(e)},
            )
            return

        msg_type = msg["type"]
        msg_id = msg.get("id")

        try:
            if msg_type == "stream_text":
                voice = msg["voice"]
                if voice == "default" and conn_id in self._connection_voices:
                    voice = self._connection_voices[conn_id]
                if voice == "default":
                    voice = self._voice
                voice_explicit = voice != "default"
                self._pipeline.append_text(
                    msg["session"],
                    msg["text"],
                    connection_id=conn_id,
                    voice=voice,
                    voice_explicit=voice_explicit,
                )

            elif msg_type == "end_stream":
                session_id = msg["session"]
                state = self._pipeline.get_session(session_id)
                if state is None or state.connection_id != conn_id:
                    return
                self._pipeline.flush_session(session_id)
                self._pipeline.submit_sentinel(session_id)

            elif msg_type == "speak":
                voice = msg["voice"]
                if voice == "default" and conn_id in self._connection_voices:
                    voice = self._connection_voices[conn_id]
                if voice == "default":
                    voice = self._voice
                session_id = f"_speak_{uuid.uuid4().hex[:8]}"
                self._pipeline.append_text(
                    session_id,
                    msg["text"],
                    connection_id=conn_id,
                    voice=voice,
                    voice_explicit=True,
                )
                self._pipeline.flush_session(session_id)
                self._pipeline.submit_sentinel(session_id)
                await self._send(conn_id, {"type": "ok", "id": msg_id})

            elif msg_type == "stop":
                session = msg.get("session")
                if session:
                    await self._send_to_session(session, {"type": "done", "session": session})
                    self._pipeline.stop_session(session)
                else:
                    for sid in self._pipeline.active_sessions():
                        await self._send_to_session(sid, {"type": "done", "session": sid})
                    self._pipeline.stop_all()
                await self._send(conn_id, {"type": "ok", "id": msg_id})

            elif msg_type == "set_voice":
                voice_name = msg["voice"]
                if voice_name not in VOICES:
                    await self._send(
                        conn_id,
                        {
                            "type": "error",
                            "id": msg_id,
                            "error": "voice_not_found",
                            "message": f"Voice '{voice_name}' not found",
                        },
                    )
                    return
                self._connection_voices[conn_id] = voice_name
                await self._send(conn_id, {"type": "ok", "id": msg_id})

            elif msg_type == "list_voices":
                await self._send(
                    conn_id,
                    {"type": "result", "id": msg_id, "data": {"voices": VOICES}},
                )

            elif msg_type == "status":
                data = self._build_status()
                await self._send(
                    conn_id,
                    {"type": "result", "id": msg_id, "data": data},
                )

            elif msg_type == "set_param":
                if msg["param"] == "speed":
                    self._speed = msg["value"]
                log.info("Parameter %s set to %s", msg["param"], msg["value"])
                await self._send(conn_id, {"type": "ok", "id": msg_id})

        except ValueError as e:
            error_code = (
                str(e) if str(e) in ("session_conflict", "queue_full") else "internal_error"
            )
            await self._send(
                conn_id,
                {"type": "error", "id": msg_id, "error": error_code, "message": str(e)},
            )

    async def _send(self, conn_id: str, msg: dict) -> None:
        writer = self._connections.get(conn_id)
        if writer is None:
            return
        try:
            writer.write(serialize_message(msg).encode("utf-8"))
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError):
            log.warning("Failed to send to disconnected client %s", conn_id)

    async def _send_to_session(self, session_id: str, msg: dict) -> None:
        state = self._pipeline.get_session(session_id)
        if state:
            await self._send(state.connection_id, msg)

    async def _generation_worker(self) -> None:
        while True:
            item = await self._pipeline.wait_for_segment()

            if item.sentinel:
                await self._send_to_session(
                    item.session_id,
                    {"type": "done", "session": item.session_id},
                )
                self._pipeline.destroy_session(item.session_id)
                self._pipeline.clear_cancel(item.session_id)
                continue

            if not self._pipeline.has_session(item.session_id):
                self._pipeline.clear_cancel(item.session_id)
                continue

            self._pipeline.clear_cancel(item.session_id)
            await self._send_to_session(
                item.session_id,
                {"type": "speaking", "session": item.session_id, "text": item.text},
            )

            try:
                if self._kokoro_pipeline is None:
                    await self._send_to_session(
                        item.session_id,
                        {
                            "type": "error",
                            "error": "internal_error",
                            "message": "Pipeline not loaded",
                        },
                    )
                    continue

                async with self._inference_lock:
                    await asyncio.to_thread(
                        self._run_inference,
                        item,
                    )

            except Exception:
                log.exception("Inference error for segment: %s", item.text[:50])
                await self._send_to_session(
                    item.session_id,
                    {
                        "type": "error",
                        "error": "internal_error",
                        "message": "Inference failed",
                    },
                )

            cancelled = self._pipeline.is_cancelled(item.session_id)
            self._pipeline.clear_cancel(item.session_id)
            if not cancelled:
                await self._send_to_session(
                    item.session_id,
                    {"type": "finished", "session": item.session_id},
                )

    def _run_inference(self, item: object) -> None:
        import numpy as np

        voice = item.voice if item.voice != "default" else self._voice
        generator = self._kokoro_pipeline(
            item.text,
            voice=voice,
            speed=self._speed,
        )
        for _gs, _ps, audio in generator:
            if self._pipeline.is_cancelled(item.session_id):
                break
            if audio is not None:
                if hasattr(audio, "numpy"):
                    audio = audio.cpu().numpy()
                audio_np = np.asarray(audio, dtype=np.float32)
                self._audio_output.push_chunk(audio_np)

    def _build_status(self) -> dict:
        return {
            "model": "kokoro-82m",
            "voice": self._voice,
            "lang_code": self._config.lang_code,
            "speaking": self._pipeline.queued_segments() > 0 or not self._audio_output.is_idle(),
            "active_sessions": self._pipeline.active_sessions(),
            "queued_segments": self._pipeline.queued_segments(),
            "speed": self._speed,
        }
