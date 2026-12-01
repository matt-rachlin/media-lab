from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass

from m_kokoro.audio_output import AudioOutput
from m_kokoro.sentence_detector import extract_sentences

log = logging.getLogger(__name__)


@dataclass
class SessionState:
    session_id: str
    connection_id: str
    text_buffer: str = ""
    voice: str = "default"
    cancelled: bool = False


@dataclass
class QueueItem:
    session_id: str
    connection_id: str
    text: str
    voice: str
    sentinel: bool = False


class SpeechPipeline:
    def __init__(self, audio_output: AudioOutput, max_queue_size: int = 10):
        self._audio_output = audio_output
        self._max_queue_size = max_queue_size
        self._sessions: dict[str, SessionState] = {}
        self._queue: deque[QueueItem] = deque()
        self._queue_event = asyncio.Event()
        self._cancelled_sessions: set[str] = set()

    def create_session(self, session_id: str, connection_id: str) -> None:
        existing = self._sessions.get(session_id)
        if existing is not None:
            if existing.connection_id != connection_id:
                raise ValueError("session_conflict")
            return
        self._sessions[session_id] = SessionState(
            session_id=session_id, connection_id=connection_id
        )

    def has_session(self, session_id: str) -> bool:
        return session_id in self._sessions

    def get_session(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def destroy_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._queue = deque(item for item in self._queue if item.session_id != session_id)

    def append_text(
        self,
        session_id: str,
        text: str,
        *,
        connection_id: str | None = None,
        voice: str = "default",
        voice_explicit: bool = False,
    ) -> list[str]:
        if not self.has_session(session_id):
            if connection_id is None:
                raise ValueError(f"No session {session_id} and no connection_id to create one")
            self.create_session(session_id, connection_id)

        state = self._sessions[session_id]
        state.text_buffer += text
        if voice_explicit:
            state.voice = voice

        sentences, remainder = extract_sentences(state.text_buffer)

        submitted: list[str] = []
        for sentence in sentences:
            try:
                self.submit_segment(session_id, sentence, state.voice)
                submitted.append(sentence)
            except ValueError:
                unsubmitted = sentences[len(submitted) :]
                state.text_buffer = " ".join(unsubmitted) + (" " if remainder else "") + remainder
                raise

        state.text_buffer = remainder
        return submitted

    def flush_session(self, session_id: str) -> list[str]:
        state = self._sessions.get(session_id)
        if state is None:
            return []

        sentences, remainder = extract_sentences(state.text_buffer, force_flush=True)

        submitted: list[str] = []
        for sentence in sentences:
            try:
                self.submit_segment(session_id, sentence, state.voice)
                submitted.append(sentence)
            except ValueError:
                unsubmitted = sentences[len(submitted) :]
                state.text_buffer = " ".join(unsubmitted) + (" " if remainder else "") + remainder
                raise

        state.text_buffer = remainder
        return submitted

    def submit_segment(self, session_id: str, text: str, voice: str) -> None:
        if self.queued_segments() >= self._max_queue_size:
            raise ValueError("queue_full")

        state = self._sessions.get(session_id)
        connection_id = state.connection_id if state else "unknown"
        self._queue.append(
            QueueItem(
                session_id=session_id,
                connection_id=connection_id,
                text=text,
                voice=voice,
            )
        )
        self._queue_event.set()

    def submit_sentinel(self, session_id: str) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            return
        self._queue.append(
            QueueItem(
                session_id=session_id,
                connection_id=state.connection_id,
                text="",
                voice="",
                sentinel=True,
            )
        )
        self._queue_event.set()

    def queued_segments(self) -> int:
        return sum(1 for item in self._queue if not item.sentinel)

    def next_segment(self) -> QueueItem | None:
        if self._queue:
            return self._queue.popleft()
        return None

    async def wait_for_segment(self) -> QueueItem:
        while True:
            item = self.next_segment()
            if item is not None:
                return item
            self._queue_event.clear()
            await self._queue_event.wait()

    def stop_session(self, session_id: str) -> None:
        self._cancelled_sessions.add(session_id)
        self._queue = deque(item for item in self._queue if item.session_id != session_id)
        self._audio_output.clear()
        self.destroy_session(session_id)

    def stop_all(self) -> None:
        session_ids = list(self._sessions.keys())
        self._queue.clear()
        self._audio_output.clear()
        self._cancelled_sessions.update(session_ids)
        for sid in session_ids:
            self._sessions.pop(sid, None)

    def disconnect(self, connection_id: str) -> None:
        to_remove = [
            sid for sid, state in self._sessions.items() if state.connection_id == connection_id
        ]
        for sid in to_remove:
            self._cancelled_sessions.add(sid)
            self.destroy_session(sid)
        if to_remove:
            self._audio_output.clear()

    def cancel_session(self, session_id: str) -> None:
        self._cancelled_sessions.add(session_id)

    def cancel_all(self) -> None:
        self._cancelled_sessions.update(self._sessions.keys())

    def is_cancelled(self, session_id: str) -> bool:
        return session_id in self._cancelled_sessions

    def clear_cancel(self, session_id: str) -> None:
        self._cancelled_sessions.discard(session_id)

    def active_sessions(self) -> list[str]:
        return list(self._sessions.keys())
