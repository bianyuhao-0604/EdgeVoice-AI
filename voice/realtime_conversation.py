from __future__ import annotations

from dataclasses import dataclass
import logging
import queue
import threading
from typing import Any

from voice.assistant import VoiceTurnResult
from voice.realtime_vad import SavedSpeechSegment

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SegmentTurn:
    segment_id: int
    result: VoiceTurnResult


class RealtimeConversation:
    def __init__(
        self,
        assistant: Any,
        player: Any | None = None,
        queue_size: int = 4,
    ):
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        self.assistant = assistant
        self.player = player
        self.results: list[SegmentTurn] = []
        self.dropped_segments = 0
        self.playback_errors = 0
        self.processing_errors = 0
        self._segments: queue.Queue[SavedSpeechSegment | None] = queue.Queue(maxsize=queue_size)
        self._worker: threading.Thread | None = None
        self._started = False
        self._closing = False
        self._state_lock = threading.Lock()
        self._active_interrupt: threading.Event | None = None

    @property
    def worker_is_alive(self) -> bool:
        return bool(self._worker is not None and self._worker.is_alive())

    def start(self) -> None:
        if self._started:
            raise RuntimeError("Realtime conversation can only be started once")
        self._started = True
        self._worker = threading.Thread(
            target=self._process_loop,
            name="realtime-conversation",
            daemon=True,
        )
        self._worker.start()

    def submit(self, segment: SavedSpeechSegment) -> bool:
        with self._state_lock:
            if self._closing:
                self.dropped_segments += 1
                LOGGER.warning(
                    "[WARNING] Conversation closing: segment_id=%d dropped_segments=%d",
                    segment.segment_id,
                    self.dropped_segments,
                )
                return False
            if not self.worker_is_alive:
                raise RuntimeError("Realtime conversation is not running")
            try:
                self._segments.put_nowait(segment)
                return True
            except queue.Full:
                self.dropped_segments += 1
                LOGGER.warning(
                    "[WARNING] Conversation queue overflow: segment_id=%d dropped_segments=%d",
                    segment.segment_id,
                    self.dropped_segments,
                )
                return False

    def interrupt(self) -> None:
        with self._state_lock:
            if self._active_interrupt is not None:
                self._active_interrupt.set()
        self.assistant.interrupt()
        if self.player is not None:
            self.player.stop()

    def close(self, timeout: float = 5.0) -> None:
        worker = self._worker
        if worker is None:
            return
        with self._state_lock:
            self._closing = True
        try:
            self._segments.put(None, timeout=timeout)
        except queue.Full as error:
            raise RuntimeError("Realtime conversation close timed out while enqueueing sentinel") from error
        worker.join(timeout=timeout)
        if worker.is_alive():
            raise RuntimeError("Realtime conversation worker did not exit")
        self._worker = None

    def _process_loop(self) -> None:
        while True:
            segment = self._segments.get()
            if segment is None:
                return
            interrupt_event = threading.Event()
            with self._state_lock:
                self._active_interrupt = interrupt_event
            try:
                try:
                    result = self.assistant.ask(
                        segment.path,
                        interrupt_event=interrupt_event,
                    )
                except Exception:
                    self.processing_errors += 1
                    LOGGER.exception("[ERROR] Segment %03d processing failed", segment.segment_id)
                    continue
                self.results.append(SegmentTurn(segment.segment_id, result))
                LOGGER.info(
                    "[TURN %03d] %s\nRecognized: %s\nAnswer: %s",
                    segment.segment_id,
                    result.status,
                    result.recognized_text,
                    result.answer_text,
                )
                if result.status != "completed" or result.synthesis is None or self.player is None:
                    continue
                try:
                    self.player.play(
                        result.synthesis.output_path,
                        interrupt_event=interrupt_event,
                    )
                except Exception:
                    self.playback_errors += 1
                    LOGGER.exception("[ERROR] Segment %03d playback failed", segment.segment_id)
            finally:
                with self._state_lock:
                    self._active_interrupt = None
