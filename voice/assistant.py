from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable

from inference.conversation import ConversationManager
from inference.streaming import GenerationResult
from voice.tts import SynthesisResult
from voice.whisper import TranscriptionResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class VoiceTurnResult:
    status: str
    turn_index: int
    wall_seconds: float
    recognized_text: str = ""
    answer_text: str = ""
    transcription: TranscriptionResult | None = None
    generation: GenerationResult | None = None
    synthesis: SynthesisResult | None = None
    error_stage: str | None = None
    error: str | None = None


class _CombinedInterruptSignal:
    def __init__(self, internal: threading.Event, external: threading.Event | None):
        self._internal = internal
        self._external = external

    def is_set(self) -> bool:
        return self._internal.is_set() or (
            self._external is not None and self._external.is_set()
        )


class VoiceAssistant:
    def __init__(
        self,
        conversation: ConversationManager,
        transcriber: Callable[[Path, Any], TranscriptionResult],
        generator: Callable[..., GenerationResult],
        synthesizer: Callable[[str, Path], SynthesisResult],
        output_dir: str | Path = PROJECT_ROOT / "logs" / "assistant",
    ):
        self.conversation = conversation
        self.transcriber = transcriber
        self.generator = generator
        self.synthesizer = synthesizer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state = "idle"
        self._active = False
        self._lock = threading.Lock()
        self._interrupt_event = threading.Event()
        self._turn_counter = 0

    def interrupt(self) -> None:
        self._interrupt_event.set()
        with self._lock:
            if self._active:
                self.state = "interrupting"

    def clear(self) -> None:
        with self._lock:
            if self._active:
                raise RuntimeError("Cannot clear an active voice turn")
            self.conversation.clear()
            self._interrupt_event.clear()
            self.state = "idle"

    def save(self, path: str | Path) -> None:
        with self._lock:
            if self._active:
                raise RuntimeError("Cannot save during an active voice turn")
            self.conversation.save(path)

    def ask(
        self,
        audio_path: str | Path,
        *,
        interrupt_event: threading.Event | None = None,
    ) -> VoiceTurnResult:
        return self._run_turn(
            lambda event: self.transcriber(Path(audio_path), event),
            external_interrupt_event=interrupt_event,
        )

    def ask_text(
        self,
        text: str,
        *,
        interrupt_event: threading.Event | None = None,
    ) -> VoiceTurnResult:
        content = text.strip()
        if not content:
            raise ValueError("Text is empty")
        return self._run_turn(
            lambda _event: TranscriptionResult(content, 0.0, 0.0, 0.0),
            external_interrupt_event=interrupt_event,
        )

    def _run_turn(
        self,
        transcription_factory: Callable[[Any], TranscriptionResult],
        external_interrupt_event: threading.Event | None = None,
    ) -> VoiceTurnResult:
        with self._lock:
            if self._active:
                raise RuntimeError("A voice turn is already active")
            self._active = True
            self._interrupt_event.clear()
            self.state = "transcribing"

        interrupt_signal = _CombinedInterruptSignal(
            self._interrupt_event,
            external_interrupt_event,
        )
        self._turn_started_at = time.perf_counter()
        recognized_text = ""
        answer_text = ""
        turn_index = 0
        transcription = None
        generation = None
        synthesis = None
        stage = "transcribing"

        def is_interrupted() -> bool:
            return interrupt_signal.is_set()

        def finish_interrupted() -> VoiceTurnResult:
            if turn_index:
                self.conversation.discard_last_turn()
            return self._finish(
                "interrupted",
                turn_index,
                recognized_text,
                answer_text,
                transcription,
                generation,
                synthesis,
            )

        try:
            transcription = transcription_factory(interrupt_signal)
            recognized_text = transcription.text.strip()
            if not recognized_text:
                return self._finish("error", turn_index, recognized_text, answer_text, transcription, generation, synthesis, "transcribing", "No speech was recognized")
            if is_interrupted():
                return finish_interrupted()

            turn_index = self._turn_counter + 1
            self._turn_counter = turn_index
            self.conversation.add_user(recognized_text)
            stage = "generating"
            self.state = stage
            generation = self.generator(
                self.conversation,
                interrupt_event=self._interrupt_event,
            )

            if is_interrupted():
                return finish_interrupted()
            answer_text = generation.text.strip()
            if not answer_text:
                raise ValueError("Qwen returned an empty answer")
            self.conversation.add_assistant(answer_text)
            if is_interrupted():
                return finish_interrupted()

            stage = "synthesizing"
            self.state = stage
            synthesis = self.synthesizer(answer_text, self.output_dir / f"turn-{turn_index:03d}.wav")
            if is_interrupted():
                return finish_interrupted()
            return self._finish("completed", turn_index, recognized_text, answer_text, transcription, generation, synthesis)
        except Exception as error:
            interrupted = is_interrupted()
            if turn_index and (interrupted or stage != "synthesizing"):
                self.conversation.discard_last_turn()
            if interrupted:
                return self._finish("interrupted", turn_index, recognized_text, answer_text, transcription, generation, synthesis)
            return self._finish("error", turn_index, recognized_text, answer_text, transcription, generation, synthesis, stage, str(error))
        finally:
            with self._lock:
                self._active = False

    def _finish(
        self,
        status: str,
        turn_index: int,
        recognized_text: str,
        answer_text: str,
        transcription: TranscriptionResult | None,
        generation: GenerationResult | None,
        synthesis: SynthesisResult | None,
        error_stage: str | None = None,
        error: str | None = None,
    ) -> VoiceTurnResult:
        self.state = status
        return VoiceTurnResult(
            status=status,
            turn_index=turn_index,
            wall_seconds=round(time.perf_counter() - self._turn_started_at, 6),
            recognized_text=recognized_text,
            answer_text=answer_text,
            transcription=transcription,
            generation=generation,
            synthesis=synthesis,
            error_stage=error_stage,
            error=error,
        )
