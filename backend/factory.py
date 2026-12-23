from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from inference.conversation import ConversationManager
from inference.qwen_model import QwenConfig, QwenModel
from voice.asr import DEFAULT_EXECUTABLE, DEFAULT_MODEL, DEFAULT_VAD
from voice.assistant import VoiceAssistant
from voice.speak import DEFAULT_MODEL_DIR
from voice.tts import TTSConfig, synthesize
from voice.whisper import WhisperConfig, transcribe
from backend.service import TaskManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LazyQwen:
    def __init__(self, config: QwenConfig):
        self.config = config
        self.model: QwenModel | None = None
        self._lock = threading.Lock()

    def generate(self, conversation: Any, interrupt_event: Any):
        with self._lock:
            if self.model is None:
                self.model = QwenModel(self.config)
                self.model.load()
            return self.model.generate(conversation, interrupt_event=interrupt_event)


def create_default_manager() -> TaskManager:
    output_dir = PROJECT_ROOT / "logs" / "assistant"
    session_path = output_dir / "api-session.json"
    conversation = ConversationManager.load(session_path) if session_path.is_file() else ConversationManager()
    whisper_config = WhisperConfig(DEFAULT_EXECUTABLE, DEFAULT_MODEL, DEFAULT_VAD, use_gpu=False)
    qwen = LazyQwen(QwenConfig(PROJECT_ROOT / "models" / "merged", max_new_tokens=128))
    tts_config = TTSConfig(DEFAULT_MODEL_DIR)
    assistant = VoiceAssistant(
        conversation=conversation,
        transcriber=lambda path: transcribe(path, whisper_config, log_path=output_dir / f"{path.stem}-whisper.log"),
        generator=lambda conversation, interrupt_event: qwen.generate(conversation, interrupt_event),
        synthesizer=lambda text, output: synthesize(text, output, tts_config),
        output_dir=output_dir,
    )
    return TaskManager(assistant, session_path)
