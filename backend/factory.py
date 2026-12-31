from __future__ import annotations

from pathlib import Path
import os
import threading
from typing import Any

from inference.conversation import ConversationManager
from inference.llama_cpp_model import LlamaCppQwen
from inference.qwen_model import QwenConfig, QwenModel
from voice.asr import DEFAULT_EXECUTABLE, DEFAULT_MODEL, DEFAULT_VAD
from voice.assistant import VoiceAssistant
from voice.speak import DEFAULT_MODEL_DIR
from voice.tts import CachedTTS, TTSConfig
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


def create_qwen_backend(backend_name: str | None = None) -> Any:
    name = (backend_name or os.environ.get("EDGEVOICE_QWEN_BACKEND", "hf")).lower()
    if name == "gguf":
        executable = Path(os.environ.get("EDGEVOICE_LLAMA_CLI", str(PROJECT_ROOT / ".tools" / "llama-bin" / "llama-b13642" / "llama-cli")))
        model_path = Path(os.environ.get("EDGEVOICE_GGUF_MODEL", str(PROJECT_ROOT / "models" / "gguf" / "edgevoice-qwen3-1.7b-q4_k_m.gguf")))
        return LlamaCppQwen(executable, model_path)
    if name == "hf":
        return LazyQwen(QwenConfig(PROJECT_ROOT / "models" / "merged", max_new_tokens=128))
    raise ValueError(f"Unsupported Qwen backend: {name}")


def create_whisper_config() -> WhisperConfig:
    executable = Path(os.environ.get("EDGEVOICE_WHISPER_CLI", str(DEFAULT_EXECUTABLE)))
    use_gpu = os.environ.get("EDGEVOICE_WHISPER_GPU", "").lower() in {"1", "true", "yes", "on"}
    return WhisperConfig(executable, DEFAULT_MODEL, DEFAULT_VAD, use_gpu=use_gpu)


def create_tts_engine(model_dir: Path) -> CachedTTS:
    raw_num_threads = os.environ.get("EDGEVOICE_TTS_THREADS", "2")
    try:
        num_threads = int(raw_num_threads)
    except ValueError:
        raise ValueError("EDGEVOICE_TTS_THREADS must be a positive integer") from None
    if num_threads <= 0:
        raise ValueError("EDGEVOICE_TTS_THREADS must be a positive integer")
    return CachedTTS(TTSConfig(model_dir, num_threads=num_threads))


def create_default_manager() -> TaskManager:
    output_dir = PROJECT_ROOT / "logs" / "assistant"
    session_path = output_dir / "api-session.json"
    conversation = ConversationManager.load(session_path) if session_path.is_file() else ConversationManager()
    whisper_config = create_whisper_config()
    qwen = create_qwen_backend()
    tts = create_tts_engine(DEFAULT_MODEL_DIR)
    assistant = VoiceAssistant(
        conversation=conversation,
        transcriber=lambda path, event: transcribe(path, whisper_config, log_path=output_dir / f"{path.stem}-whisper.log", interrupt_event=event),
        generator=lambda conversation, interrupt_event: qwen.generate(conversation, interrupt_event),
        synthesizer=tts.synthesize,
        output_dir=output_dir,
    )
    return TaskManager(assistant, session_path)
