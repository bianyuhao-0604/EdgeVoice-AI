from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.factory import create_qwen_backend, create_whisper_config
from inference.conversation import ConversationManager
from voice.asr import DEFAULT_MODEL, DEFAULT_VAD
from voice.assistant import VoiceAssistant
from voice.audio import AplayWavPlayer, SounddeviceWavPlayer
from voice.realtime_conversation import RealtimeConversation
from voice.realtime_vad import RealtimeVADConfig, RealtimeVADRecorder, build_parser as build_vad_parser, parse_device
from voice.speak import DEFAULT_MODEL_DIR
from voice.tts import CachedTTS, TTSConfig, synthesize
from voice.voice_chat import result_to_dict
from voice.whisper import WhisperConfig, transcribe

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = build_vad_parser()
    parser.description = "Run continuous local VAD-Whisper-Qwen-TTS voice conversations"
    parser.add_argument("--qwen-backend", choices=("hf", "gguf"), default=None)
    parser.add_argument("--whisper-cli", type=Path, default=None)
    parser.add_argument("--whisper-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--whisper-vad-model", type=Path, default=DEFAULT_VAD)
    parser.add_argument("--whisper-gpu", dest="whisper_gpu", action="store_true", default=None)
    parser.add_argument("--whisper-cpu", dest="whisper_gpu", action="store_false")
    parser.add_argument("--tts-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--assistant-output-dir", type=Path, default=PROJECT_ROOT / "logs" / "assistant")
    parser.add_argument("--session", type=Path, default=PROJECT_ROOT / "logs" / "assistant" / "realtime-session.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--conversation-queue-size", type=int, default=4)
    parser.add_argument("--playback-device", type=parse_device, default=None)
    parser.add_argument("--no-playback", action="store_true")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "logs" / "realtime" / "conversation-report.json")
    return parser


def create_cli_whisper_config(args: argparse.Namespace) -> WhisperConfig:
    defaults = create_whisper_config()
    return WhisperConfig(
        executable=args.whisper_cli if args.whisper_cli is not None else defaults.executable,
        model_path=args.whisper_model,
        vad_model_path=args.whisper_vad_model,
        use_gpu=defaults.use_gpu if args.whisper_gpu is None else args.whisper_gpu,
    )


def create_audio_player(device: int | str | None, backend_name: str | None = None) -> Any:
    name = (backend_name or os.environ.get("EDGEVOICE_PLAYBACK_BACKEND", "sounddevice")).lower()
    if name == "aplay":
        selected_device = device if device is not None else os.environ.get("EDGEVOICE_APLAY_DEVICE", "plughw:0,3")
        return AplayWavPlayer(device=str(selected_device))
    if name == "sounddevice":
        return SounddeviceWavPlayer(device=device)
    raise ValueError(f"Unsupported playback backend: {name}")


def _run(args: argparse.Namespace) -> int:
    config = RealtimeVADConfig(
        model_path=args.model,
        output_dir=args.output_dir,
        device=args.device,
        threshold=args.threshold,
        min_silence_duration=args.min_silence,
        min_speech_duration=args.min_speech,
        max_speech_duration=args.max_speech,
        num_threads=args.threads,
        queue_size=args.queue_size,
    )
    whisper_config = create_cli_whisper_config(args)
    tts_config = TTSConfig(args.tts_model_dir)
    tts = CachedTTS(tts_config, synthesize_func=synthesize)
    conversation_manager = (
        ConversationManager.load(args.session)
        if args.resume and args.session.is_file()
        else ConversationManager()
    )
    qwen = create_qwen_backend(args.qwen_backend)
    assistant = VoiceAssistant(
        conversation=conversation_manager,
        transcriber=lambda path, event: transcribe(
            path,
            whisper_config,
            log_path=args.assistant_output_dir / f"{path.stem}-whisper.log",
            interrupt_event=event,
        ),
        generator=lambda conversation, interrupt_event: qwen.generate(
            conversation,
            interrupt_event=interrupt_event,
        ),
        synthesizer=tts.synthesize,
        output_dir=args.assistant_output_dir,
    )
    player = None if args.no_playback else create_audio_player(args.playback_device)
    realtime = RealtimeConversation(
        assistant,
        player=player,
        queue_size=args.conversation_queue_size,
    )
    recorder = RealtimeVADRecorder(
        config,
        on_segment_saved=realtime.submit,
        on_speech_start=realtime.interrupt,
    )
    realtime.start()
    stats = None
    runtime_error = None
    try:
        stats = recorder.run(duration=args.duration)
    except Exception as error:
        runtime_error = str(error)
        LOGGER.exception("[ERROR] Realtime capture failed")
    finally:
        worker_running = False
        try:
            realtime.close(timeout=30.0)
        except Exception as error:
            worker_running = realtime.worker_is_alive
            if runtime_error is None:
                runtime_error = str(error)
            LOGGER.exception("[ERROR] Realtime conversation close failed")
        if not worker_running:
            try:
                assistant.save(args.session)
            except Exception as error:
                if runtime_error is None:
                    runtime_error = str(error)
                LOGGER.exception("[ERROR] Session save failed")
        if worker_running:
            raise RuntimeError(runtime_error or "Realtime conversation worker is still running")

    has_turn_errors = any(turn.result.status == "error" for turn in realtime.results)
    if runtime_error or realtime.processing_errors:
        status = "failed"
    elif realtime.playback_errors or realtime.dropped_segments or has_turn_errors:
        status = "completed_with_errors"
    else:
        status = "passed"
    report = {
        "schema_version": 1,
        "status": status,
        "runtime_error": runtime_error,
        "vad": asdict(stats) if stats is not None else None,
        "dropped_segments": realtime.dropped_segments,
        "processing_errors": realtime.processing_errors,
        "playback_errors": realtime.playback_errors,
        "turns": [
            {"segment_id": turn.segment_id, **result_to_dict(turn.result)}
            for turn in realtime.results
        ],
        "session_path": str(args.session),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if status == "failed" else 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except Exception as error:
        LOGGER.exception("[ERROR] Realtime voice assistant failed")
        report = {
            "schema_version": 1,
            "status": "failed",
            "runtime_error": str(error),
            "vad": None,
            "dropped_segments": 0,
            "processing_errors": 0,
            "playback_errors": 0,
            "turns": [],
            "session_path": str(args.session),
        }
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False, indent=2))
        except Exception:
            LOGGER.exception("[ERROR] Could not write realtime error report")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
