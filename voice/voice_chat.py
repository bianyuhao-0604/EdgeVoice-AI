from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.conversation import ConversationManager
from inference.qwen_model import QwenConfig, QwenModel
from voice.asr import DEFAULT_EXECUTABLE, DEFAULT_MODEL, DEFAULT_VAD
from voice.assistant import VoiceAssistant, VoiceTurnResult
from voice.speak import DEFAULT_MODEL_DIR
from voice.tts import TTSConfig, synthesize
from voice.whisper import WhisperConfig, transcribe


def result_to_dict(result: VoiceTurnResult) -> dict[str, Any]:
    payload = asdict(result)
    if result.synthesis is not None:
        payload["synthesis"]["output_path"] = str(result.synthesis.output_path)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multi-turn local ASR-Qwen-TTS voice conversations")
    parser.add_argument("--audio", type=Path, action="append", required=True)
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "models" / "merged")
    parser.add_argument("--qwen-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--whisper-cli", type=Path, default=DEFAULT_EXECUTABLE)
    parser.add_argument("--whisper-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD)
    parser.add_argument("--whisper-cpu", action="store_true")
    parser.add_argument("--tts-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "logs" / "assistant")
    parser.add_argument("--session", type=Path, default=PROJECT_ROOT / "logs" / "assistant" / "session.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "evaluation" / "voice_assistant_results.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    qwen = QwenModel(QwenConfig(
        model_path=args.model_path,
        device=args.qwen_device,
        max_new_tokens=args.max_new_tokens,
    ))
    load_info = qwen.load()
    whisper_config = WhisperConfig(
        executable=args.whisper_cli,
        model_path=args.whisper_model,
        vad_model_path=args.vad_model,
        use_gpu=not args.whisper_cpu,
    )
    tts_config = TTSConfig(args.tts_model_dir)
    conversation = ConversationManager.load(args.session) if args.resume and args.session.is_file() else ConversationManager()
    assistant = VoiceAssistant(
        conversation=conversation,
        transcriber=lambda path, event: transcribe(path, whisper_config, log_path=args.output_dir / f"{path.stem}-whisper.log", interrupt_event=event),
        generator=lambda conversation, interrupt_event: qwen.generate(conversation, interrupt_event=interrupt_event),
        synthesizer=lambda text, output: synthesize(text, output, tts_config),
        output_dir=args.output_dir,
    )

    results: list[dict[str, Any]] = []
    exit_code = 0
    for audio_path in args.audio:
        result = assistant.ask(audio_path)
        results.append(result_to_dict(result))
        assistant.save(args.session)
        if result.status == "error":
            exit_code = 1
            break
    report = {
        "schema_version": 1,
        "status": "failed" if exit_code else "passed",
        "qwen_load": load_info,
        "turns": results,
        "session_path": str(args.session),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
