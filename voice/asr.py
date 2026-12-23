from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.audio import record_microphone
from voice.whisper import WhisperConfig, transcribe

DEFAULT_MODEL = PROJECT_ROOT / "models" / "whisper" / "ggml-small.bin"
DEFAULT_VAD = PROJECT_ROOT / "models" / "whisper" / "ggml-silero-v6.2.0.bin"
DEFAULT_EXECUTABLE = (
    PROJECT_ROOT / ".tools" / "whisper-bin" / "whisper-b5907-cuda" / "whisper-cli.exe"
    if os.name == "nt"
    else PROJECT_ROOT / ".tools" / "whisper-bin" / "whisper-b5907" / "whisper-cli"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe local Chinese audio with whisper.cpp")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, help="Existing 16 kHz mono PCM16 WAV")
    inputs.add_argument("--record-seconds", type=float, help="Record microphone input for up to 60 seconds")
    parser.add_argument("--record-output", type=Path, help="Where to save a microphone WAV")
    parser.add_argument("--device", help="sounddevice input device name or index")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD)
    parser.add_argument("--whisper-cli", type=Path, default=DEFAULT_EXECUTABLE)
    parser.add_argument("--cpu", action="store_true", help="Disable whisper.cpp GPU acceleration")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Optional transcription JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.record_seconds is not None and args.record_output is None:
        parser.error("--record-output is required with --record-seconds")

    audio_path = args.audio
    if args.record_seconds is not None:
        audio_path = record_microphone(args.record_output, args.record_seconds, args.device)
    config = WhisperConfig(
        executable=args.whisper_cli,
        model_path=args.model,
        vad_model_path=args.vad_model,
        threads=args.threads,
        use_gpu=not args.cpu,
    )
    result = transcribe(audio_path, config)
    report = {
        "audio_path": str(audio_path),
        "model_path": str(args.model),
        "vad_model_path": str(args.vad_model),
        "requested_backend": "cpu" if args.cpu else "gpu",
        **asdict(result),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
