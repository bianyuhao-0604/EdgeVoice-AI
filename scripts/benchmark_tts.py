from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_whisper import character_error_rate
from scripts.download_whisper import SILERO_VAD
from voice.asr import DEFAULT_EXECUTABLE, DEFAULT_MODEL
from voice.audio import resample_wav
from voice.speak import DEFAULT_MODEL_DIR
from voice.tts import SynthesisResult, TTSConfig, synthesize
from voice.whisper import WhisperConfig, transcribe


@dataclass(frozen=True)
class TTSCase:
    name: str
    text: str


TTS_CASES = (
    TTSCase("zh-basic", "你好，我是你的本地中文语音助手。"),
    TTSCase("mixed-terms", "请用Python解释什么是LoRA，并简要介绍YOLO目标检测算法。"),
    TTSCase("numbers", "今天是2026年12月23日，会议在下午3点30分开始。"),
)


def benchmark_cases(
    cases: Sequence[TTSCase],
    config: TTSConfig,
    synthesizer: Callable[..., SynthesisResult] = synthesize,
    output_dir: Path = PROJECT_ROOT / "logs" / "tts",
    roundtrip_config: WhisperConfig | None = None,
    transcriber: Callable[..., Any] = transcribe,
    resampler: Callable[[Path, Path], Path] = resample_wav,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in cases:
        if not case.text.strip():
            raise ValueError(f"TTS case {case.name} has empty text")
        result = synthesizer(case.text, output_dir / f"{case.name}.wav", config)
        entry: dict[str, Any] = {
            "name": case.name,
            "text": case.text,
            "output_path": str(result.output_path),
            "sample_rate": result.sample_rate,
            "samples": result.samples,
            "audio_seconds": result.audio_seconds,
            "wall_seconds": result.wall_seconds,
            "real_time_factor": result.real_time_factor,
        }
        if roundtrip_config is not None:
            roundtrip_path = resampler(result.output_path, output_dir / "roundtrip" / f"{case.name}-16k.wav")
            transcription = transcriber(roundtrip_path, roundtrip_config)
            entry["roundtrip_audio_path"] = str(roundtrip_path)
            entry["whisper_text"] = transcription.text
            entry["whisper_character_error_rate"] = round(character_error_rate(case.text, transcription.text), 6)
        results.append(entry)
    total_audio = sum(entry["audio_seconds"] for entry in results)
    total_wall = sum(entry["wall_seconds"] for entry in results)
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "model_dir": str(config.model_dir),
        "cases": results,
        "summary": {
            "audio_seconds": round(total_audio, 6),
            "wall_seconds": round(total_wall, 6),
            "real_time_factor": round(total_wall / total_audio, 6),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Melo Chinese-English TTS on fixed text cases")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "logs" / "tts")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "evaluation" / "tts_results.json")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--speaker-id", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--roundtrip-whisper", action="store_true")
    parser.add_argument("--whisper-cpu", action="store_true")
    args = parser.parse_args()

    config = TTSConfig(args.model_dir, args.threads, args.speaker_id, args.speed)
    roundtrip_config = None
    if args.roundtrip_whisper:
        roundtrip_config = WhisperConfig(
            executable=DEFAULT_EXECUTABLE,
            model_path=DEFAULT_MODEL,
            vad_model_path=DEFAULT_MODEL.parent / SILERO_VAD.filename,
            threads=4,
            use_gpu=not args.whisper_cpu,
        )
    report = benchmark_cases(
        TTS_CASES,
        config,
        output_dir=args.output_dir,
        roundtrip_config=roundtrip_config,
    )
    report["runtime"] = {
        "provider": "cpu",
        "threads": args.threads,
        "speaker_id": args.speaker_id,
        "speed": args.speed,
        "roundtrip_whisper": args.roundtrip_whisper,
        "whisper_backend": "cpu" if args.whisper_cpu else "gpu",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
