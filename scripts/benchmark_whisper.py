from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_whisper import MODEL_ASSETS, SILERO_VAD, file_digest
from voice.asr import DEFAULT_EXECUTABLE
from voice.whisper import TranscriptionResult, WhisperConfig, transcribe


@dataclass(frozen=True)
class AudioCase:
    name: str
    audio_path: Path
    reference: str


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        character
        for character in normalized
        if not character.isspace() and not unicodedata.category(character).startswith("P")
    )


def levenshtein_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_character in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_character in enumerate(hypothesis, start=1):
            current.append(min(
                current[-1] + 1,
                previous[hypothesis_index] + 1,
                previous[hypothesis_index - 1] + (reference_character != hypothesis_character),
            ))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    normalized_reference = normalize_text(reference)
    normalized_hypothesis = normalize_text(hypothesis)
    denominator = max(1, len(normalized_reference))
    return levenshtein_distance(normalized_reference, normalized_hypothesis) / denominator


def load_manifest(path: str | Path) -> list[AudioCase]:
    manifest_path = Path(path).absolute()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("Manifest must be a non-empty JSON array")
    cases: list[AudioCase] = []
    names: set[str] = set()
    audio_paths: set[Path] = set()
    for entry in payload:
        for field in ("name", "audio", "reference"):
            if field not in entry:
                raise ValueError(f"Manifest entry is missing {field}")
        name = str(entry["name"])
        audio_path = (manifest_path.parent / str(entry["audio"])).absolute()
        if name in names:
            raise ValueError(f"Duplicate case name: {name}")
        if audio_path in audio_paths:
            raise ValueError(f"Duplicate audio path: {audio_path}")
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio not found: {audio_path}")
        names.add(name)
        audio_paths.add(audio_path)
        cases.append(AudioCase(name, audio_path, str(entry["reference"])))
    return cases


def benchmark_cases(
    cases: list[AudioCase],
    models: dict[str, Path],
    config_factory: Callable[[Path], WhisperConfig],
    transcriber: Callable[[Path, WhisperConfig], TranscriptionResult] = transcribe,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "models": {},
    }
    for model_name, model_path in models.items():
        model_results: list[dict[str, Any]] = []
        for case in cases:
            result = transcriber(case.audio_path, config_factory(model_path))
            model_results.append({
                "name": case.name,
                "audio_path": str(case.audio_path),
                "reference": case.reference,
                "text": result.text,
                "character_error_rate": round(character_error_rate(case.reference, result.text), 6),
                **asdict(result),
            })
        total_audio_seconds = sum(result["audio_seconds"] for result in model_results)
        total_wall_seconds = sum(result["wall_seconds"] for result in model_results)
        report["models"][model_name] = {
            "model_path": str(model_path),
            "sha256": file_digest(model_path),
            "cases": model_results,
            "summary": {
                "mean_character_error_rate": round(
                    sum(result["character_error_rate"] for result in model_results) / len(model_results),
                    6,
                ),
                "audio_seconds": round(total_audio_seconds, 6),
                "wall_seconds": round(total_wall_seconds, 6),
                "real_time_factor": round(total_wall_seconds / total_audio_seconds, 6),
            },
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare multilingual Whisper models on local audio")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", action="append", choices=sorted(MODEL_ASSETS))
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models" / "whisper")
    parser.add_argument("--vad-model", type=Path, default=PROJECT_ROOT / "models" / "whisper" / SILERO_VAD.filename)
    parser.add_argument("--whisper-cli", type=Path, default=DEFAULT_EXECUTABLE)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "evaluation" / "whisper_asr_results.json")
    args = parser.parse_args()

    cases = load_manifest(args.manifest)
    model_names = args.model or ["small"]
    models = {name: args.model_dir / MODEL_ASSETS[name].filename for name in model_names}

    def config_factory(model_path: Path) -> WhisperConfig:
        return WhisperConfig(
            executable=args.whisper_cli,
            model_path=model_path,
            vad_model_path=args.vad_model,
            threads=args.threads,
            use_gpu=not args.cpu,
        )

    backend = "cpu" if args.cpu else "gpu"
    log_dir = PROJECT_ROOT / "logs" / "asr" / backend

    def logged_transcriber(audio_path: Path, config: WhisperConfig) -> TranscriptionResult:
        model_name = config.model_path.stem.removeprefix("ggml-")
        return transcribe(
            audio_path,
            config,
            log_path=log_dir / f"{model_name}-{audio_path.stem}.log",
        )

    report = benchmark_cases(cases, models, config_factory, transcriber=logged_transcriber)
    report["runtime"] = {
        "whisper_cpp_tag": "b5907",
        "whisper_cpp_commit": "5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec",
        "executable": str(args.whisper_cli),
        "requested_backend": backend,
        "threads": args.threads,
        "log_dir": str(log_dir),
        "vad_model_path": str(args.vad_model),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
