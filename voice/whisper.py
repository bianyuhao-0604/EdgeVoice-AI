from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable

from voice.audio import read_pcm16_wav

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class WhisperConfig:
    executable: Path
    model_path: Path
    vad_model_path: Path | None
    language: str = "zh"
    threads: int = 4
    use_gpu: bool = True
    timeout_seconds: float = 120.0


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    audio_seconds: float
    wall_seconds: float
    real_time_factor: float


def build_command(config: WhisperConfig, audio_path: Path, output_base: Path) -> list[str]:
    command = [
        str(config.executable),
        "--model",
        str(config.model_path),
        "--file",
        str(audio_path),
        "--language",
        config.language,
        "--threads",
        str(config.threads),
        "--output-json",
        "--output-file",
        str(output_base),
        "--no-prints",
        "--suppress-nst",
    ]
    if config.vad_model_path is not None:
        command.extend(["--vad", "--vad-model", str(config.vad_model_path)])
    if not config.use_gpu:
        command.append("--no-gpu")
    return command


def build_environment(config: WhisperConfig, platform_name: str | None = None) -> dict[str, str]:
    environment = dict(os.environ)
    if (platform_name or os.name) == "posix":
        library_paths = [
            str(PROJECT_ROOT / ".tools" / "sysroot" / "usr" / "lib" / "x86_64-linux-gnu"),
            str(config.executable.absolute().parent),
        ]
        if environment.get("LD_LIBRARY_PATH"):
            library_paths.append(environment["LD_LIBRARY_PATH"])
        environment["LD_LIBRARY_PATH"] = ":".join(library_paths)
    return environment


def transcribe(
    audio_path: Path,
    config: WhisperConfig,
    runner: Callable[..., Any] | None = None,
    log_path: Path | None = None,
    interrupt_event: Any | None = None,
    process_factory: Callable[..., Any] | None = None,
) -> TranscriptionResult:
    samples, sample_rate = read_pcm16_wav(audio_path)
    if samples.size == 0:
        raise ValueError("Audio is empty")
    if not config.model_path.is_file():
        raise FileNotFoundError(f"Whisper model not found: {config.model_path}")
    if config.vad_model_path is not None and not config.vad_model_path.is_file():
        raise FileNotFoundError(f"VAD model not found: {config.vad_model_path}")

    audio_seconds = samples.size / sample_rate
    with tempfile.TemporaryDirectory(prefix="edgevoice-whisper-") as temp_dir:
        output_base = Path(temp_dir) / "transcription"
        command = build_command(config, audio_path, output_base)
        started_at = time.perf_counter()
        if runner is not None:
            completed = runner(
                command,
                cwd=PROJECT_ROOT,
                env=build_environment(config),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=config.timeout_seconds,
                check=False,
            )
        else:
            if interrupt_event is not None and interrupt_event.is_set():
                raise RuntimeError("Whisper transcription interrupted")
            process = (process_factory or subprocess.Popen)(
                command,
                cwd=PROJECT_ROOT,
                env=build_environment(config),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if interrupt_event is not None and interrupt_event.is_set():
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise RuntimeError("Whisper transcription interrupted")
                    if time.perf_counter() - started_at >= config.timeout_seconds:
                        process.kill()
                        process.wait(timeout=5)
                        raise subprocess.TimeoutExpired(command, config.timeout_seconds)
            completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        wall_seconds = time.perf_counter() - started_at
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                (completed.stdout or "") + "\n" + (completed.stderr or ""),
                encoding="utf-8",
            )
        if completed.returncode != 0:
            details = (completed.stderr or completed.stdout or "unknown error")[-1000:]
            raise RuntimeError(f"whisper-cli failed with exit code {completed.returncode}: {details}")
        output_path = output_base.with_suffix(".json")
        payload = json.loads(output_path.read_text(encoding="utf-8"))

    text = "".join(segment.get("text", "") for segment in payload["transcription"]).strip()
    return TranscriptionResult(
        text=text,
        audio_seconds=round(audio_seconds, 6),
        wall_seconds=round(wall_seconds, 6),
        real_time_factor=round(wall_seconds / audio_seconds, 6),
    )
