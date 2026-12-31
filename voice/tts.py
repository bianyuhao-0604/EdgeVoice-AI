from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable
import wave

import numpy as np

from scripts.download_tts import validate_model_dir


@dataclass(frozen=True)
class TTSConfig:
    model_dir: Path
    num_threads: int = 2
    speaker_id: int = 0
    speed: float = 1.0
    provider: str = "cpu"


@dataclass(frozen=True)
class SynthesisResult:
    output_path: Path
    sample_rate: int
    audio_seconds: float
    wall_seconds: float
    real_time_factor: float
    samples: int
    model_init_seconds: float = 0.0
    generation_seconds: float = 0.0
    wav_write_seconds: float = 0.0


def create_tts(config: TTSConfig) -> tuple[Any, Any]:
    import sherpa_onnx

    model_dir = validate_model_dir(config.model_dir)
    rule_files = [model_dir / name for name in ("date.fst", "number.fst", "phone.fst") if (model_dir / name).is_file()]
    tts_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model_dir / "model.onnx"),
                lexicon=str(model_dir / "lexicon.txt"),
                tokens=str(model_dir / "tokens.txt"),
            ),
            provider=config.provider,
            debug=False,
            num_threads=config.num_threads,
        ),
        rule_fsts=",".join(str(path) for path in rule_files),
        max_num_sentences=1,
    )
    if not tts_config.validate():
        raise ValueError("Invalid sherpa-onnx TTS configuration")
    generation_config = sherpa_onnx.GenerationConfig()
    generation_config.sid = config.speaker_id
    generation_config.speed = config.speed
    generation_config.silence_scale = 0.2
    return sherpa_onnx.OfflineTts(tts_config), generation_config


class CachedTTS:
    def __init__(
        self,
        config: TTSConfig,
        runtime_factory: Callable[[TTSConfig], tuple[Any, Any]] = create_tts,
        synthesize_func: Callable[..., SynthesisResult] | None = None,
    ):
        self.config = config
        self._runtime_factory = runtime_factory
        self._synthesize_func = synthesize_func
        self._legacy_synthesize = (
            synthesize_func is not None
            and "runtime" not in inspect.signature(synthesize_func).parameters
        )
        self._runtime: tuple[Any, Any] | None = None
        self._model_init_seconds = 0.0
        self._lock = threading.Lock()

    def _get_runtime(self) -> tuple[tuple[Any, Any], float]:
        with self._lock:
            if self._runtime is None:
                started_at = time.perf_counter()
                self._runtime = self._runtime_factory(self.config)
                self._model_init_seconds = time.perf_counter() - started_at
            model_init_seconds = self._model_init_seconds
            self._model_init_seconds = 0.0
            return self._runtime, model_init_seconds

    def synthesize(self, text: str, output_path: Path) -> SynthesisResult:
        if self._legacy_synthesize:
            return self._synthesize_func(text, output_path, self.config)
        runtime, model_init_seconds = self._get_runtime()
        synthesize_func = self._synthesize_func or synthesize
        result = synthesize_func(text, output_path, self.config, runtime=runtime)
        return replace(result, model_init_seconds=round(model_init_seconds, 6))


def write_soundfile(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    import soundfile

    soundfile.write(str(path), samples, samplerate=sample_rate, subtype="PCM_16")


def synthesize(
    text: str,
    output_path: Path,
    config: TTSConfig,
    tts_factory: Callable[..., Any] | None = None,
    wave_writer: Callable[..., None] | None = None,
    runtime: tuple[Any, Any] | None = None,
) -> SynthesisResult:
    content = text.strip()
    if not content:
        raise ValueError("Text is empty")
    if config.num_threads <= 0:
        raise ValueError("num_threads must be positive")
    if config.speed <= 0:
        raise ValueError("speed must be positive")
    validate_model_dir(config.model_dir)
    output = output_path.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)

    if runtime is not None:
        tts, generation_config = runtime
    elif tts_factory is None:
        tts, generation_config = create_tts(config)
    else:
        tts = tts_factory(config)
        generation_config = SimpleNamespace(sid=config.speaker_id, speed=config.speed, silence_scale=0.2)
    if wave_writer is None:
        wave_writer = write_soundfile

    started_at = time.perf_counter()
    audio = tts.generate(content, generation_config)
    write_started_at = time.perf_counter()
    wall_seconds = write_started_at - started_at
    samples = np.asarray(audio.samples, dtype=np.float32)
    if samples.size == 0:
        raise ValueError("TTS returned empty audio")
    sample_rate = int(audio.sample_rate)
    audio_seconds = samples.size / sample_rate
    wave_writer(output, samples, sample_rate)
    wav_write_seconds = time.perf_counter() - write_started_at

    with wave.open(str(output), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != sample_rate:
            raise ValueError("TTS output must be mono PCM16 at the generated sample rate")
    return SynthesisResult(
        output_path=output,
        sample_rate=sample_rate,
        audio_seconds=round(audio_seconds, 6),
        wall_seconds=round(wall_seconds, 6),
        real_time_factor=round(wall_seconds / audio_seconds, 6),
        samples=int(samples.size),
        generation_seconds=round(wall_seconds, 6),
        wav_write_seconds=round(wav_write_seconds, 6),
    )
