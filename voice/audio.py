from __future__ import annotations

from pathlib import Path
from typing import Any
import wave

import numpy as np

SAMPLE_RATE = 16000
MAX_RECORD_SECONDS = 60.0


def write_pcm16_wav(path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    output_path = Path(path)
    values = np.asarray(samples)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("Samples must be a mono one-dimensional array")
    if values.dtype != np.int16:
        if np.issubdtype(values.dtype, np.floating):
            values = np.clip(values, -1.0, 1.0) * 32767.0
        values = values.astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(values.astype("<i2", copy=False).tobytes())
    return output_path


def read_pcm16_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1:
            raise ValueError("Audio must be mono")
        if source.getsampwidth() != 2:
            raise ValueError("Audio must use PCM16 samples")
        if source.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Audio must use {SAMPLE_RATE} Hz")
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    return np.frombuffer(frames, dtype="<i2").copy(), sample_rate


def record_microphone(
    output_path: str | Path,
    seconds: float,
    device: str | int | None = None,
    sounddevice_module: Any | None = None,
) -> Path:
    if not 0 < seconds <= MAX_RECORD_SECONDS:
        raise ValueError(f"seconds must be in (0, {MAX_RECORD_SECONDS}]")
    if sounddevice_module is None:
        import sounddevice

        sounddevice_module = sounddevice
    frames = int(round(seconds * SAMPLE_RATE))
    samples = sounddevice_module.rec(
        frames,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        device=device,
    )
    sounddevice_module.wait()
    return write_pcm16_wav(output_path, samples, SAMPLE_RATE)
