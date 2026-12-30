from __future__ import annotations

from pathlib import Path
import threading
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


def read_pcm16_wav(
    path: str | Path,
    expected_sample_rate: int | None = SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1:
            raise ValueError("Audio must be mono")
        if source.getsampwidth() != 2:
            raise ValueError("Audio must use PCM16 samples")
        if expected_sample_rate is not None and source.getframerate() != expected_sample_rate:
            raise ValueError(f"Audio must use {expected_sample_rate} Hz")
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    return np.frombuffer(frames, dtype="<i2").copy(), sample_rate


def resample_pcm16(samples: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    values = np.asarray(samples)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Samples must be a non-empty one-dimensional array")
    output_size = max(1, round(values.size * target_rate / source_rate))
    positions = np.linspace(0, values.size - 1, output_size)
    resampled = np.interp(positions, np.arange(values.size), values.astype(np.float64))
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


def resample_wav(input_path: str | Path, output_path: str | Path, target_rate: int = SAMPLE_RATE) -> Path:
    samples, source_rate = read_pcm16_wav(input_path, expected_sample_rate=None)
    resampled = resample_pcm16(samples, source_rate, target_rate)
    return write_pcm16_wav(output_path, resampled, target_rate)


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


class SounddeviceWavPlayer:
    def __init__(self, device: str | int | None = None, sounddevice_module: Any | None = None):
        if sounddevice_module is None:
            import sounddevice

            sounddevice_module = sounddevice
        self.device = device
        self.sounddevice = sounddevice_module
        self._lock = threading.Lock()

    def play(self, path: str | Path, interrupt_event: Any | None = None) -> None:
        samples, sample_rate = read_pcm16_wav(path, expected_sample_rate=None)
        with self._lock:
            if interrupt_event is not None and interrupt_event.is_set():
                return
            self.sounddevice.play(samples, samplerate=sample_rate, device=self.device)
        self.sounddevice.wait(ignore_errors=False)

    def stop(self) -> None:
        with self._lock:
            self.sounddevice.stop()
