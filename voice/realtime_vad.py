from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.audio import write_pcm16_wav

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class RealtimeVADConfig:
    model_path: Path = Path("models/vad/silero_vad.onnx")
    output_dir: Path = Path("logs/realtime")
    device: int | str | None = 24
    device_name: str = "UM10"
    sample_rate: int = 16000
    channels: int = 1
    dtype: str = "int16"
    window_size: int = 512
    threshold: float = 0.5
    min_silence_duration: float = 0.6
    min_speech_duration: float = 0.25
    max_speech_duration: float = 20.0
    num_threads: int = 2
    provider: str = "cpu"
    buffer_size_in_seconds: float = 30.0
    queue_size: int = 128

    def validate(self) -> None:
        if self.sample_rate != 16000:
            raise ValueError("sample_rate must be 16000")
        if self.channels != 1:
            raise ValueError("channels must be 1")
        if self.dtype != "int16":
            raise ValueError("dtype must be int16")
        if self.window_size != 512:
            raise ValueError("window_size must be 512 for 16 kHz Silero VAD")
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if self.min_silence_duration <= 0:
            raise ValueError("min_silence_duration must be positive")
        if self.min_speech_duration <= 0:
            raise ValueError("min_speech_duration must be positive")
        if self.max_speech_duration <= 0:
            raise ValueError("max_speech_duration must be positive")
        if self.max_speech_duration > self.buffer_size_in_seconds:
            raise ValueError("max_speech_duration must not exceed buffer_size_in_seconds")
        if self.num_threads <= 0:
            raise ValueError("num_threads must be positive")
        if self.provider != "cpu":
            raise ValueError("provider must be cpu")
        if self.queue_size <= 0:
            raise ValueError("queue_size must be positive")


@dataclass(frozen=True)
class SpeechSegment:
    segment_id: int
    start_time: float
    end_time: float
    samples: np.ndarray
    sample_rate: int = 16000

    @property
    def duration_seconds(self) -> float:
        return self.samples.size / self.sample_rate

    @property
    def peak_amplitude(self) -> float:
        return float(np.max(np.abs(self.samples))) if self.samples.size else 0.0

    @property
    def rms_amplitude(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.samples, dtype=np.float64)))) if self.samples.size else 0.0


@dataclass(frozen=True)
class SavedSpeechSegment:
    segment_id: int
    start_time: float
    end_time: float
    duration_seconds: float
    peak_amplitude: float
    rms_amplitude: float
    sample_rate: int
    dropped_blocks: int
    path: Path


@dataclass(frozen=True)
class RuntimeStats:
    total_audio_seconds: float
    total_speech_segments: int
    total_dropped_blocks: int
    average_segment_duration: float
    vad_processing_time: float
    audio_capture_time: float
    average_cpu_percent: float
    peak_rss_bytes: int


def create_silero_vad(config: RealtimeVADConfig) -> Any:
    config.validate()
    if not config.model_path.is_file():
        raise FileNotFoundError(f"Silero VAD model not found: {config.model_path}")

    import sherpa_onnx

    vad_config = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=str(config.model_path),
            threshold=config.threshold,
            min_silence_duration=config.min_silence_duration,
            min_speech_duration=config.min_speech_duration,
            window_size=config.window_size,
            max_speech_duration=config.max_speech_duration,
        ),
        sample_rate=config.sample_rate,
        num_threads=config.num_threads,
        provider=config.provider,
        debug=False,
    )
    if not vad_config.validate():
        raise ValueError("Invalid sherpa-onnx Silero VAD configuration")
    return sherpa_onnx.VoiceActivityDetector(
        vad_config,
        buffer_size_in_seconds=config.buffer_size_in_seconds,
    )


class AudioFrameQueue:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=capacity)
        self.dropped_blocks = 0

    def offer(self, block: np.ndarray) -> bool:
        try:
            self._queue.put_nowait(block)
            return True
        except queue.Full:
            self.dropped_blocks += 1
            return False

    def get(self, timeout: float | None = None) -> np.ndarray:
        return self._queue.get(timeout=timeout)

    def empty(self) -> bool:
        return self._queue.empty()


class AudioCapture:
    def __init__(
        self,
        config: RealtimeVADConfig,
        frames: AudioFrameQueue,
        sounddevice_module: Any,
        stop_event: threading.Event,
    ):
        self.config = config
        self.frames = frames
        self.sounddevice = sounddevice_module
        self.stop_event = stop_event
        self._stream: Any | None = None
        self._error: BaseException | None = None
        self.last_status: str | None = None

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        try:
            if status:
                self.last_status = str(status)
            block = np.asarray(indata)
            if block.ndim != 2 or block.shape[1] != 1:
                raise ValueError("Microphone input must be mono")
            self.frames.offer(block[:, 0].copy())
        except BaseException as error:
            self._error = error
            self.stop_event.set()

    @property
    def active(self) -> bool:
        return bool(self._stream is not None and self._stream.active)

    def start(self) -> None:
        try:
            self._stream = self.sounddevice.InputStream(
                device=self.config.device,
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype,
                blocksize=self.config.window_size,
                callback=self._callback,
            )
            self._stream.start()
            LOGGER.info("[INFO] Microphone initialized")
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
        finally:
            stream.close()

    def raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Audio callback failed: {self._error}") from self._error


class SileroVADProcessor:
    def __init__(
        self,
        config: RealtimeVADConfig,
        detector: Any | None = None,
        on_segment: Callable[[SpeechSegment], None] | None = None,
        on_speech_start: Callable[[], None] | None = None,
        first_segment_id: int = 1,
    ):
        config.validate()
        self.config = config
        self.detector = detector if detector is not None else create_silero_vad(config)
        self.on_segment = on_segment
        self.on_speech_start = on_speech_start
        self._next_segment_id = first_segment_id
        self._speech_active = False
        self._total_samples = 0
        self._total_speech_duration = 0.0
        self._total_segments = 0
        self.vad_processing_time = 0.0
        LOGGER.info("[INFO] Silero VAD initialized")

    @property
    def total_audio_seconds(self) -> float:
        return self._total_samples / self.config.sample_rate

    @property
    def total_speech_segments(self) -> int:
        return self._total_segments

    @property
    def average_segment_duration(self) -> float:
        if not self._total_segments:
            return 0.0
        return self._total_speech_duration / self._total_segments

    def process_block(self, block: np.ndarray) -> None:
        values = np.asarray(block)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1:
            raise ValueError("Audio block must be mono")
        if values.dtype == np.int16:
            values = values.astype(np.float32) / 32768.0
        elif np.issubdtype(values.dtype, np.floating):
            values = values.astype(np.float32)
        else:
            raise TypeError("Audio block must use int16 PCM or float samples")

        for offset in range(0, values.size, self.config.window_size):
            chunk = values[offset : offset + self.config.window_size]
            self._total_samples += chunk.size
            if chunk.size < self.config.window_size:
                chunk = np.pad(chunk, (0, self.config.window_size - chunk.size))
            started_at = time.perf_counter()
            self.detector.accept_waveform(chunk)
            self._update_speech_state()
            self._drain_segments()
            self.vad_processing_time += time.perf_counter() - started_at

    def _update_speech_state(self) -> None:
        active = bool(self.detector.is_speech_detected())
        if active and not self._speech_active:
            if self.on_speech_start is not None:
                self.on_speech_start()
            LOGGER.info("[SPEECH START]")
        elif not active and self._speech_active:
            LOGGER.info("[SPEECH END]")
        self._speech_active = active

    def _drain_segments(self) -> None:
        while not self.detector.empty():
            vad_segment = self.detector.front
            samples = np.asarray(vad_segment.samples, dtype=np.float32).copy()
            start_time = int(vad_segment.start) / self.config.sample_rate
            segment = SpeechSegment(
                segment_id=self._next_segment_id,
                start_time=start_time,
                end_time=start_time + samples.size / self.config.sample_rate,
                samples=samples,
                sample_rate=self.config.sample_rate,
            )
            self.detector.pop()
            self._next_segment_id += 1
            self._total_segments += 1
            self._total_speech_duration += segment.duration_seconds
            if self.on_segment is not None:
                self.on_segment(segment)

    def flush(self) -> None:
        started_at = time.perf_counter()
        self.detector.flush()
        self._update_speech_state()
        self._drain_segments()
        self.vad_processing_time += time.perf_counter() - started_at


class SegmentWriter:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self._saved_ids: set[int] = set()

    @staticmethod
    def next_available_id(output_dir: str | Path) -> int:
        highest = 0
        for path in Path(output_dir).glob("segment_*.wav"):
            try:
                highest = max(highest, int(path.stem.removeprefix("segment_")))
            except ValueError:
                continue
        return highest + 1

    def save(self, segment: SpeechSegment, dropped_blocks: int = 0) -> SavedSpeechSegment:
        if segment.segment_id in self._saved_ids:
            raise ValueError(f"Segment {segment.segment_id} was already saved")
        path = self.output_dir / f"segment_{segment.segment_id:03d}.wav"
        write_pcm16_wav(path, segment.samples, segment.sample_rate)
        self._saved_ids.add(segment.segment_id)
        saved = SavedSpeechSegment(
            segment_id=segment.segment_id,
            start_time=segment.start_time,
            end_time=segment.end_time,
            duration_seconds=segment.duration_seconds,
            peak_amplitude=segment.peak_amplitude,
            rms_amplitude=segment.rms_amplitude,
            sample_rate=segment.sample_rate,
            dropped_blocks=dropped_blocks,
            path=path,
        )
        LOGGER.info(
            "[SEGMENT SAVED]\nID: %03d\nStart: %.3f seconds\nEnd: %.3f seconds\n"
            "Duration: %.3f seconds\nSample Rate: %d\nPeak: %.6f\nRMS: %.6f\n"
            "Dropped Blocks: %d\nPath: %s",
            saved.segment_id,
            saved.start_time,
            saved.end_time,
            saved.duration_seconds,
            saved.sample_rate,
            saved.peak_amplitude,
            saved.rms_amplitude,
            saved.dropped_blocks,
            saved.path,
        )
        return saved


class RealtimeVADRecorder:
    def __init__(
        self,
        config: RealtimeVADConfig,
        detector: Any | None = None,
        sounddevice_module: Any | None = None,
        on_segment_saved: Callable[[SavedSpeechSegment], None] | None = None,
        on_speech_start: Callable[[], None] | None = None,
    ):
        config.validate()
        if sounddevice_module is None:
            import sounddevice

            sounddevice_module = sounddevice
        self.config = config
        self.frames = AudioFrameQueue(config.queue_size)
        self.stop_event = threading.Event()
        self.writer = SegmentWriter(config.output_dir)
        self.processor = SileroVADProcessor(
            config,
            detector=detector,
            on_segment=self._save_segment,
            on_speech_start=on_speech_start,
            first_segment_id=self.writer.next_available_id(config.output_dir),
        )
        self.capture = AudioCapture(config, self.frames, sounddevice_module, self.stop_event)
        self.on_segment_saved = on_segment_saved
        self._worker: threading.Thread | None = None
        self._processing_error: BaseException | None = None
        self._reported_dropped_blocks = 0

    @property
    def worker_is_alive(self) -> bool:
        return bool(self._worker is not None and self._worker.is_alive())

    def _save_segment(self, segment: SpeechSegment) -> None:
        saved = self.writer.save(segment, dropped_blocks=self.frames.dropped_blocks)
        if self.on_segment_saved is not None:
            self.on_segment_saved(saved)
        LOGGER.info("[INFO] Listening...")

    def _process_loop(self) -> None:
        try:
            while not self.stop_event.is_set() or not self.frames.empty():
                try:
                    block = self.frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                self.processor.process_block(block)
        except BaseException as error:
            self._processing_error = error
            self.stop_event.set()
        finally:
            try:
                self.processor.flush()
            except BaseException as error:
                self._processing_error = error
                self.stop_event.set()

    def _report_dropped_blocks(self) -> None:
        current = self.frames.dropped_blocks
        if current > self._reported_dropped_blocks:
            LOGGER.warning(
                "[WARNING] Audio queue overflow: dropped_blocks=%d (new=%d)",
                current,
                current - self._reported_dropped_blocks,
            )
            self._reported_dropped_blocks = current

    def run(self, duration: float | None = None) -> RuntimeStats:
        if duration is not None and duration <= 0:
            raise ValueError("duration must be positive")
        if self._worker is not None:
            raise RuntimeError("Recorder can only be run once")

        self._worker = threading.Thread(target=self._process_loop, name="silero-vad", daemon=True)
        started_at = time.monotonic()
        cpu_total = 0.0
        cpu_samples = 0
        peak_rss = 0
        try:
            import psutil

            process = psutil.Process()
            process.cpu_percent(interval=None)
        except ImportError:
            process = None

        try:
            self._worker.start()
            self.capture.start()
            LOGGER.info("[INFO] Listening...")
            while not self.stop_event.wait(0.1):
                self.capture.raise_if_failed()
                self._report_dropped_blocks()
                if process is not None:
                    cpu_total += process.cpu_percent(interval=None)
                    cpu_samples += 1
                    peak_rss = max(peak_rss, process.memory_info().rss)
                if duration is not None and time.monotonic() - started_at >= duration:
                    break
                if not self.capture.active:
                    raise RuntimeError("Audio stream stopped unexpectedly")
        except KeyboardInterrupt:
            LOGGER.info("[INFO] Interrupted by user")
        finally:
            self.stop_event.set()
            try:
                self.capture.stop()
            finally:
                self._worker.join(timeout=5.0)

        if self.worker_is_alive:
            raise RuntimeError("VAD processing thread did not exit")
        self._report_dropped_blocks()
        self.capture.raise_if_failed()
        if self._processing_error is not None:
            raise RuntimeError(f"VAD processing failed: {self._processing_error}") from self._processing_error
        if self.capture.last_status:
            LOGGER.warning("[WARNING] PortAudio status: %s", self.capture.last_status)
        return RuntimeStats(
            total_audio_seconds=self.processor.total_audio_seconds,
            total_speech_segments=self.processor.total_speech_segments,
            total_dropped_blocks=self.frames.dropped_blocks,
            average_segment_duration=self.processor.average_segment_duration,
            vad_processing_time=self.processor.vad_processing_time,
            audio_capture_time=time.monotonic() - started_at,
            average_cpu_percent=cpu_total / cpu_samples if cpu_samples else 0.0,
            peak_rss_bytes=peak_rss,
        )


def parse_device(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def build_parser() -> argparse.ArgumentParser:
    defaults = RealtimeVADConfig()
    parser = argparse.ArgumentParser(description="Continuous microphone capture with Silero VAD segmentation")
    parser.add_argument("--device", type=parse_device, default=defaults.device)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--model", type=Path, default=defaults.model_path)
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument("--min-silence", type=float, default=defaults.min_silence_duration)
    parser.add_argument("--min-speech", type=float, default=defaults.min_speech_duration)
    parser.add_argument("--max-speech", type=float, default=defaults.max_speech_duration)
    parser.add_argument("--threads", type=int, default=defaults.num_threads)
    parser.add_argument("--queue-size", type=int, default=defaults.queue_size)
    parser.add_argument("--duration", type=float, help="Stop cleanly after this many seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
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
    LOGGER.info("========== EDGEVOICE REALTIME VAD ==========")
    LOGGER.info("Audio Device: %s (%s)", config.device_name, config.device)
    LOGGER.info("Sample Rate: %d", config.sample_rate)
    LOGGER.info("Channels: %d", config.channels)
    LOGGER.info("Block Size: %d", config.window_size)
    LOGGER.info("VAD Model: %s", config.model_path)
    LOGGER.info("Threshold: %.3f", config.threshold)
    LOGGER.info("Min Silence: %.3f", config.min_silence_duration)
    LOGGER.info("Max Speech: %.3f", config.max_speech_duration)
    try:
        recorder = RealtimeVADRecorder(config)
        stats = recorder.run(duration=args.duration)
    except Exception as error:
        LOGGER.error("[ERROR] %s", error)
        return 1
    LOGGER.info(
        "[RUN SUMMARY]\nTotal Audio: %.3f seconds\nSpeech Segments: %d\nDropped Blocks: %d\n"
        "Average Segment: %.3f seconds\nVAD Processing: %.3f seconds\nCapture Wall: %.3f seconds\n"
        "Average Process CPU: %.1f%%\nPeak RSS: %.1f MiB",
        stats.total_audio_seconds,
        stats.total_speech_segments,
        stats.total_dropped_blocks,
        stats.average_segment_duration,
        stats.vad_processing_time,
        stats.audio_capture_time,
        stats.average_cpu_percent,
        stats.peak_rss_bytes / (1024 * 1024),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
