from collections import deque
from pathlib import Path
import queue
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from voice.realtime_vad import (
    AudioFrameQueue,
    RealtimeVADConfig,
    RealtimeVADRecorder,
    SegmentWriter,
    SileroVADProcessor,
    SpeechSegment,
    create_silero_vad,
    main,
)


class FakeVAD:
    def __init__(self):
        self._completed = deque()
        self._current_samples = None
        self._current_start = 0
        self._silence_samples = 0
        self._offset = 0
        self.received_sizes = []
        self.flush_calls = 0

    def accept_waveform(self, samples):
        values = np.asarray(samples, dtype=np.float32)
        self.received_sizes.append(values.size)
        is_speech = bool(values.size and np.max(np.abs(values)) > 0.1)
        start = self._offset
        self._offset += values.size
        if is_speech:
            if self._current_samples is None:
                self._current_samples = []
                self._current_start = start
            self._current_samples.append(values.copy())
            self._silence_samples = 0
        elif self._current_samples is not None:
            self._current_samples.append(values.copy())
            self._silence_samples += values.size
            if self._silence_samples >= 9600:
                self._emit()

    def _emit(self):
        if self._current_samples is None:
            return
        samples = np.concatenate(self._current_samples)
        if samples.size >= 4000:
            self._completed.append((self._current_start, samples))
        self._current_samples = None
        self._silence_samples = 0

    def empty(self):
        return not self._completed

    @property
    def front(self):
        start, samples = self._completed[0]
        return type("VADSegment", (), {"start": start, "samples": samples})()

    def pop(self):
        self._completed.popleft()

    def flush(self):
        self.flush_calls += 1
        self._emit()

    def is_speech_detected(self):
        return self._current_samples is not None


def speech_blocks(count):
    return [np.full(512, 16000, dtype=np.int16) for _ in range(count)]


def silence_blocks(count):
    return [np.zeros(512, dtype=np.int16) for _ in range(count)]


def make_segment(segment_id=1, samples=None):
    values = np.full(1600, 0.25, dtype=np.float32) if samples is None else samples
    return SpeechSegment(
        segment_id=segment_id,
        start_time=0.0,
        end_time=values.size / 16000,
        samples=values,
        sample_rate=16000,
    )


class RealtimeVADConfigTests(unittest.TestCase):
    def test_defaults_match_jetson_configuration(self):
        config = RealtimeVADConfig()

        self.assertEqual(config.sample_rate, 16000)
        self.assertEqual(config.channels, 1)
        self.assertEqual(config.dtype, "int16")
        self.assertEqual(config.window_size, 512)
        self.assertEqual(config.device, 24)
        self.assertEqual(config.queue_size, 128)
        self.assertEqual(config.buffer_size_in_seconds, 30.0)
        self.assertEqual(config.model_path, Path("models/vad/silero_vad.onnx"))
        config.validate()

    def test_rejects_invalid_values(self):
        invalid_values = {
            "threshold": (0.0, 1.1),
            "min_silence_duration": (0.0, -1.0),
            "min_speech_duration": (0.0, -1.0),
            "max_speech_duration": (0.0, 31.0),
            "num_threads": (0, -1),
            "queue_size": (0, -1),
            "window_size": (0, 256),
        }
        for field, values in invalid_values.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        RealtimeVADConfig(**{field: value}).validate()

    def test_missing_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = RealtimeVADConfig(model_path=Path(temp_dir) / "missing.onnx")
            with self.assertRaisesRegex(FileNotFoundError, r"missing\.onnx"):
                create_silero_vad(config)


class SileroVADProcessorTests(unittest.TestCase):
    def process(self, blocks, detector=None):
        detector = detector or FakeVAD()
        segments = []
        processor = SileroVADProcessor(RealtimeVADConfig(), detector=detector, on_segment=segments.append)
        for block in blocks:
            processor.process_block(block)
        return processor, detector, segments

    def test_silence_does_not_create_segments(self):
        processor, _, segments = self.process(silence_blocks(40))

        processor.flush()

        self.assertEqual(segments, [])

    def test_single_speech_segment_is_detected(self):
        _, _, segments = self.process(speech_blocks(16) + silence_blocks(20))

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].segment_id, 1)
        self.assertEqual(segments[0].start_time, 0.0)
        self.assertGreater(segments[0].duration_seconds, 0.25)
        self.assertGreater(segments[0].peak_amplitude, 0.4)
        self.assertGreater(segments[0].rms_amplitude, 0.0)

    def test_two_speech_segments_are_split(self):
        blocks = speech_blocks(16) + silence_blocks(20) + speech_blocks(16) + silence_blocks(20)

        _, _, segments = self.process(blocks)

        self.assertEqual([segment.segment_id for segment in segments], [1, 2])
        self.assertGreater(segments[1].start_time, segments[0].start_time)

    def test_speech_start_callback_runs_once_per_segment(self):
        speech_starts = []
        processor = SileroVADProcessor(
            RealtimeVADConfig(),
            detector=FakeVAD(),
            on_speech_start=lambda: speech_starts.append(1),
        )

        processor.process_block(speech_blocks(2)[0])
        processor.process_block(speech_blocks(2)[0])
        for block in silence_blocks(20):
            processor.process_block(block)
        processor.process_block(speech_blocks(2)[0])

        self.assertEqual(len(speech_starts), 2)

    def test_completed_segment_is_not_saved_twice(self):
        processor, _, segments = self.process(speech_blocks(16) + silence_blocks(20))

        processor.flush()
        processor.flush()

        self.assertEqual(len(segments), 1)

    def test_flush_emits_last_unfinished_segment(self):
        processor, detector, segments = self.process(speech_blocks(16))

        self.assertEqual(segments, [])
        processor.flush()

        self.assertEqual(detector.flush_calls, 1)
        self.assertEqual(len(segments), 1)

    def test_partial_window_is_padded_and_counted_once(self):
        detector = FakeVAD()
        processor = SileroVADProcessor(RealtimeVADConfig(), detector=detector)

        processor.process_block(np.full(513, 16000, dtype=np.int16))
        processor.flush()

        self.assertEqual(detector.received_sizes, [512, 512])
        self.assertAlmostEqual(processor.total_audio_seconds, 513 / 16000)


class SegmentWriterTests(unittest.TestCase):
    def test_wav_is_mono_16khz_pcm16(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = SegmentWriter(temp_dir)

            saved = writer.save(make_segment(), dropped_blocks=3)

            self.assertEqual(saved.path.name, "segment_001.wav")
            self.assertEqual(saved.dropped_blocks, 3)
            with wave.open(str(saved.path), "rb") as source:
                self.assertEqual(source.getnchannels(), 1)
                self.assertEqual(source.getsampwidth(), 2)
                self.assertEqual(source.getframerate(), 16000)
                self.assertEqual(source.getnframes(), 1600)

    def test_duplicate_segment_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = SegmentWriter(temp_dir)
            segment = make_segment()
            writer.save(segment)

            with self.assertRaisesRegex(ValueError, "already saved"):
                writer.save(segment)


class AudioFrameQueueTests(unittest.TestCase):
    def test_queue_is_bounded_and_counts_overflow(self):
        frames = AudioFrameQueue(1)
        first = np.zeros(512, dtype=np.int16)
        second = np.ones(512, dtype=np.int16)

        self.assertTrue(frames.offer(first))
        self.assertFalse(frames.offer(second))
        self.assertEqual(frames.dropped_blocks, 1)
        np.testing.assert_array_equal(frames.get(timeout=0), first)
        with self.assertRaises(queue.Empty):
            frames.get(timeout=0)


class RecordingLifecycleTests(unittest.TestCase):
    @patch("voice.realtime_vad.RealtimeVADRecorder", side_effect=OSError("PortAudio device error"))
    def test_cli_reports_portaudio_errors(self, recorder_mock):
        self.assertEqual(main([]), 1)

    def test_simulated_stream_produces_wav_through_worker(self):
        blocks = speech_blocks(16) + silence_blocks(20)

        class FakeStream:
            def __init__(self, callback):
                self.callback = callback
                self.active = False
                self.closed = False

            def start(self):
                self.active = True
                for block in blocks:
                    self.callback(block.reshape(-1, 1), block.size, None, None)

            def stop(self):
                self.active = False

            def close(self):
                self.closed = True

        class FakeSoundDevice:
            def InputStream(self, **kwargs):
                self.stream = FakeStream(kwargs["callback"])
                return self.stream

        with tempfile.TemporaryDirectory() as temp_dir:
            sounddevice = FakeSoundDevice()
            saved_segments = []
            recorder = RealtimeVADRecorder(
                RealtimeVADConfig(output_dir=Path(temp_dir)),
                detector=FakeVAD(),
                sounddevice_module=sounddevice,
                on_segment_saved=saved_segments.append,
            )

            stats = recorder.run(duration=0.05)

            self.assertEqual(stats.total_speech_segments, 1)
            self.assertEqual(stats.total_dropped_blocks, 0)
            self.assertAlmostEqual(stats.total_audio_seconds, 36 * 512 / 16000)
            self.assertTrue((Path(temp_dir) / "segment_001.wav").is_file())
            self.assertEqual(len(saved_segments), 1)
            self.assertEqual(saved_segments[0].segment_id, 1)
            self.assertEqual(saved_segments[0].path, Path(temp_dir) / "segment_001.wav")
            self.assertTrue(sounddevice.stream.closed)
            self.assertFalse(recorder.worker_is_alive)

    def test_device_error_is_reported_and_worker_exits(self):
        class BrokenSoundDevice:
            def InputStream(self, **kwargs):
                raise RuntimeError("device disconnected")

        recorder = RealtimeVADRecorder(
            RealtimeVADConfig(),
            detector=FakeVAD(),
            sounddevice_module=BrokenSoundDevice(),
        )

        with self.assertRaisesRegex(RuntimeError, "device disconnected"):
            recorder.run()
        self.assertFalse(recorder.worker_is_alive)

    def test_ctrl_c_closes_stream_and_flushes(self):
        events = []

        class FakeStream:
            active = True

            def start(self):
                events.append("start")
                raise KeyboardInterrupt

            def stop(self):
                events.append("stop")

            def close(self):
                events.append("close")

        class FakeSoundDevice:
            def InputStream(self, **kwargs):
                return FakeStream()

        detector = FakeVAD()
        recorder = RealtimeVADRecorder(
            RealtimeVADConfig(),
            detector=detector,
            sounddevice_module=FakeSoundDevice(),
        )

        stats = recorder.run()

        self.assertEqual(events, ["start", "stop", "close"])
        self.assertEqual(detector.flush_calls, 1)
        self.assertFalse(recorder.worker_is_alive)
        self.assertEqual(stats.total_speech_segments, 0)


if __name__ == "__main__":
    unittest.main()
