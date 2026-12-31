from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

import numpy as np

from voice.tts import CachedTTS, SynthesisResult, TTSConfig, synthesize


def write_test_wave(path, samples, sample_rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


class TTSTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.model_dir = root / "model"
        self.model_dir.mkdir()
        for name in ("model.onnx", "lexicon.txt", "tokens.txt"):
            (self.model_dir / name).write_bytes(b"asset")
        self.output = root / "output" / "speech.wav"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_synthesize_writes_pcm16_and_calculates_rtf(self):
        audio = SimpleNamespace(samples=np.zeros(44100, dtype=np.float32), sample_rate=44100)
        tts = Mock()
        tts.generate.return_value = audio

        with patch("voice.tts.time.perf_counter", side_effect=[10.0, 11.0, 11.25]):
            result = synthesize(
                " 你好 ",
                self.output,
                TTSConfig(self.model_dir, num_threads=2),
                tts_factory=lambda config: tts,
                wave_writer=write_test_wave,
            )

        self.assertEqual(result.audio_seconds, 1.0)
        self.assertEqual(result.wall_seconds, 1.0)
        self.assertEqual(result.real_time_factor, 1.0)
        self.assertEqual(result.samples, 44100)
        self.assertEqual(result.model_init_seconds, 0.0)
        self.assertEqual(result.generation_seconds, 1.0)
        self.assertEqual(result.wav_write_seconds, 0.25)
        self.assertEqual(tts.generate.call_args.args[0], "你好")
        with wave.open(str(self.output), "rb") as source:
            self.assertEqual(source.getnchannels(), 1)
            self.assertEqual(source.getsampwidth(), 2)
            self.assertEqual(source.getframerate(), 44100)

    def test_synthesis_result_timing_fields_default_to_zero(self):
        result = SynthesisResult(self.output, 44100, 1.0, 0.2, 0.2, 44100)

        self.assertEqual(result.model_init_seconds, 0.0)
        self.assertEqual(result.generation_seconds, 0.0)
        self.assertEqual(result.wav_write_seconds, 0.0)

    def test_synthesize_accepts_prebuilt_runtime(self):
        audio = SimpleNamespace(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)
        tts = Mock()
        tts.generate.return_value = audio
        generation_config = SimpleNamespace(sid=0, speed=1.0, silence_scale=0.2)
        tts_factory = Mock(side_effect=AssertionError("factory must not be called"))

        result = synthesize(
            "你好",
            self.output,
            TTSConfig(self.model_dir),
            tts_factory=tts_factory,
            wave_writer=write_test_wave,
            runtime=(tts, generation_config),
        )

        tts_factory.assert_not_called()
        tts.generate.assert_called_once_with("你好", generation_config)
        self.assertEqual(result.samples, 16000)

    def test_cached_tts_reuses_runtime_and_reports_cold_init_once(self):
        audio = SimpleNamespace(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)
        tts = Mock()
        tts.generate.return_value = audio
        generation_config = SimpleNamespace(sid=0, speed=1.0, silence_scale=0.2)
        runtime_factory = Mock(return_value=(tts, generation_config))
        engine = CachedTTS(TTSConfig(self.model_dir), runtime_factory=runtime_factory)
        second_output = self.output.with_name("second.wav")

        with (
            patch("voice.tts.write_soundfile", side_effect=write_test_wave),
            patch(
                "voice.tts.time.perf_counter",
                side_effect=[1.0, 4.0, 10.0, 12.0, 12.5, 20.0, 21.0, 21.25],
            ),
        ):
            first = engine.synthesize("第一句", self.output)
            second = engine.synthesize("第二句", second_output)

        self.assertEqual(runtime_factory.call_count, 1)
        self.assertEqual(tts.generate.call_count, 2)
        self.assertEqual(first.model_init_seconds, 3.0)
        self.assertEqual(first.generation_seconds, 2.0)
        self.assertEqual(first.wav_write_seconds, 0.5)
        self.assertEqual(second.model_init_seconds, 0.0)
        self.assertEqual(second.generation_seconds, 1.0)
        self.assertEqual(second.wav_write_seconds, 0.25)

    def test_cached_tts_initializes_runtime_once_across_threads(self):
        audio = SimpleNamespace(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)
        tts = Mock()
        tts.generate.return_value = audio
        generation_config = SimpleNamespace(sid=0, speed=1.0, silence_scale=0.2)

        def create_runtime(config):
            time.sleep(0.01)
            return tts, generation_config

        runtime_factory = Mock(side_effect=create_runtime)
        engine = CachedTTS(TTSConfig(self.model_dir), runtime_factory=runtime_factory)
        barrier = threading.Barrier(6)

        def run(index):
            barrier.wait()
            return engine.synthesize(f"第{index}句", self.output.with_name(f"speech-{index}.wav"))

        with (
            patch("voice.tts.write_soundfile", side_effect=write_test_wave),
            ThreadPoolExecutor(max_workers=6) as executor,
        ):
            results = list(executor.map(run, range(6)))

        self.assertEqual(runtime_factory.call_count, 1)
        self.assertEqual(tts.generate.call_count, 6)
        self.assertEqual(len(results), 6)

    def test_empty_text_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            synthesize("  ", self.output, TTSConfig(self.model_dir))

    def test_empty_generated_audio_is_rejected(self):
        tts = Mock()
        tts.generate.return_value = SimpleNamespace(samples=np.array([]), sample_rate=44100)

        with self.assertRaisesRegex(ValueError, "empty audio"):
            synthesize(
                "你好",
                self.output,
                TTSConfig(self.model_dir),
                tts_factory=lambda config: tts,
                wave_writer=write_test_wave,
            )

    def test_invalid_parameters_are_rejected(self):
        for kwargs in ({"num_threads": 0}, {"speed": 0}, {"speed": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    synthesize("你好", self.output, TTSConfig(self.model_dir, **kwargs))

    def test_missing_model_assets_are_rejected(self):
        (self.model_dir / "model.onnx").unlink()

        with self.assertRaisesRegex(FileNotFoundError, "model.onnx"):
            synthesize("你好", self.output, TTSConfig(self.model_dir))


if __name__ == "__main__":
    unittest.main()
