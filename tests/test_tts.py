from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

import numpy as np

from voice.tts import TTSConfig, synthesize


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

        with patch("voice.tts.time.perf_counter", side_effect=[10.0, 11.0]):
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
        self.assertEqual(tts.generate.call_args.args[0], "你好")
        with wave.open(str(self.output), "rb") as source:
            self.assertEqual(source.getnchannels(), 1)
            self.assertEqual(source.getsampwidth(), 2)
            self.assertEqual(source.getframerate(), 44100)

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
