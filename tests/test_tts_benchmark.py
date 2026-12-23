from pathlib import Path
import unittest

from scripts.benchmark_tts import TTSCase, benchmark_cases
from voice.tts import SynthesisResult, TTSConfig
from voice.whisper import TranscriptionResult, WhisperConfig


class TTSBenchmarkTests(unittest.TestCase):
    def test_benchmark_preserves_text_and_metrics(self):
        result = SynthesisResult(Path("a.wav"), 44100, 2.0, 1.0, 0.5, 88200)

        report = benchmark_cases(
            [TTSCase("zh", "你好")],
            TTSConfig(Path("model")),
            synthesizer=lambda text, output, config: result,
        )

        self.assertEqual(report["cases"][0]["text"], "你好")
        self.assertEqual(report["cases"][0]["audio_seconds"], 2.0)
        self.assertEqual(report["summary"]["real_time_factor"], 0.5)

    def test_benchmark_rejects_empty_case_text(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            benchmark_cases(
                [TTSCase("empty", " ")],
                TTSConfig(Path("model")),
                synthesizer=lambda text, output, config: None,
            )

    def test_optional_whisper_roundtrip_is_saved(self):
        synthesis = SynthesisResult(Path("a.wav"), 44100, 2.0, 1.0, 0.5, 88200)
        whisper_config = WhisperConfig(Path("whisper-cli"), Path("model.bin"), None)

        report = benchmark_cases(
            [TTSCase("zh", "你好")],
            TTSConfig(Path("model")),
            synthesizer=lambda text, output, config: synthesis,
            roundtrip_config=whisper_config,
            transcriber=lambda path, config: TranscriptionResult("你好", 2.0, 1.0, 0.5),
            resampler=lambda input_path, output_path: output_path,
        )

        self.assertEqual(report["cases"][0]["whisper_text"], "你好")
        self.assertEqual(report["cases"][0]["whisper_character_error_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
