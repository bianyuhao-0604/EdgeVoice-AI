import json
from pathlib import Path
import tempfile
import unittest

from scripts.benchmark_whisper import (
    AudioCase,
    benchmark_cases,
    character_error_rate,
    load_manifest,
    normalize_text,
)
from voice.whisper import TranscriptionResult, WhisperConfig


class WhisperBenchmarkTests(unittest.TestCase):
    def test_normalization_handles_chinese_punctuation_and_english_case(self):
        self.assertEqual(normalize_text("你好， YOLO。"), "你好yolo")
        self.assertEqual(normalize_text("Ｐｙｔｈｏｎ\t测试"), "python测试")

    def test_character_error_rate_counts_edit_operations(self):
        self.assertEqual(character_error_rate("你好", "你好"), 0.0)
        self.assertEqual(character_error_rate("你好", "你"), 0.5)
        self.assertEqual(character_error_rate("你", "你好"), 1.0)
        self.assertEqual(character_error_rate("甲", "乙"), 1.0)

    def test_empty_reference_supports_silence(self):
        self.assertEqual(character_error_rate("", ""), 0.0)
        self.assertEqual(character_error_rate("", "字幕"), 2.0)

    def test_manifest_resolves_audio_relative_to_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "audio.wav").write_bytes(b"wav")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps([{"name": "case-01", "audio": "audio.wav", "reference": "你好"}]),
                encoding="utf-8",
            )

            cases = load_manifest(manifest)

            self.assertEqual(cases, [AudioCase("case-01", root / "audio.wav", "你好")])

    def test_manifest_rejects_missing_reference(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "audio.wav").write_bytes(b"wav")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([{"name": "case", "audio": "audio.wav"}]), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "reference"):
                load_manifest(manifest)

    def test_manifest_rejects_duplicate_audio(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "audio.wav").write_bytes(b"wav")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps([
                    {"name": "one", "audio": "audio.wav", "reference": "一"},
                    {"name": "two", "audio": "audio.wav", "reference": "二"},
                ]),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Duplicate audio"):
                load_manifest(manifest)

    def test_benchmark_preserves_text_and_aggregates_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model = root / "ggml-tiny.bin"
            model.write_bytes(b"tiny")
            cases = [AudioCase("speech", root / "speech.wav", "你好")]
            config = WhisperConfig(root / "whisper-cli", model, None)

            def fake_transcribe(audio_path, current_config):
                return TranscriptionResult("你", 2.0, 1.0, 0.5)

            report = benchmark_cases(
                cases,
                {"tiny": model},
                lambda path: config,
                transcriber=fake_transcribe,
            )

            case = report["models"]["tiny"]["cases"][0]
            self.assertEqual(case["reference"], "你好")
            self.assertEqual(case["text"], "你")
            self.assertEqual(case["character_error_rate"], 0.5)
            self.assertEqual(report["models"]["tiny"]["summary"]["mean_character_error_rate"], 0.5)
            self.assertEqual(report["models"]["tiny"]["summary"]["real_time_factor"], 0.5)


if __name__ == "__main__":
    unittest.main()
