import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from inference.streaming import GenerationMetrics, GenerationResult
from voice.realtime_chat import build_parser, create_audio_player, create_cli_whisper_config, main
from voice.audio import AplayWavPlayer
from voice.realtime_conversation import RealtimeConversation
from voice.realtime_vad import RuntimeStats, SavedSpeechSegment
from voice.tts import SynthesisResult
from voice.whisper import TranscriptionResult


class FakeQwen:
    def generate(self, conversation, interrupt_event):
        return GenerationResult(
            text="实时回答",
            metrics=GenerationMetrics(10, 5, 1.0, 0.1, 1.0, 5.0, None),
        )


class FakeRecorder:
    def __init__(self, config, on_segment_saved, on_speech_start):
        self.config = config
        self.on_segment_saved = on_segment_saved
        self.on_speech_start = on_speech_start

    def run(self, duration=None):
        self.on_speech_start()
        self.on_segment_saved(
            SavedSpeechSegment(
                segment_id=1,
                start_time=0.0,
                end_time=1.0,
                duration_seconds=1.0,
                peak_amplitude=0.5,
                rms_amplitude=0.1,
                sample_rate=16000,
                dropped_blocks=0,
                path=self.config.output_dir / "segment_001.wav",
            )
        )
        return RuntimeStats(1.0, 1, 0, 1.0, 0.01, 1.0, 1.0, 1024)


class RealtimeChatTests(unittest.TestCase):
    def test_jetson_environment_selects_aplay_player(self):
        with patch.dict(
            os.environ,
            {
                "EDGEVOICE_PLAYBACK_BACKEND": "aplay",
                "EDGEVOICE_APLAY_DEVICE": "plughw:0,3",
            },
        ):
            player = create_audio_player(None)

        self.assertIsInstance(player, AplayWavPlayer)
        self.assertEqual(player.device, "plughw:0,3")

    def test_cli_inherits_jetson_whisper_environment_and_allows_override(self):
        with patch.dict(
            os.environ,
            {
                "EDGEVOICE_WHISPER_CLI": "/opt/jetson/whisper-cli",
                "EDGEVOICE_WHISPER_GPU": "1",
            },
        ):
            inherited = create_cli_whisper_config(build_parser().parse_args([]))
            overridden = create_cli_whisper_config(build_parser().parse_args([
                "--whisper-cli", "/tmp/custom-whisper",
                "--whisper-cpu",
            ]))

        self.assertEqual(inherited.executable, Path("/opt/jetson/whisper-cli"))
        self.assertTrue(inherited.use_gpu)
        self.assertEqual(overridden.executable, Path("/tmp/custom-whisper"))
        self.assertFalse(overridden.use_gpu)

    def test_cli_connects_vad_to_assistant_and_saves_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_path = root / "report.json"
            session_path = root / "session.json"
            with (
                patch("voice.realtime_chat.RealtimeVADRecorder", FakeRecorder),
                patch("voice.realtime_chat.create_qwen_backend", return_value=FakeQwen()),
                patch(
                    "voice.realtime_chat.transcribe",
                    return_value=TranscriptionResult("实时问题", 1.0, 0.2, 0.2),
                ),
                patch(
                    "voice.realtime_chat.synthesize",
                    side_effect=lambda text, output, config: SynthesisResult(
                        output_path=output,
                        sample_rate=44100,
                        audio_seconds=1.0,
                        wall_seconds=0.2,
                        real_time_factor=0.2,
                        samples=44100,
                    ),
                ),
            ):
                exit_code = main([
                    "--duration", "0.1",
                    "--output-dir", str(root / "segments"),
                    "--assistant-output-dir", str(root / "assistant"),
                    "--session", str(session_path),
                    "--report", str(report_path),
                    "--no-playback",
                ])

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 0)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["turns"][0]["segment_id"], 1)
            self.assertEqual(report["turns"][0]["recognized_text"], "实时问题")
            self.assertEqual(report["turns"][0]["answer_text"], "实时回答")
            self.assertTrue(session_path.is_file())

    def test_corrupt_session_returns_json_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            session_path = root / "session.json"
            report_path = root / "report.json"
            session_path.write_text("{broken", encoding="utf-8")

            exit_code = main([
                "--session", str(session_path),
                "--report", str(report_path),
                "--resume",
                "--no-playback",
            ])

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 1)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["runtime_error"])

    def test_close_error_does_not_hide_capture_error(self):
        class CaptureErrorRecorder(FakeRecorder):
            def run(self, duration=None):
                super().run(duration)
                raise RuntimeError("capture failed")

        original_close = RealtimeConversation.close
        close_timeouts = []

        def close_then_raise(instance, timeout=None):
            close_timeouts.append(timeout)
            original_close(instance, timeout=timeout)
            raise RuntimeError("close failed")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_path = root / "report.json"
            with (
                patch("voice.realtime_chat.RealtimeVADRecorder", CaptureErrorRecorder),
                patch("voice.realtime_chat.create_qwen_backend", return_value=FakeQwen()),
                patch(
                    "voice.realtime_chat.transcribe",
                    return_value=TranscriptionResult("实时问题", 1.0, 0.2, 0.2),
                ),
                patch(
                    "voice.realtime_chat.synthesize",
                    side_effect=lambda text, output, config: SynthesisResult(
                        output_path=output,
                        sample_rate=44100,
                        audio_seconds=1.0,
                        wall_seconds=0.2,
                        real_time_factor=0.2,
                        samples=44100,
                    ),
                ),
                patch.object(RealtimeConversation, "close", close_then_raise),
            ):
                exit_code = main([
                    "--duration", "0.1",
                    "--output-dir", str(root / "segments"),
                    "--assistant-output-dir", str(root / "assistant"),
                    "--session", str(root / "session.json"),
                    "--report", str(report_path),
                    "--no-playback",
                ])

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 1)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["runtime_error"], "capture failed")
            self.assertEqual(close_timeouts, [30.0])

    def test_live_worker_after_close_timeout_skips_partial_save_and_turns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            session_path = root / "session.json"
            report_path = root / "report.json"
            with (
                patch("voice.realtime_chat.RealtimeVADRecorder", FakeRecorder),
                patch("voice.realtime_chat.create_qwen_backend", return_value=FakeQwen()),
                patch(
                    "voice.realtime_chat.transcribe",
                    return_value=TranscriptionResult("实时问题", 1.0, 0.2, 0.2),
                ),
                patch(
                    "voice.realtime_chat.synthesize",
                    side_effect=lambda text, output, config: SynthesisResult(
                        output_path=output,
                        sample_rate=44100,
                        audio_seconds=1.0,
                        wall_seconds=0.2,
                        real_time_factor=0.2,
                        samples=44100,
                    ),
                ),
                patch.object(
                    RealtimeConversation,
                    "close",
                    side_effect=RuntimeError("close timed out"),
                ),
                patch.object(
                    RealtimeConversation,
                    "worker_is_alive",
                    new_callable=PropertyMock,
                    return_value=True,
                ),
            ):
                exit_code = main([
                    "--duration", "0.1",
                    "--output-dir", str(root / "segments"),
                    "--assistant-output-dir", str(root / "assistant"),
                    "--session", str(session_path),
                    "--report", str(report_path),
                    "--no-playback",
                ])

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 1)
            self.assertEqual(report["runtime_error"], "close timed out")
            self.assertEqual(report["turns"], [])
            self.assertFalse(session_path.exists())


if __name__ == "__main__":
    unittest.main()
