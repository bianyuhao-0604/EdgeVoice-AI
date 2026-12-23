import json
from pathlib import Path
import unittest

from inference.streaming import GenerationMetrics, GenerationResult
from voice.assistant import VoiceTurnResult
from voice.tts import SynthesisResult
from voice.voice_chat import build_parser, result_to_dict
from voice.whisper import TranscriptionResult


class VoiceChatTests(unittest.TestCase):
    def test_audio_is_required_and_repeatable(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args([])
        args = build_parser().parse_args(["--audio", "one.wav", "--audio", "two.wav"])

        self.assertEqual([path.name for path in args.audio], ["one.wav", "two.wav"])

    def test_result_is_json_serializable(self):
        result = VoiceTurnResult(
            status="completed",
            turn_index=1,
            wall_seconds=2.0,
            recognized_text="问题",
            answer_text="回答",
            transcription=TranscriptionResult("问题", 1.0, 0.2, 0.2),
            generation=GenerationResult("回答", GenerationMetrics(10, 5, 1.0, 0.1, 1.0, 5.0, None)),
            synthesis=SynthesisResult(Path("turn.wav"), 44100, 1.0, 0.2, 0.2, 44100),
        )

        payload = result_to_dict(result)
        rendered = json.dumps(payload, ensure_ascii=False)

        self.assertIn("回答", rendered)
        self.assertEqual(payload["synthesis"]["output_path"], "turn.wav")


if __name__ == "__main__":
    unittest.main()
