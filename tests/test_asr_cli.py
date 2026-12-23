import unittest

from voice.asr import build_parser


class ASRCLITests(unittest.TestCase):
    def test_audio_and_recording_are_mutually_exclusive(self):
        parser = build_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args(["--audio", "input.wav", "--record-seconds", "3"])

    def test_one_input_mode_is_required(self):
        parser = build_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args([])

    def test_audio_input_does_not_require_recording_output(self):
        args = build_parser().parse_args(["--audio", "input.wav"])

        self.assertEqual(args.audio.name, "input.wav")
        self.assertIsNone(args.record_seconds)


if __name__ == "__main__":
    unittest.main()
