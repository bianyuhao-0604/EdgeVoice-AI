import unittest

from voice.speak import build_parser


class TTSCLITests(unittest.TestCase):
    def test_cli_requires_text(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args([])

    def test_cli_accepts_text_and_output(self):
        args = build_parser().parse_args(["--text", "你好", "--output", "speech.wav"])

        self.assertEqual(args.text, "你好")
        self.assertEqual(args.output.name, "speech.wav")
        self.assertEqual(args.threads, 2)


if __name__ == "__main__":
    unittest.main()
