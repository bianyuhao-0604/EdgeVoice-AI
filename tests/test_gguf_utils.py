import struct
import tempfile
import unittest
from pathlib import Path

from scripts.gguf_utils import (
    build_nonthinking_prompt,
    gguf_file_info,
    size_reduction_percent,
    validate_gguf_file,
)


class GGUFUtilsTests(unittest.TestCase):
    def test_valid_gguf_header_is_accepted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.gguf"
            path.write_bytes(b"GGUF" + struct.pack("<I", 3) + b"metadata")

            info = validate_gguf_file(path)

            self.assertEqual(info["version"], 3)
            self.assertEqual(info["size_bytes"], 16)

    def test_invalid_magic_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.gguf"
            path.write_bytes(b"NOPE" + struct.pack("<I", 3))

            with self.assertRaisesRegex(ValueError, "magic"):
                validate_gguf_file(path)

    def test_file_info_contains_sha256(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "model.gguf"
            path.write_bytes(b"GGUF" + struct.pack("<I", 3))

            info = gguf_file_info(path)

            self.assertEqual(len(info["sha256"]), 64)
            self.assertEqual(info["size_bytes"], 8)

    def test_nonthinking_prompt_closes_empty_think_block(self):
        prompt = build_nonthinking_prompt("系统", "问题")

        self.assertIn("系统", prompt)
        self.assertIn("问题", prompt)
        self.assertIn("<think>\n\n\n\n</think>", prompt)
        self.assertTrue(prompt.endswith("\n"))

    def test_size_reduction_is_calculated_from_f16(self):
        self.assertEqual(size_reduction_percent(1000, 250), 75.0)


if __name__ == "__main__":
    unittest.main()
