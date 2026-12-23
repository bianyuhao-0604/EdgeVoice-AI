import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.download_whisper import (
    MODEL_ASSETS,
    TINY,
    Asset,
    download_asset,
)


class DownloadWhisperTests(unittest.TestCase):
    def test_valid_cached_asset_skips_network(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            output = output_dir / TINY.filename
            output.write_bytes(b"tiny")
            opener = Mock(side_effect=AssertionError("network must not be used"))

            with patch("scripts.download_whisper.file_digest", return_value=TINY.sha256):
                self.assertEqual(download_asset(TINY, output_dir, opener), output)

            opener.assert_not_called()

    def test_invalid_cached_asset_is_replaced(self):
        payload = b"new model"
        asset = Asset("model.bin", "example/models", hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            output = output_dir / asset.filename
            output.write_bytes(b"old model")
            opener = Mock(return_value=io.BytesIO(payload))

            self.assertEqual(download_asset(asset, output_dir, opener), output)

            self.assertEqual(output.read_bytes(), payload)
            opener.assert_called_once()

    def test_checksum_mismatch_removes_partial_file(self):
        asset = Asset("model.bin", "example/models", hashlib.sha256(b"expected").hexdigest())
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            opener = Mock(return_value=io.BytesIO(b"corrupt"))

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download_asset(asset, output_dir, opener)

            self.assertFalse((output_dir / "model.bin.part").exists())
            self.assertFalse((output_dir / "model.bin").exists())

    def test_asset_checksums_use_lfs_sha256_instead_of_xet_hash(self):
        self.assertEqual(TINY.sha256, "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21")
        self.assertNotEqual(TINY.sha256, "518970a29bedb265f23ac48d486ddbc63bedffd90967b10140ae5ac61243acf3")

    def test_only_multilingual_tiny_base_small_are_exposed(self):
        self.assertEqual(set(MODEL_ASSETS), {"tiny", "base", "small"})
        for name, asset in MODEL_ASSETS.items():
            self.assertEqual(asset.filename, f"ggml-{name}.bin")
            self.assertNotIn(".en", asset.filename)


if __name__ == "__main__":
    unittest.main()
