import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.download_github_asset import download_github_asset, download_range


class DownloadGitHubAssetTests(unittest.TestCase):
    def test_valid_cached_archive_skips_network(self):
        payload = b"archive"
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "asset.zip"
            output.write_bytes(payload)
            opener = Mock(side_effect=AssertionError("network must not be used"))

            result = download_github_asset(
                "https://example.com/asset.zip",
                output,
                hashlib.sha256(payload).hexdigest(),
                len(payload),
                opener=opener,
            )

            self.assertEqual(result, output)
            opener.assert_not_called()

    def test_uppercase_expected_sha256_is_accepted(self):
        payload = b"archive"
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "asset.zip"
            opener = Mock(return_value=io.BytesIO(payload))

            result = download_github_asset(
                "https://example.com/asset.zip",
                output,
                hashlib.sha256(payload).hexdigest().upper(),
                len(payload),
                opener=opener,
            )

            self.assertEqual(result.read_bytes(), payload)

    def test_download_without_expected_hash_is_allowed(self):
        payload = b"unsigned archive"
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "asset.zip"
            opener = Mock(return_value=io.BytesIO(payload))

            result = download_github_asset(
                "https://example.com/asset.zip",
                output,
                None,
                len(payload),
                opener=opener,
            )

            self.assertEqual(result.read_bytes(), payload)

    def test_ranges_are_downloaded_and_reassembled(self):
        payload = bytes(range(16))
        ranges = []

        def opener(request, timeout):
            byte_range = request.headers["Range"]
            ranges.append(byte_range)
            start, end = byte_range.removeprefix("bytes=").split("-")
            return io.BytesIO(payload[int(start):int(end) + 1])

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "asset.zip"
            result = download_github_asset(
                "https://example.com/asset.zip",
                output,
                hashlib.sha256(payload).hexdigest(),
                len(payload),
                chunk_size=4,
                workers=2,
                opener=opener,
            )

            self.assertEqual(result.read_bytes(), payload)
            self.assertCountEqual(ranges, ["bytes=0-3", "bytes=4-7", "bytes=8-11", "bytes=12-15"])

    def test_mismatched_content_range_is_rejected(self):
        class Response(io.BytesIO):
            def __init__(self):
                super().__init__(b"1234")
                self.headers = {"Content-Range": "bytes 4-7/16"}

        with patch("scripts.download_github_asset.time.sleep", return_value=None):
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                download_range("https://example.com/asset.zip", 0, 3, lambda request, timeout: Response())

    def test_short_range_response_is_rejected_and_cleaned_up(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "asset.zip"
            with patch("scripts.download_github_asset.time.sleep", return_value=None):
                with self.assertRaisesRegex(ValueError, "length"):
                    download_github_asset(
                        "https://example.com/asset.zip",
                        output,
                        hashlib.sha256(b"1234").hexdigest(),
                        4,
                        chunk_size=4,
                        opener=lambda request, timeout: io.BytesIO(b"12"),
                    )

            self.assertFalse(output.with_suffix(".zip.part").exists())
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
