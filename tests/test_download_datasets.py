import tempfile
import unittest
from pathlib import Path

from scripts.download_datasets import download_belle, validate_source_size


class DownloadDatasetsTests(unittest.TestCase):
    def test_validate_source_size_rejects_truncated_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "source.json"
            path.write_bytes(b"123")

            with self.assertRaisesRegex(ValueError, "size"):
                validate_source_size(path, expected_size=10)

    def test_download_belle_uses_dataset_repository_and_endpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            calls = []

            def downloader(**kwargs):
                calls.append(kwargs)
                path = root / kwargs["filename"]
                path.write_bytes(b"12345")
                return str(path)

            result = download_belle(root, endpoint="https://hf-mirror.com", downloader=downloader, expected_size=5)

            self.assertTrue(result.exists())
            self.assertEqual(calls[0]["repo_id"], "BelleGroup/train_1M_CN")
            self.assertEqual(calls[0]["repo_type"], "dataset")
            self.assertEqual(calls[0]["endpoint"], "https://hf-mirror.com")


if __name__ == "__main__":
    unittest.main()
