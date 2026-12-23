import tempfile
import unittest
from pathlib import Path

from scripts.download_qwen import download_model, validate_model_directory


class DownloadQwenTests(unittest.TestCase):
    def test_validate_model_directory_accepts_single_safetensors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
                (root / name).write_text("{}", encoding="utf-8")

            self.assertEqual(validate_model_directory(root), root)

    def test_validate_model_directory_rejects_missing_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
                (root / name).write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "safetensors"):
                validate_model_directory(root)

    def test_download_model_uses_explicit_endpoint_and_validates_result(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            calls = []

            def snapshotter(**kwargs):
                calls.append(kwargs)
                for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
                    (root / name).write_text("{}", encoding="utf-8")
                return str(root)

            result = download_model(
                model_id="Qwen/Qwen3-1.7B",
                output_dir=root,
                endpoint="https://hf-mirror.com",
                snapshotter=snapshotter,
            )

            self.assertEqual(result, root)
            self.assertEqual(calls[0]["endpoint"], "https://hf-mirror.com")
            self.assertEqual(calls[0]["repo_id"], "Qwen/Qwen3-1.7B")
            self.assertTrue(calls[0]["local_dir"].endswith(str(root)))


if __name__ == "__main__":
    unittest.main()
