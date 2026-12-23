import tempfile
import unittest
from pathlib import Path

from training.merge_adapter import validate_adapter_directory, validate_merged_directory


class MergeAdapterTests(unittest.TestCase):
    def test_adapter_directory_requires_config_and_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "adapter_config.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "adapter_model"):
                validate_adapter_directory(root)

            (root / "adapter_model.safetensors").write_bytes(b"weights")
            self.assertEqual(validate_adapter_directory(root), root)

    def test_merged_directory_requires_full_model_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
                (root / name).write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "safetensors"):
                validate_merged_directory(root)

            (root / "model.safetensors").write_bytes(b"weights")
            self.assertEqual(validate_merged_directory(root), root)


if __name__ == "__main__":
    unittest.main()
