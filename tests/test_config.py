import tempfile
import unittest
from pathlib import Path

from scripts.check_environment import load_config


class ConfigTests(unittest.TestCase):
    def test_load_config_resolves_paths_from_project_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_dir = root / "configs"
            config_dir.mkdir()
            config_path = config_dir / "environment.yaml"
            config_path.write_text(
                """
project:
  name: EdgeVoice-AI
  root: ..
python:
  required_minor: '3.11'
paths:
  models: models
  logs: logs
  cache: models/cache
huggingface:
  endpoint_env: HF_ENDPOINT
  default_endpoint: https://huggingface.co
  mirror_endpoint: https://hf-mirror.com
runtime:
  device: auto
  dtype: auto
  max_context_length: 2048
  max_new_tokens: 512
  gpu_memory_fraction: 0.85
""".strip(),
                encoding="utf-8",
            )

            config = load_config(config_path)

            self.assertEqual(config["project"]["root"], root.resolve())
            self.assertEqual(config["paths"]["models"], root.resolve() / "models")
            self.assertEqual(config["paths"]["logs"], root.resolve() / "logs")
            self.assertEqual(config["paths"]["cache"], root.resolve() / "models" / "cache")

    def test_load_config_rejects_missing_python_requirement(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "environment.yaml"
            config_path.write_text("project:\n  root: .\npaths: {}\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "python.required_minor"):
                load_config(config_path)


if __name__ == "__main__":
    unittest.main()
