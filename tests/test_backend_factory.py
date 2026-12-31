import os
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.factory import LazyQwen, create_qwen_backend, create_whisper_config
from inference.llama_cpp_model import LlamaCppQwen


class BackendFactoryTests(unittest.TestCase):
    def test_gguf_backend_is_selected(self):
        backend = create_qwen_backend("gguf")

        self.assertIsInstance(backend, LlamaCppQwen)

    def test_hf_backend_is_default(self):
        backend = create_qwen_backend("hf")

        self.assertIsInstance(backend, LazyQwen)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "backend"):
            create_qwen_backend("unknown")

    def test_whisper_environment_selects_executable_and_gpu(self):
        with patch.dict(
            os.environ,
            {
                "EDGEVOICE_WHISPER_CLI": "/opt/edgevoice/whisper-cli",
                "EDGEVOICE_WHISPER_GPU": "true",
            },
        ):
            config = create_whisper_config()

        self.assertEqual(config.executable, Path("/opt/edgevoice/whisper-cli"))
        self.assertTrue(config.use_gpu)

    def test_whisper_gpu_defaults_to_cpu(self):
        with patch.dict(os.environ, {}, clear=True):
            config = create_whisper_config()

        self.assertFalse(config.use_gpu)


if __name__ == "__main__":
    unittest.main()
