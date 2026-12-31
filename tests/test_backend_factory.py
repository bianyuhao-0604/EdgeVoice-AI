import os
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.factory import LazyQwen, create_qwen_backend, create_tts_engine, create_whisper_config
from inference.llama_cpp_model import LlamaCppQwen
from voice.tts import CachedTTS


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

    def test_tts_engine_defaults_to_two_threads(self):
        model_dir = Path("/opt/edgevoice/tts")
        with patch.dict(os.environ, {}, clear=True):
            engine = create_tts_engine(model_dir)

        self.assertIsInstance(engine, CachedTTS)
        self.assertEqual(engine.config.model_dir, model_dir)
        self.assertEqual(engine.config.num_threads, 2)

    def test_tts_engine_reads_thread_environment(self):
        with patch.dict(os.environ, {"EDGEVOICE_TTS_THREADS": "8"}, clear=True):
            engine = create_tts_engine(Path("/opt/edgevoice/tts"))

        self.assertEqual(engine.config.num_threads, 8)

    def test_tts_engine_rejects_invalid_thread_environment(self):
        for value in ("abc", "1.5", "", "0", "-1"):
            with self.subTest(value=value):
                with patch.dict(os.environ, {"EDGEVOICE_TTS_THREADS": value}, clear=True):
                    with self.assertRaisesRegex(ValueError, "EDGEVOICE_TTS_THREADS"):
                        create_tts_engine(Path("/opt/edgevoice/tts"))


if __name__ == "__main__":
    unittest.main()
