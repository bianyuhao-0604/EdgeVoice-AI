import unittest

from backend.factory import LazyQwen, create_qwen_backend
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


if __name__ == "__main__":
    unittest.main()
