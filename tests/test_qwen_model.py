import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from inference.qwen_model import QwenConfig, QwenModel, build_load_attempts, select_runtime


class FakeCuda:
    def __init__(self, available=True, bf16=True):
        self.available = available
        self.bf16 = bf16

    def is_available(self):
        return self.available

    def is_bf16_supported(self):
        return self.bf16


class QwenModelTests(unittest.TestCase):
    def test_auto_runtime_prefers_bf16_on_supported_cuda(self):
        torch = SimpleNamespace(
            cuda=FakeCuda(),
            bfloat16="bfloat16",
            float16="float16",
            float32="float32",
        )

        runtime = select_runtime("auto", "auto", torch_module=torch)

        self.assertEqual(runtime.device, "cuda")
        self.assertEqual(runtime.dtype_name, "bf16")

    def test_cpu_auto_runtime_uses_float32(self):
        torch = SimpleNamespace(
            cuda=FakeCuda(available=False),
            bfloat16="bfloat16",
            float16="float16",
            float32="float32",
        )

        runtime = select_runtime("auto", "auto", torch_module=torch)

        self.assertEqual(runtime.device, "cpu")
        self.assertEqual(runtime.dtype_name, "fp32")

    def test_fp16_is_rejected_on_cpu(self):
        torch = SimpleNamespace(
            cuda=FakeCuda(available=False),
            bfloat16="bfloat16",
            float16="float16",
            float32="float32",
        )

        with self.assertRaisesRegex(ValueError, "CUDA"):
            select_runtime("cpu", "fp16", torch_module=torch)

    def test_load_attempts_have_one_bounded_quantized_fallback(self):
        runtime = SimpleNamespace(device="cuda", dtype_name="fp16", dtype="float16")

        attempts = build_load_attempts(runtime, quantization_available=True)

        self.assertEqual([attempt.precision for attempt in attempts], ["fp16", "4bit"])

    def test_load_attempts_do_not_offer_unavailable_quantization(self):
        runtime = SimpleNamespace(device="cuda", dtype_name="fp16", dtype="float16")

        attempts = build_load_attempts(runtime, quantization_available=False)

        self.assertEqual(len(attempts), 1)

    def test_model_load_uses_local_files_and_eval_mode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
                (model_dir / name).write_text("{}", encoding="utf-8")
            calls = []

            class Model:
                device = "cuda:0"
                evaluating = False

                def eval(self):
                    self.evaluating = True
                    return self

            class Cuda(FakeCuda):
                def get_device_properties(self, index):
                    return SimpleNamespace(total_memory=8 * 1024**3)

                def get_device_name(self, index):
                    return "Fake GPU"

                def empty_cache(self):
                    return None

            torch = SimpleNamespace(
                cuda=Cuda(),
                bfloat16="bfloat16",
                float16="float16",
                float32="float32",
            )
            model = Model()

            def model_loader(**kwargs):
                calls.append(kwargs)
                return model

            tokenizer = object()
            qwen = QwenModel(
                QwenConfig(model_path=model_dir, dtype="fp16"),
                torch_module=torch,
                model_loader=model_loader,
                tokenizer_loader=lambda **kwargs: tokenizer,
                quantization_available=False,
            )

            info = qwen.load()

            self.assertTrue(calls[0]["local_files_only"])
            self.assertEqual(calls[0]["dtype"], "float16")
            self.assertNotIn("torch_dtype", calls[0])
            self.assertTrue(model.evaluating)
            self.assertEqual(info["device"], "cuda")
            self.assertGreaterEqual(info["load_time_seconds"], 0.0)

    def test_model_load_failure_is_bounded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
                (model_dir / name).write_text("{}", encoding="utf-8")
            calls = []

            class Cuda(FakeCuda):
                def get_device_properties(self, index):
                    return SimpleNamespace(total_memory=8 * 1024**3)

                def empty_cache(self):
                    return None

            torch = SimpleNamespace(cuda=Cuda(), bfloat16="bf16", float16="fp16", float32="fp32")

            def model_loader(**kwargs):
                calls.append(kwargs)
                raise RuntimeError("CUDA out of memory")

            qwen = QwenModel(
                QwenConfig(model_path=model_dir, dtype="fp16"),
                torch_module=torch,
                model_loader=model_loader,
                tokenizer_loader=lambda **kwargs: object(),
                quantization_available=False,
            )

            with self.assertRaisesRegex(RuntimeError, "1 attempt"):
                qwen.load()
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
