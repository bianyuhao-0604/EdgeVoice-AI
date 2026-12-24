from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

from inference.conversation import ConversationManager
from inference.llama_cpp_model import LlamaCppQwen, build_conversation_prompt


class FakeProcess:
    def __init__(self, command, answer="中文回答", returncode=0, stderr=""):
        self.command = command
        self.answer = answer
        self.returncode = returncode
        self.stderr = stderr
        self.terminated = False

    def communicate(self, timeout=None):
        output_path = Path(self.command[self.command.index("--output") + 1])
        output_path.write_text(self.answer, encoding="utf-8")
        return "log", self.stderr

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return self.returncode


class InterruptProcess(FakeProcess):
    def communicate(self, timeout=None):
        raise subprocess.TimeoutExpired(self.command, timeout)

    def terminate(self):
        self.terminated = True
        self.returncode = -15


class LlamaCppQwenTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.executable = root / "llama-cli"
        self.model = root / "model.gguf"
        self.executable.write_bytes(b"cli")
        self.model.write_bytes(b"gguf")
        self.conversation = ConversationManager("系统")
        self.conversation.add_exchange("旧问题", "旧回答")
        self.conversation.add_user("当前问题")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_prompt_preserves_history_and_nonthinking_format(self):
        prompt = build_conversation_prompt(self.conversation)

        self.assertIn("系统", prompt)
        self.assertIn("旧问题", prompt)
        self.assertIn("旧回答", prompt)
        self.assertIn("当前问题", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n\n\n\n</think>\n\n"))

    def test_generate_uses_gguf_and_parses_answer(self):
        qwen = LlamaCppQwen(
            self.executable,
            self.model,
            max_new_tokens=96,
            gpu_layers=99,
            process_factory=lambda command, **kwargs: FakeProcess(command),
        )

        result = qwen.generate(self.conversation)

        self.assertEqual(result.text, "中文回答")
        self.assertGreaterEqual(result.metrics.generation_seconds, 0.0)
        command = result.metrics
        self.assertIsNone(command.peak_gpu_memory_bytes)

    def test_missing_model_is_rejected(self):
        self.model.unlink()
        qwen = LlamaCppQwen(self.executable, self.model)

        with self.assertRaisesRegex(FileNotFoundError, "GGUF"):
            qwen.generate(self.conversation)

    def test_process_error_includes_stderr(self):
        qwen = LlamaCppQwen(
            self.executable,
            self.model,
            process_factory=lambda command, **kwargs: FakeProcess(command, returncode=2, stderr="bad gguf"),
        )

        with self.assertRaisesRegex(RuntimeError, "bad gguf"):
            qwen.generate(self.conversation)

    def test_interrupt_terminates_process(self):
        process = InterruptProcess([])
        qwen = LlamaCppQwen(
            self.executable,
            self.model,
            process_factory=lambda command, **kwargs: process,
        )

        event = threading.Event()
        event.set()
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            qwen.generate(self.conversation, interrupt_event=event)
        self.assertTrue(process.terminated)


if __name__ == "__main__":
    unittest.main()
