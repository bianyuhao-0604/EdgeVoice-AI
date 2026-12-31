from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

from inference.conversation import ConversationManager
from inference import llama_cpp_model
from inference.llama_cpp_model import LlamaCppQwen, build_conversation_prompt


LLAMA_PERF_SAMPLE = """\
llama_perf_context_print: prompt eval time = 100.00 ms / 10 tokens (10.00 ms per token, 100.00 tokens per second)
llama_perf_context_print: eval time = 2000.00 ms / 41 runs (48.78 ms per token, 20.50 tokens per second)
"""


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

    def test_parse_llama_perf_reads_token_counts_and_speed(self):
        metrics = llama_cpp_model.parse_llama_perf(LLAMA_PERF_SAMPLE)

        self.assertEqual(
            metrics,
            {
                "prompt_tokens": 10,
                "generated_tokens": 41,
                "tokens_per_second": 20.5,
            },
        )

    def test_parse_llama_perf_returns_none_without_stats(self):
        metrics = llama_cpp_model.parse_llama_perf("")

        self.assertEqual(
            metrics,
            {
                "prompt_tokens": None,
                "generated_tokens": None,
                "tokens_per_second": None,
            },
        )

    def test_parse_llama_perf_calculates_speed_when_log_omits_it(self):
        stderr = (
            "llama_perf_context_print: eval time = 2000.00 ms / 41 runs "
            "(48.78 ms per token)\n"
        )

        metrics = llama_cpp_model.parse_llama_perf(stderr)

        self.assertEqual(metrics["generated_tokens"], 41)
        self.assertAlmostEqual(metrics["tokens_per_second"], 20.5)

    def test_parse_llama_perf_prefers_logged_speed(self):
        stderr = (
            "llama_perf_context_print: eval time = 1000.00 ms / 10 runs "
            "(100.00 ms per token, 99.00 tokens per second)\n"
        )

        metrics = llama_cpp_model.parse_llama_perf(stderr)

        self.assertEqual(metrics["tokens_per_second"], 99.0)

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
        self.assertIsNone(result.metrics.prompt_tokens)
        self.assertIsNone(result.metrics.generated_tokens)
        self.assertIsNone(result.metrics.load_time_seconds)
        self.assertIsNone(result.metrics.tokens_per_second)
        self.assertIsNone(result.metrics.peak_gpu_memory_bytes)

    def test_generate_reports_metrics_from_llama_perf(self):
        qwen = LlamaCppQwen(
            self.executable,
            self.model,
            process_factory=lambda command, **kwargs: FakeProcess(
                command,
                stderr=LLAMA_PERF_SAMPLE,
            ),
        )

        result = qwen.generate(self.conversation)

        self.assertEqual(result.metrics.prompt_tokens, 10)
        self.assertEqual(result.metrics.generated_tokens, 41)
        self.assertEqual(result.metrics.tokens_per_second, 20.5)
        self.assertIsNone(result.metrics.load_time_seconds)

    def test_generate_command_keeps_perf_logs_and_file_answer(self):
        processes = []

        def process_factory(command, **kwargs):
            process = FakeProcess(command)
            processes.append(process)
            return process

        qwen = LlamaCppQwen(
            self.executable,
            self.model,
            process_factory=process_factory,
        )

        result = qwen.generate(self.conversation)

        command = processes[0].command
        self.assertNotIn("--no-prints", command)
        self.assertIn("--no-display-prompt", command)
        self.assertIn("--simple-io", command)
        self.assertIn("--output", command)
        self.assertEqual(result.text, "中文回答")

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
