from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Callable

from inference.conversation import ConversationManager
from inference.streaming import GenerationMetrics, GenerationResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLAMA_CLI = PROJECT_ROOT / ".tools" / "llama-bin" / "llama-b13642" / "llama-cli"
DEFAULT_GGUF_MODEL = PROJECT_ROOT / "models" / "gguf" / "edgevoice-qwen3-1.7b-q4_k_m.gguf"


def build_conversation_prompt(conversation: ConversationManager) -> str:
    parts = []
    for message in conversation.messages_for_generation():
        parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n\n\n</think>\n\n")
    return "".join(parts)


def parse_llama_perf(stderr: str) -> dict[str, float | int | None]:
    prompt_match = re.search(
        r"^\s*(?:llama_perf_context_print:|[^\n]*slot print_timing:)[^\n]*?"
        r"\bprompt eval time\s*=\s*"
        r"[0-9]+(?:\.[0-9]+)?\s*ms\s*/\s*(\d+)\s+tokens\b",
        stderr,
        re.MULTILINE,
    )
    eval_match = re.search(
        r"^\s*(?:llama_perf_context_print:|[^\n]*slot print_timing:)[^\n]*?"
        r"(?<!prompt )\beval time\s*=\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*(\d+)\s+(?:runs|tokens)\b[^\n]*",
        stderr,
        re.MULTILINE,
    )

    generated_tokens = int(eval_match.group(2)) if eval_match else None
    tokens_per_second = None
    if eval_match:
        speed_match = re.search(
            r"([0-9]+(?:\.[0-9]+)?)\s+tokens per second",
            eval_match.group(0),
        )
        if speed_match:
            tokens_per_second = float(speed_match.group(1))
        else:
            eval_milliseconds = float(eval_match.group(1))
            if eval_milliseconds > 0:
                tokens_per_second = generated_tokens / (eval_milliseconds / 1000.0)
    if tokens_per_second is None:
        summary_match = re.search(
            r"\bGeneration:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\b",
            stderr,
        )
        if summary_match:
            tokens_per_second = float(summary_match.group(1))

    return {
        "prompt_tokens": int(prompt_match.group(1)) if prompt_match else None,
        "generated_tokens": generated_tokens,
        "tokens_per_second": tokens_per_second,
    }


class LlamaCppQwen:
    def __init__(
        self,
        executable: str | Path = DEFAULT_LLAMA_CLI,
        model_path: str | Path = DEFAULT_GGUF_MODEL,
        threads: int = 4,
        gpu_layers: int = 99,
        max_new_tokens: int = 128,
        timeout_seconds: float = 600.0,
        process_factory: Callable[..., Any] | None = None,
    ):
        self.executable = Path(executable)
        self.model_path = Path(model_path)
        self.threads = threads
        self.gpu_layers = gpu_layers
        self.max_new_tokens = max_new_tokens
        self.timeout_seconds = timeout_seconds
        self.process_factory = process_factory or subprocess.Popen

    def generate(
        self,
        conversation: ConversationManager,
        interrupt_event: Any | None = None,
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        if not self.executable.is_file():
            raise FileNotFoundError(f"llama-cli not found: {self.executable}")
        prompt = build_conversation_prompt(conversation)
        with tempfile.TemporaryDirectory(prefix="edgevoice-llama-") as temp_dir:
            answer_path = Path(temp_dir) / "answer.txt"
            command = [
                str(self.executable),
                "-m", str(self.model_path),
                "-sys", "你是简洁的中文AI助手。",
                "-p", prompt,
                "--single-turn",
                "--reasoning", "off",
                "-n", str(max_new_tokens or self.max_new_tokens),
                "-c", "2048",
                "-ngl", str(self.gpu_layers),
                "-t", str(self.threads),
                "--seed", "42",
                "--temp", "0.7",
                "--top-p", "0.8",
                "--top-k", "20",
                "--min-p", "0",
                "--log-verbosity", "3",
                "--no-display-prompt",
                "--simple-io",
                "--output", str(answer_path),
            ]
            environment = dict(os.environ)
            if os.name == "posix":
                library_paths = [
                    str(PROJECT_ROOT / ".tools" / "sysroot" / "usr" / "lib" / "x86_64-linux-gnu"),
                    str(self.executable.absolute().parent),
                ]
                if environment.get("LD_LIBRARY_PATH"):
                    library_paths.append(environment["LD_LIBRARY_PATH"])
                environment["LD_LIBRARY_PATH"] = ":".join(library_paths)
            process = self.process_factory(
                command,
                cwd=PROJECT_ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            started_at = time.perf_counter()
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if interrupt_event is not None and interrupt_event.is_set():
                        process.terminate()
                        process.wait(timeout=5)
                        raise RuntimeError("Generation interrupted")
                    if time.perf_counter() - started_at >= self.timeout_seconds:
                        process.kill()
                        process.wait(timeout=5)
                        raise TimeoutError("llama-cli generation timed out")
            if process.returncode != 0:
                raise RuntimeError(f"llama-cli failed with exit code {process.returncode}: {stderr[-1000:]}")
            generation_seconds = time.perf_counter() - started_at
            answer = answer_path.read_text(encoding="utf-8").split("Assistant:\n", 1)[-1].strip()
        performance = parse_llama_perf(f"{stdout}\n{stderr}")
        return GenerationResult(
            text=answer,
            metrics=GenerationMetrics(
                prompt_tokens=performance["prompt_tokens"],
                generated_tokens=performance["generated_tokens"],
                load_time_seconds=None,
                time_to_first_token_seconds=None,
                generation_seconds=round(generation_seconds, 6),
                tokens_per_second=performance["tokens_per_second"],
                peak_gpu_memory_bytes=None,
            ),
        )
