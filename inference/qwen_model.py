from __future__ import annotations

import gc
import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from inference.streaming import GenerationResult, generate_streaming
from scripts.download_qwen import validate_model_directory


@dataclass(frozen=True)
class RuntimeSelection:
    device: str
    dtype: Any
    dtype_name: str


@dataclass(frozen=True)
class LoadAttempt:
    precision: str
    dtype: Any
    load_in_4bit: bool = False


def select_runtime(
    device_preference: str = "auto",
    dtype_preference: str = "auto",
    torch_module: Any | None = None,
) -> RuntimeSelection:
    if torch_module is None:
        import torch

        torch_module = torch

    cuda_available = bool(torch_module.cuda.is_available())
    if device_preference == "auto":
        device = "cuda" if cuda_available else "cpu"
    else:
        device = device_preference
    if device == "cuda" and not cuda_available:
        raise ValueError("CUDA was requested but is unavailable")
    if device not in {"cuda", "cpu"}:
        raise ValueError("device must be auto, cuda, or cpu")
    if dtype_preference == "auto":
        if device == "cuda":
            dtype_name = "bf16" if torch_module.cuda.is_bf16_supported() else "fp16"
        else:
            dtype_name = "fp32"
    else:
        dtype_name = dtype_preference
    if device == "cpu" and dtype_name == "fp16":
        raise ValueError("FP16 inference requires CUDA; use fp32 on CPU")
    dtypes = {
        "bf16": torch_module.bfloat16,
        "fp16": torch_module.float16,
        "fp32": torch_module.float32,
    }
    if dtype_name not in dtypes:
        raise ValueError("dtype must be auto, bf16, fp16, or fp32")
    return RuntimeSelection(device=device, dtype=dtypes[dtype_name], dtype_name=dtype_name)


def build_load_attempts(
    runtime: RuntimeSelection,
    quantization_available: bool,
) -> list[LoadAttempt]:
    attempts = [LoadAttempt(precision=runtime.dtype_name, dtype=runtime.dtype)]
    if runtime.device == "cuda" and quantization_available:
        attempts.append(LoadAttempt(precision="4bit", dtype=runtime.dtype, load_in_4bit=True))
    return attempts


@dataclass(frozen=True)
class QwenConfig:
    model_path: Path
    device: str = "auto"
    dtype: str = "auto"
    max_context_length: int = 2048
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.8
    gpu_memory_fraction: float = 0.85


class QwenModel:
    def __init__(
        self,
        config: QwenConfig,
        torch_module: Any | None = None,
        model_loader: Callable[..., Any] | None = None,
        tokenizer_loader: Callable[..., Any] | None = None,
        quantization_available: bool | None = None,
    ):
        self.config = config
        self.torch = torch_module
        self._model_loader = model_loader
        self._tokenizer_loader = tokenizer_loader
        self._quantization_available = quantization_available
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.runtime: RuntimeSelection | None = None
        self.load_info: dict[str, Any] = {}

    def load(self) -> dict[str, Any]:
        started_at = time.perf_counter()
        model_path = validate_model_directory(self.config.model_path)
        if self.torch is None:
            import torch

            self.torch = torch
        runtime = select_runtime(self.config.device, self.config.dtype, self.torch)

        if self._tokenizer_loader is None:
            from transformers import AutoTokenizer

            tokenizer_loader = lambda **kwargs: AutoTokenizer.from_pretrained(str(model_path), **kwargs)
        else:
            tokenizer_loader = self._tokenizer_loader
        tokenizer = tokenizer_loader(local_files_only=True)

        if self._model_loader is None:
            from transformers import AutoModelForCausalLM

            model_loader = lambda **kwargs: AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
        else:
            model_loader = self._model_loader
        quantization_available = (
            importlib.util.find_spec("bitsandbytes") is not None
            if self._quantization_available is None
            else self._quantization_available
        )
        attempts = build_load_attempts(runtime, quantization_available)
        errors: list[str] = []

        for attempt in attempts:
            kwargs: dict[str, Any] = {
                "local_files_only": True,
                "low_cpu_mem_usage": True,
                "dtype": attempt.dtype,
            }
            if runtime.device == "cuda":
                total_memory = self.torch.cuda.get_device_properties(0).total_memory
                kwargs["device_map"] = "auto"
                kwargs["max_memory"] = {
                    0: int(total_memory * self.config.gpu_memory_fraction),
                    "cpu": "12GiB",
                }
            if attempt.load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=attempt.dtype,
                )
            try:
                model = model_loader(**kwargs)
                self.model = model.eval()
                self.tokenizer = tokenizer
                self.runtime = runtime
                self.load_info = {
                    "model_path": str(model_path),
                    "device": runtime.device,
                    "requested_dtype": runtime.dtype_name,
                    "loaded_precision": attempt.precision,
                    "load_time_seconds": round(time.perf_counter() - started_at, 6),
                    "gpu_name": self.torch.cuda.get_device_name(0) if runtime.device == "cuda" else None,
                }
                return dict(self.load_info)
            except Exception as error:
                errors.append(f"{attempt.precision}: {error}")
                self.model = None
                gc.collect()
                if runtime.device == "cuda":
                    self.torch.cuda.empty_cache()

        raise RuntimeError(
            f"Model loading failed after {len(attempts)} attempt(s): " + " | ".join(errors)
        )

    def generate(
        self,
        conversation: Any,
        on_chunk: Callable[[str], None] | None = None,
        interrupt_event: Any | None = None,
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        if self.model is None or self.tokenizer is None or self.runtime is None:
            raise RuntimeError("Model must be loaded before generation")
        prompt = conversation.render_prompt(
            self.tokenizer,
            max_context_tokens=self.config.max_context_length,
            max_new_tokens=max_new_tokens or self.config.max_new_tokens,
        )
        return generate_streaming(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt.text,
            device=self.runtime.device,
            max_new_tokens=max_new_tokens or self.config.max_new_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            load_time_seconds=float(self.load_info["load_time_seconds"]),
            on_chunk=on_chunk,
            interrupt_event=interrupt_event,
        )
