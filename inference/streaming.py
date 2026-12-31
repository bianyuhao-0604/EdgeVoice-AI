from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class GenerationMetrics:
    prompt_tokens: int | None
    generated_tokens: int | None
    load_time_seconds: float | None
    time_to_first_token_seconds: float | None
    generation_seconds: float
    tokens_per_second: float | None
    peak_gpu_memory_bytes: int | None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    metrics: GenerationMetrics


def calculate_metrics(
    prompt_tokens: int,
    generated_tokens: int,
    started_at: float,
    first_token_at: float | None,
    finished_at: float,
    load_time_seconds: float,
    peak_gpu_memory_bytes: int | None,
) -> GenerationMetrics:
    generation_seconds = max(0.0, finished_at - started_at)
    ttft = None if first_token_at is None else max(0.0, first_token_at - started_at)
    tokens_per_second = generated_tokens / generation_seconds if generation_seconds > 0 else 0.0
    return GenerationMetrics(
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        load_time_seconds=round(load_time_seconds, 6),
        time_to_first_token_seconds=None if ttft is None else round(ttft, 6),
        generation_seconds=round(generation_seconds, 6),
        tokens_per_second=round(tokens_per_second, 6),
        peak_gpu_memory_bytes=peak_gpu_memory_bytes,
    )


def build_generation_kwargs(
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_token_id: int | None,
) -> dict[str, Any]:
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": eos_token_id,
    }
    if temperature > 0:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    return kwargs


def generate_streaming(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    load_time_seconds: float,
    on_chunk: Callable[[str], None] | None = None,
    interrupt_event: Any | None = None,
) -> GenerationResult:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    class InterruptCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return bool(interrupt_event and interrupt_event.is_set())

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in encoded.items()}
    prompt_tokens = int(inputs["input_ids"].shape[1])
    generation_kwargs = build_generation_kwargs(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
    )
    if interrupt_event is not None:
        generation_kwargs["stopping_criteria"] = StoppingCriteriaList([InterruptCriteria()])

    output: list[Any] = []
    errors: list[BaseException] = []

    def generate() -> None:
        try:
            with torch.inference_mode():
                result = model.generate(**inputs, streamer=streamer, **generation_kwargs)
            output.append(result)
        except BaseException as error:
            errors.append(error)
            streamer.end()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started_at = time.perf_counter()
    first_token_at: float | None = None
    chunks: list[str] = []
    worker = threading.Thread(target=generate, name="qwen-generation", daemon=False)
    worker.start()
    for chunk in streamer:
        if not chunk:
            continue
        if first_token_at is None:
            first_token_at = time.perf_counter()
        chunks.append(chunk)
        if on_chunk is not None:
            on_chunk(chunk)
    worker.join()
    finished_at = time.perf_counter()
    if errors:
        raise RuntimeError(f"Generation failed: {errors[0]}") from errors[0]

    generated_tokens = 0
    if output:
        generated_tokens = int(output[0][0].shape[0]) - prompt_tokens
    peak_memory = torch.cuda.max_memory_allocated() if device == "cuda" else None
    metrics = calculate_metrics(
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        started_at=started_at,
        first_token_at=first_token_at,
        finished_at=finished_at,
        load_time_seconds=load_time_seconds,
        peak_gpu_memory_bytes=peak_memory,
    )
    return GenerationResult(text="".join(chunks), metrics=metrics)
