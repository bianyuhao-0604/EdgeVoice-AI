from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset_io import read_jsonl


def character_ngram_f1(reference: str, prediction: str, n: int = 2) -> float:
    def grams(text: str) -> Counter:
        compact = "".join(text.split())
        if len(compact) < n:
            return Counter(compact)
        return Counter(compact[index : index + n] for index in range(len(compact) - n + 1))

    reference_grams = grams(reference)
    prediction_grams = grams(prediction)
    overlap = sum((reference_grams & prediction_grams).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(prediction_grams.values())
    recall = overlap / sum(reference_grams.values())
    return round(2 * precision * recall / (precision + recall), 6)


def weighted_loss(losses: list[tuple[float, int]]) -> float:
    total_tokens = sum(tokens for _, tokens in losses)
    if not total_tokens:
        raise ValueError("No supervised tokens were evaluated")
    return round(sum(loss * tokens for loss, tokens in losses) / total_tokens, 8)


def select_generation_samples(
    samples: list[dict[str, Any]],
    per_external_category: int = 3,
) -> list[dict[str, Any]]:
    curated = [sample for sample in samples if sample["metadata"]["source"] == "curated"]
    external: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        if sample["metadata"]["source"] != "curated":
            external[sample["metadata"]["category"]].append(sample)
    selected = list(curated)
    for category, category_samples in sorted(external.items()):
        ordered = sorted(
            category_samples,
            key=lambda sample: hashlib.sha256(
                f"generation-eval:{sample['metadata']['sample_id']}".encode("utf-8")
            ).hexdigest(),
        )
        selected.extend(ordered[:per_external_category])
    return sorted(selected, key=lambda sample: sample["metadata"]["sample_id"])


def evaluate_loss(model: Any, dataset: Any, collator: Any) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collator)
    losses = []
    started = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to("cuda") for key, value in batch.items()}
            supervised_tokens = int((batch["labels"] != -100).sum().item())
            output = model(**batch)
            losses.append((float(output.loss.item()), supervised_tokens))
    return {
        "loss": weighted_loss(losses),
        "samples": len(losses),
        "supervised_tokens": sum(tokens for _, tokens in losses),
        "seconds": round(time.perf_counter() - started, 6),
    }


def generate_answers(
    model: Any,
    tokenizer: Any,
    samples: list[dict[str, Any]],
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    import torch
    from transformers import set_seed

    results = []
    for index, sample in enumerate(samples):
        set_seed(2026 + index)
        messages = sample["messages"][:-1]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - started
        generated_tokens = int(output.shape[1] - inputs.input_ids.shape[1])
        text = tokenizer.decode(
            output[0][inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        )
        results.append(
            {
                "text": text,
                "generated_tokens": generated_tokens,
                "seconds": round(elapsed, 6),
                "tokens_per_second": round(generated_tokens / elapsed, 6) if elapsed else 0.0,
                "response_characters": len(text),
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            }
        )
    return results


def summary(results: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "mean_response_characters": round(sum(item["response_characters"] for item in results) / len(results), 2),
        "mean_tokens_per_second": round(sum(item["tokens_per_second"] for item in results) / len(results), 4),
        "total_generated_tokens": sum(item["generated_tokens"] for item in results),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare original and QLoRA Qwen models")
    parser.add_argument("--base-model", type=Path, default=PROJECT_ROOT / "models" / "qwen" / "Qwen3-1.7B")
    parser.add_argument("--adapter", type=Path, default=PROJECT_ROOT / "models" / "qlora" / "best_adapter")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "evaluation" / "model_comparison.json")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from training.dataset_loader import AssistantCollator, load_encoded_dataset
    from training.merge_adapter import validate_adapter_directory

    base_path = args.base_model.resolve()
    adapter_path = validate_adapter_directory(args.adapter)
    tokenizer = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
    validation_dataset, _ = load_encoded_dataset(PROJECT_ROOT / "datasets" / "validation.jsonl", tokenizer, 1024)
    test_dataset, _ = load_encoded_dataset(PROJECT_ROOT / "datasets" / "test.jsonl", tokenizer, 1024)
    test_samples = read_jsonl(PROJECT_ROOT / "datasets" / "test.jsonl")
    generation_samples = select_generation_samples(test_samples)
    collator = AssistantCollator(tokenizer.pad_token_id)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    base.config.use_cache = True
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "conditions": {
            "base_weights": "4bit_nf4",
            "compute_dtype": "bf16",
            "max_length": 1024,
            "max_new_tokens": args.max_new_tokens,
            "temperature": 0.7,
            "top_p": 0.8,
            "generation_cases": len(generation_samples),
        },
        "original": {},
        "qlora": {},
        "cases": [],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        report["original"]["validation_loss"] = evaluate_loss(base, validation_dataset, collator)
        report["original"]["test_loss"] = evaluate_loss(base, test_dataset, collator)
        original_generation = generate_answers(base, tokenizer, generation_samples, args.max_new_tokens)
        report["original"]["generation_summary"] = summary(original_generation)
        tuned = PeftModel.from_pretrained(base, str(adapter_path), local_files_only=True)
        tuned.config.use_cache = True
        report["qlora"]["validation_loss"] = evaluate_loss(tuned, validation_dataset, collator)
        report["qlora"]["test_loss"] = evaluate_loss(tuned, test_dataset, collator)
        tuned_generation = generate_answers(tuned, tokenizer, generation_samples, args.max_new_tokens)
        report["qlora"]["generation_summary"] = summary(tuned_generation)
        for index, sample in enumerate(generation_samples):
            reference = sample["messages"][-1]["content"]
            report["cases"].append(
                {
                    "sample_id": sample["metadata"]["sample_id"],
                    "category": sample["metadata"]["category"],
                    "messages": sample["messages"][:-1],
                    "reference": reference,
                    "original": original_generation[index],
                    "qlora": tuned_generation[index],
                    "character_bigram_f1": {
                        "original": character_ngram_f1(reference, original_generation[index]["text"]),
                        "qlora": character_ngram_f1(reference, tuned_generation[index]["text"]),
                    },
                }
            )
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "original": report["original"], "qlora": report["qlora"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
