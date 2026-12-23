from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.dataset_io import read_jsonl


def encode_conversation(
    sample: dict[str, Any],
    tokenizer: Any,
    max_length: int,
) -> dict[str, Any]:
    messages = sample["messages"]
    if len(messages) < 3 or messages[-1]["role"] != "assistant":
        raise ValueError("A training sample must end with an assistant response")
    prompt_ids = list(
        tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    answer_ids = list(
        tokenizer.encode(
            messages[-1]["content"] + tokenizer.eos_token + "\n",
            add_special_tokens=False,
        )
    )
    if not answer_ids:
        raise ValueError("The assistant answer has no tokens")
    if len(answer_ids) >= max_length:
        raise ValueError("The assistant answer is too long for max_length")

    truncated = len(prompt_ids) + len(answer_ids) > max_length
    if truncated:
        prompt_ids = prompt_ids[-(max_length - len(answer_ids)) :]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "truncated": truncated,
    }


def pad_encoded_batch(
    batch: list[dict[str, Any]],
    pad_token_id: int,
) -> list[dict[str, Any]]:
    max_length = max(len(item["input_ids"]) for item in batch)
    padded = []
    for item in batch:
        length = len(item["input_ids"])
        padding = max_length - length
        padded.append(
            {
                "input_ids": item["input_ids"] + [pad_token_id] * padding,
                "labels": item["labels"] + [-100] * padding,
                "attention_mask": item["attention_mask"] + [0] * padding,
            }
        )
    return padded


class AssistantCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        clean_features = [
            {key: feature[key] for key in ("input_ids", "labels", "attention_mask")}
            for feature in features
        ]
        padded = pad_encoded_batch(clean_features, self.pad_token_id)
        return {
            key: torch.tensor([feature[key] for feature in padded], dtype=torch.long)
            for key in ("input_ids", "labels", "attention_mask")
        }


def load_encoded_dataset(
    path: str | Path,
    tokenizer: Any,
    max_length: int,
):
    from datasets import Dataset

    records = read_jsonl(path)
    encoded = []
    for record in records:
        item = encode_conversation(record, tokenizer, max_length)
        encoded.append(
            {
                "input_ids": item["input_ids"],
                "labels": item["labels"],
                "attention_mask": item["attention_mask"],
                "truncated": item["truncated"],
            }
        )
    stats = {
        "samples": len(encoded),
        "truncated": sum(item["truncated"] for item in encoded),
        "max_tokens": max((len(item["input_ids"]) for item in encoded), default=0),
        "mean_tokens": round(
            sum(len(item["input_ids"]) for item in encoded) / len(encoded),
            2,
        ) if encoded else 0.0,
    }
    return Dataset.from_list(encoded), stats
