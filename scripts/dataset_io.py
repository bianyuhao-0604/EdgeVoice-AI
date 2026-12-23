from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from scripts.dataset_utils import make_sample, validate_sample


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def iter_source_records(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        first = ""
        while True:
            char = handle.read(1)
            if not char or not char.isspace():
                first = char
                break
        handle.seek(0)
        if first == "[":
            yield from json.load(handle)
            return
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error


def load_curated(path: str | Path) -> list[dict[str, Any]]:
    samples = []
    for record in read_jsonl(path):
        history = [tuple(turn) for turn in record.get("history", [])]
        sample = make_sample(
            user=record["user"],
            assistant=record["assistant"],
            sample_id=record["id"],
            category=record["category"],
            source="curated",
            license="MIT",
            group_id=record.get("group_id", record["id"]),
            history=history,
        )
        validate_sample(sample)
        samples.append(sample)
    return samples


def validate_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    required = {"train", "validation", "test"}
    if set(splits) != required:
        raise ValueError("Splits must be train, validation, and test")
    groups = {
        name: {sample["metadata"]["group_id"] for sample in samples}
        for name, samples in splits.items()
    }
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    for left, right in pairs:
        if groups[left] & groups[right]:
            raise ValueError(f"Group leakage detected between {left} and {right}")
    for samples in splits.values():
        for sample in samples:
            validate_sample(sample)
