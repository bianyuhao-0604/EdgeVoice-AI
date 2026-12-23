from __future__ import annotations

import hashlib
from pathlib import Path
import struct
from typing import Any


def validate_gguf_file(path: str | Path) -> dict[str, Any]:
    model = Path(path)
    with model.open("rb") as handle:
        header = handle.read(8)
    if len(header) < 8 or header[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic in {model}")
    version = struct.unpack("<I", header[4:8])[0]
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version} in {model}")
    return {"path": str(model), "version": version, "size_bytes": model.stat().st_size}


def gguf_file_info(path: str | Path) -> dict[str, Any]:
    model = Path(path)
    info = validate_gguf_file(model)
    digest = hashlib.sha256()
    with model.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    info["sha256"] = digest.hexdigest()
    return info


def build_nonthinking_prompt(system: str, user: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n\n\n</think>\n\n"
    )


def size_reduction_percent(original_bytes: int, quantized_bytes: int) -> float:
    if original_bytes <= 0:
        raise ValueError("Original model size must be positive")
    return round(100 * (original_bytes - quantized_bytes) / original_bytes, 6)
