from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def validate_adapter_directory(path: str | Path) -> Path:
    adapter = Path(path).absolute()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).is_file():
            raise FileNotFoundError(f"Missing {name} in {adapter}")
    return adapter


def validate_merged_directory(path: str | Path) -> Path:
    merged = Path(path).absolute()
    for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (merged / name).is_file():
            raise FileNotFoundError(f"Missing {name} in {merged}")
    if not (merged / "model.safetensors").is_file() and not (merged / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"Missing model.safetensors or model.safetensors.index.json in {merged}")
    return merged


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge QLoRA adapter into full Qwen weights")
    parser.add_argument("--base-model", type=Path, default=PROJECT_ROOT / "models" / "qwen" / "Qwen3-1.7B")
    parser.add_argument("--adapter", type=Path, default=PROJECT_ROOT / "models" / "qlora" / "best_adapter")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "merged")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "evaluation" / "merged_model_report.json")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.perf_counter()
    adapter_path = validate_adapter_directory(args.adapter)
    base_path = args.base_model.resolve()
    output_path = args.output.resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    adapted = PeftModel.from_pretrained(base, str(adapter_path), local_files_only=True)
    merged = adapted.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(
        str(output_path),
        safe_serialization=True,
        max_shard_size="4GB",
    )
    tokenizer.save_pretrained(str(output_path))
    validate_merged_directory(output_path)
    files = []
    for path in sorted(output_path.iterdir()):
        if path.is_file():
            files.append({
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            })
    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "base_model": str(base_path),
        "adapter": str(adapter_path),
        "merged_model": str(output_path),
        "dtype": "bf16",
        "merge_seconds": round(time.perf_counter() - started, 6),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "merged_model": str(output_path), "total_bytes": report["total_bytes"], "merge_seconds": report["merge_seconds"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
