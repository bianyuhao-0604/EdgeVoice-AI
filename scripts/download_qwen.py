from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "qwen" / "Qwen3-1.7B"
REQUIRED_FILES = ("config.json", "tokenizer_config.json", "tokenizer.json")


def validate_model_directory(path: str | Path) -> Path:
    model_dir = Path(path).absolute()
    missing = [name for name in REQUIRED_FILES if not (model_dir / name).is_file()]
    has_weights = (model_dir / "model.safetensors").is_file() or (
        model_dir / "model.safetensors.index.json"
    ).is_file()
    if not has_weights:
        missing.append("model.safetensors or model.safetensors.index.json")
    if missing:
        raise FileNotFoundError(f"Incomplete model directory {model_dir}: missing {', '.join(missing)}")
    return model_dir


def download_model(
    model_id: str = DEFAULT_MODEL_ID,
    output_dir: str | Path = DEFAULT_MODEL_DIR,
    endpoint: str | None = None,
    cache_dir: str | Path | None = None,
    snapshotter: Callable[..., Any] | None = None,
) -> Path:
    output_path = Path(output_dir).absolute()
    output_path.mkdir(parents=True, exist_ok=True)
    if snapshotter is None:
        from huggingface_hub import snapshot_download

        snapshotter = snapshot_download

    kwargs: dict[str, Any] = {
        "repo_id": model_id,
        "local_dir": str(output_path),
        "max_workers": 4,
        "etag_timeout": 30,
        "allow_patterns": ["*.json", "*.txt", "*.jinja", "*.model", "*.safetensors", "README*", "LICENSE*"],
    }
    if endpoint:
        kwargs["endpoint"] = endpoint
    if cache_dir:
        kwargs["cache_dir"] = str(Path(cache_dir).resolve())
    snapshotter(**kwargs)
    return validate_model_directory(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Qwen3-1.7B for local inference")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT"))
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "models" / "cache")
    args = parser.parse_args()
    path = download_model(args.model_id, args.output, args.endpoint, args.cache_dir)
    print(f"Model ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
