from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "raw"
BELLE_REPO = "BelleGroup/train_1M_CN"
BELLE_FILENAME = "Belle_open_source_1M.json"
BELLE_SIZE = 457_667_956


def validate_source_size(path: str | Path, expected_size: int = BELLE_SIZE) -> Path:
    source = Path(path)
    actual_size = source.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"Source file size mismatch: expected {expected_size}, found {actual_size}")
    return source


def download_belle(
    output_dir: str | Path = DEFAULT_OUTPUT,
    endpoint: str | None = None,
    downloader: Callable[..., Any] | None = None,
    expected_size: int = BELLE_SIZE,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if downloader is None:
        from huggingface_hub import hf_hub_download

        downloader = hf_hub_download
    kwargs: dict[str, Any] = {
        "repo_id": BELLE_REPO,
        "filename": BELLE_FILENAME,
        "repo_type": "dataset",
        "local_dir": str(output),
    }
    if endpoint:
        kwargs["endpoint"] = endpoint
    path = downloader(**kwargs)
    return validate_source_size(path, expected_size)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the BELLE source dataset")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = parser.parse_args()
    path = download_belle(args.output_dir, args.endpoint)
    print(f"Dataset ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
