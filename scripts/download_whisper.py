from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
from typing import Any, Callable
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "whisper"
DEFAULT_ENDPOINT = "https://huggingface.co"


@dataclass(frozen=True)
class Asset:
    filename: str
    repo_id: str
    sha256: str


TINY = Asset(
    "ggml-tiny.bin",
    "ggerganov/whisper.cpp",
    "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
)
BASE = Asset(
    "ggml-base.bin",
    "ggerganov/whisper.cpp",
    "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
)
SMALL = Asset(
    "ggml-small.bin",
    "ggerganov/whisper.cpp",
    "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
)
SILERO_VAD = Asset(
    "ggml-silero-v6.2.0.bin",
    "ggml-org/whisper-vad",
    "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
)
MODEL_ASSETS = {"tiny": TINY, "base": BASE, "small": SMALL}


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_asset(
    asset: Asset,
    output_dir: str | Path,
    opener: Callable[..., Any] | None = None,
    endpoint: str | None = None,
) -> Path:
    destination_dir = Path(output_dir).absolute()
    destination_dir.mkdir(parents=True, exist_ok=True)
    output_path = destination_dir / asset.filename
    if output_path.is_file() and file_digest(output_path) == asset.sha256:
        return output_path

    if opener is None:
        opener = urllib.request.urlopen
    base_url = (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
    url = f"{base_url}/{asset.repo_id}/resolve/main/{asset.filename}"
    partial_path = output_path.with_suffix(output_path.suffix + ".part")
    try:
        with opener(url, timeout=120) as response, partial_path.open("wb") as output:
            shutil.copyfileobj(response, output, length=4 * 1024 * 1024)
        if file_digest(partial_path) != asset.sha256:
            raise ValueError(f"SHA-256 mismatch for {asset.filename}")
        partial_path.replace(output_path)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Download multilingual Whisper GGML and Silero VAD assets")
    parser.add_argument("--model", action="append", choices=sorted(MODEL_ASSETS))
    parser.add_argument("--vad", action="store_true", help="Download Silero VAD v6.2.0")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT"))
    args = parser.parse_args()

    model_names = args.model or ([] if args.vad else ["small"])
    for name in model_names:
        path = download_asset(MODEL_ASSETS[name], args.output_dir, endpoint=args.endpoint)
        print(f"Model ready: {path}")
    if args.vad:
        path = download_asset(SILERO_VAD, args.output_dir, endpoint=args.endpoint)
        print(f"VAD ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
