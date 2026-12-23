from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_github_asset import download_github_asset

MODEL_NAME = "vits-melo-tts-zh_en"
ARCHIVE_NAME = f"{MODEL_NAME}.tar.bz2"
ARCHIVE_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{ARCHIVE_NAME}"
ARCHIVE_SIZE = 167218472
ARCHIVE_SHA256 = "826530766943389dad1512371db97997f51676922039268178105d79b5db8217"
REQUIRED_FILES = ("model.onnx", "lexicon.txt", "tokens.txt")


def validate_model_dir(path: str | Path) -> Path:
    model_dir = Path(path).absolute()
    missing = [name for name in REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete TTS model directory {model_dir}: missing {', '.join(missing)}")
    return model_dir


def extract_archive(archive: Path, output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / MODEL_NAME
    if destination.exists():
        return validate_model_dir(destination)

    with tarfile.open(archive, "r:bz2") as source:
        members = source.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isreg() or member.isdir()):
                raise ValueError(f"Archive contains unsafe member: {member.name}")
        with tempfile.TemporaryDirectory(prefix=".tts-extract-", dir=output_root) as temp_dir:
            source.extractall(temp_dir, members=members)
            extracted = Path(temp_dir) / MODEL_NAME
            validate_model_dir(extracted)
            shutil.move(str(extracted), str(destination))
    return validate_model_dir(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and validate the Melo Chinese-English TTS model")
    parser.add_argument("--archive", type=Path, default=PROJECT_ROOT / ".tools" / "downloads" / ARCHIVE_NAME)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "models" / "tts")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        download_github_asset(
            ARCHIVE_URL,
            args.archive,
            ARCHIVE_SHA256,
            ARCHIVE_SIZE,
        )
    model_dir = extract_archive(args.archive, args.output_root)
    print(f"TTS model ready: {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
