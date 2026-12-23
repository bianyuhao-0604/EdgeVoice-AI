#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="b5907"
COMMIT="5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec"
ARCHIVE="whisper-bin-ubuntu-x64.tar.gz"
EXPECTED_SHA256="a6199027fe5b4239c84171d2bca4c0ff44ec86a515494d5a39b237b212d429bd"
EXPECTED_SIZE="10413708"
DOWNLOAD_PREFIX="${WHISPER_DOWNLOAD_PREFIX:-https://github.com}"
TARGET="$ROOT/.tools/whisper-bin/whisper-b5907"

if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "This prebuilt package requires x86_64; use the Jetson build script on ARM64." >&2
    exit 1
fi
mkdir -p "$ROOT/.tools/downloads" "$ROOT/.tools/whisper-bin"
if [[ ! -d "$ROOT/.tools/whisper.cpp/.git" ]]; then
    git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/whisper.cpp.git "$ROOT/.tools/whisper.cpp"
fi
actual_commit="$(git -C "$ROOT/.tools/whisper.cpp" rev-parse HEAD)"
if [[ "$actual_commit" != "$COMMIT" ]]; then
    echo "Unexpected whisper.cpp commit: $actual_commit" >&2
    exit 1
fi

archive_path="$ROOT/.tools/downloads/$ARCHIVE"
python3 "$ROOT/scripts/download_github_asset.py" \
    --url "$DOWNLOAD_PREFIX/ggml-org/whisper.cpp/releases/download/$TAG/$ARCHIVE" \
    --output "$archive_path" \
    --sha256 "$EXPECTED_SHA256" \
    --expected-size "$EXPECTED_SIZE"
echo "$EXPECTED_SHA256  $archive_path" | sha256sum --check
mkdir -p "$TARGET"
tar -xzf "$archive_path" -C "$TARGET" --strip-components=1

echo "whisper.cpp $TAG ready in $TARGET"
