#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="b5907"
COMMIT="5eaee0cc9024eb9e9a99469199920c8b7f5cb9ec"
BUILD_DIR="${BUILD_DIR:-$ROOT/.tools/whisper.cpp/build-jetson}"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This script is intended for Jetson ARM64." >&2
    exit 1
fi
if [[ ! -d "$ROOT/.tools/whisper.cpp/.git" ]]; then
    git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/whisper.cpp.git "$ROOT/.tools/whisper.cpp"
fi
if [[ "$(git -C "$ROOT/.tools/whisper.cpp" rev-parse HEAD)" != "$COMMIT" ]]; then
    echo "Unexpected whisper.cpp commit; expected $COMMIT" >&2
    exit 1
fi

cmake -S "$ROOT/.tools/whisper.cpp" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON
cmake --build "$BUILD_DIR" --parallel "$(nproc)"
"$BUILD_DIR/bin/whisper-cli" --version
