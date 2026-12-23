#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="b13642"
COMMIT="b580dc116e822c85138c7dfcfc396ec60645cb23"
BUILD_DIR="${BUILD_DIR:-$ROOT/.tools/llama.cpp/build-jetson}"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This script is intended for Jetson ARM64." >&2
    exit 1
fi
if [[ ! -d "$ROOT/.tools/llama.cpp/.git" ]]; then
    git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$ROOT/.tools/llama.cpp"
fi
if [[ "$(git -C "$ROOT/.tools/llama.cpp" rev-parse HEAD)" != "$COMMIT" ]]; then
    echo "Unexpected llama.cpp commit; expected $COMMIT" >&2
    exit 1
fi

cmake -S "$ROOT/.tools/llama.cpp" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON
cmake --build "$BUILD_DIR" --parallel "$(nproc)"
"$BUILD_DIR/bin/llama-cli" --version
