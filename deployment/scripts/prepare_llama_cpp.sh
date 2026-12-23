#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="b13642"
COMMIT="b580dc116e822c85138c7dfcfc396ec60645cb23"
ARCHIVE="llama-b13642-bin-ubuntu-x64.tar.gz"
EXPECTED_SHA256="2facaca94bc20f10f734bfdc1d27b031cb1f9b1f7d07b996392d109edcd4e36a"
DOWNLOAD_PREFIX="${LLAMA_DOWNLOAD_PREFIX:-https://ghproxy.net/https://github.com}"

mkdir -p "$ROOT/.tools/downloads" "$ROOT/.tools/llama-bin"
if [[ ! -d "$ROOT/.tools/llama.cpp/.git" ]]; then
    git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$ROOT/.tools/llama.cpp"
fi
actual_commit="$(git -C "$ROOT/.tools/llama.cpp" rev-parse HEAD)"
if [[ "$actual_commit" != "$COMMIT" ]]; then
    echo "Unexpected llama.cpp commit: $actual_commit" >&2
    exit 1
fi

archive_path="$ROOT/.tools/downloads/$ARCHIVE"
if [[ ! -f "$archive_path" ]] || ! echo "$EXPECTED_SHA256  $archive_path" | sha256sum --check >/dev/null 2>&1; then
    curl --fail --location --retry 3 --output "$archive_path" \
        "$DOWNLOAD_PREFIX/ggml-org/llama.cpp/releases/download/$TAG/$ARCHIVE"
fi
echo "$EXPECTED_SHA256  $archive_path" | sha256sum --check
tar -xzf "$archive_path" -C "$ROOT/.tools/llama-bin"

if [[ ! -f "$ROOT/.tools/sysroot/usr/lib/x86_64-linux-gnu/libgomp.so.1" ]]; then
    mkdir -p "$ROOT/.tools/sysroot" "$ROOT/.tools/downloads/libgomp"
    (cd "$ROOT/.tools/downloads/libgomp" && apt-get download libgomp1)
    dpkg-deb -x "$ROOT"/.tools/downloads/libgomp/libgomp1_*.deb "$ROOT/.tools/sysroot"
fi

echo "llama.cpp $TAG ready in $ROOT/.tools/llama-bin/llama-b13642"
