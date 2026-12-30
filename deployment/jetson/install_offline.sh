#!/usr/bin/env bash
set -Eeuo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TARGET="${EDGEVOICE_HOME:-$HOME/EdgeVoice-AI}"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This offline installer is intended for Jetson ARM64." >&2
    exit 1
fi
for tool in cmake gcc tar; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Required build tool is missing: $tool" >&2
        echo "Install build-essential and cmake before running this installer." >&2
        exit 1
    fi
done

mkdir -p "$TARGET"
cp -a "$BUNDLE_ROOT/EdgeVoice-AI/." "$TARGET/"
mkdir -p "$TARGET/models" "$TARGET/.tools"
cp -a "$BUNDLE_ROOT/models/." "$TARGET/models/"
mkdir -p "$TARGET/.tools/llama.cpp" "$TARGET/.tools/whisper.cpp"
cp -a "$BUNDLE_ROOT/vendor/llama.cpp/." "$TARGET/.tools/llama.cpp/"
cp -a "$BUNDLE_ROOT/vendor/whisper.cpp/." "$TARGET/.tools/whisper.cpp/"

mkdir -p "$TARGET/.tools/bin" "$TARGET/.python" "$TARGET/.cache/uv"
tar -xzf "$BUNDLE_ROOT/vendor/uv-aarch64-unknown-linux-gnu.tar.gz" -C "$TARGET/.tools/bin"
tar -xzf "$BUNDLE_ROOT/vendor/cpython-3.11.12-aarch64.tar.gz" -C "$TARGET/.python"
PYTHON_BIN="$(find "$TARGET/.python" -type f -path '*/bin/python3.11' -print -quit)"
if [[ -z "$PYTHON_BIN" ]]; then
    echo "Bundled CPython 3.11 was not found after extraction." >&2
    exit 1
fi

export UV_CACHE_DIR="$TARGET/.cache/uv"
"$TARGET/.tools/bin/uv" venv --python "$PYTHON_BIN" "$TARGET/.venv"
"$TARGET/.tools/bin/uv" pip install --python "$TARGET/.venv/bin/python" \
    --no-index --find-links "$BUNDLE_ROOT/vendor/wheels" \
    -r "$TARGET/requirements/backend.txt"

cd "$TARGET"
bash deployment/jetson/build_llama_cpp.sh
bash deployment/jetson/build_whisper_cpp.sh

echo "Offline installation complete: $TARGET"
echo "Next: cd $TARGET && source deployment/jetson/env.sh && bash deployment/jetson/run_offline.sh"
