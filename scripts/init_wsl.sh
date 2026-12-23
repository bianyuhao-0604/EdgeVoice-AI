#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

UV_VERSION="0.6.14"
UV_DIR="$ROOT/.tools"
UV_BIN="$UV_DIR/bin/uv"
PYTHON_DIR="$ROOT/.python"
VENV="$ROOT/.venv-wsl"
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://mirror.nju.edu.cn/pytorch/whl/cu126}"

if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "This WSL bootstrap supports x86_64 only; use the Jetson scripts on ARM64." >&2
    exit 1
fi

mkdir -p "$UV_DIR/bin" "$UV_DIR/downloads" "$PYTHON_DIR" "$ROOT/logs"
if [[ ! -x "$UV_BIN" ]]; then
    python3 - "$UV_VERSION" "$UV_DIR" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request
import zipfile

version = sys.argv[1]
tools_dir = Path(sys.argv[2])
wheel_name = f"uv-{version}-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
metadata_url = f"https://pypi.org/pypi/uv/{version}/json"
for attempt in range(1, 4):
    try:
        with urllib.request.urlopen(metadata_url, timeout=120) as response:
            release = json.load(response)
        break
    except Exception:
        if attempt == 3:
            raise
        time.sleep(2)
wheel = next((item for item in release["urls"] if item["filename"] == wheel_name), None)
if wheel is None:
    raise RuntimeError(f"Official uv wheel not found: {wheel_name}")

wheel_path = tools_dir / "downloads" / wheel_name
partial_path = wheel_path.with_suffix(".part")
if not wheel_path.exists() or hashlib.sha256(wheel_path.read_bytes()).hexdigest() != wheel["digests"]["sha256"]:
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(wheel["url"], timeout=120) as response, partial_path.open("wb") as output:
                shutil.copyfileobj(response, output)
            if hashlib.sha256(partial_path.read_bytes()).hexdigest() != wheel["digests"]["sha256"]:
                raise RuntimeError("uv wheel SHA-256 mismatch")
            partial_path.replace(wheel_path)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)

target = tools_dir / "bin" / "uv"
script_path = f"uv-{version}.data/scripts/uv"
with zipfile.ZipFile(wheel_path) as archive, archive.open(script_path) as source, target.open("wb") as output:
    shutil.copyfileobj(source, output)
target.chmod(0o755)
PY
fi

export UV_PYTHON_INSTALL_DIR="$PYTHON_DIR"
export UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR:-https://registry.npmmirror.com/-/binary/python-build-standalone}"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
"$UV_BIN" python install 3.11
if [[ ! -x "$VENV/bin/python" ]]; then
    "$UV_BIN" venv --python 3.11 "$VENV"
fi

"$UV_BIN" pip install --python "$VENV/bin/python" -r "$ROOT/requirements/base.txt"
"$UV_BIN" pip install --python "$VENV/bin/python" "torch==$TORCH_VERSION" --index-url "$PYTORCH_INDEX_URL"

"$VENV/bin/python" -m pytest -q
"$VENV/bin/python" "$ROOT/scripts/check_environment.py" \
    --require-cuda \
    --cuda-test \
    --output "$ROOT/logs/environment-wsl.json"

echo "EdgeVoice-AI WSL environment is ready: $VENV"
