#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv-wsl/bin/python}"
MERGED_MODEL="${MERGED_MODEL:-$ROOT/models/merged}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/models/gguf}"
F16_FILE="$OUTPUT_DIR/edgevoice-qwen3-1.7b-f16.gguf"
Q4_FILE="$OUTPUT_DIR/edgevoice-qwen3-1.7b-q4_k_m.gguf"
LLAMA_BIN="${LLAMA_BIN:-$ROOT/.tools/llama-bin/llama-b13642}"
export LD_LIBRARY_PATH="$ROOT/.tools/sysroot/usr/lib/x86_64-linux-gnu:$LLAMA_BIN:${LD_LIBRARY_PATH:-}"

mkdir -p "$OUTPUT_DIR"
"$PYTHON" "$ROOT/.tools/llama.cpp/convert_hf_to_gguf.py" \
    "$MERGED_MODEL" \
    --outfile "$F16_FILE" \
    --outtype f16 \
    --use-temp-file
"$LLAMA_BIN/llama-quantize" "$F16_FILE" "$Q4_FILE" Q4_K_M
"$PYTHON" - "$F16_FILE" "$Q4_FILE" <<'PY'
import sys
from scripts.gguf_utils import gguf_file_info
for path in sys.argv[1:]:
    print(gguf_file_info(path))
PY
