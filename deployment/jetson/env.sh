#!/usr/bin/env bash

export EDGEVOICE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EDGEVOICE_QWEN_BACKEND="gguf"
export EDGEVOICE_LLAMA_CLI="$EDGEVOICE_ROOT/.tools/llama.cpp/build-jetson/bin/llama-cli"
export EDGEVOICE_GGUF_MODEL="$EDGEVOICE_ROOT/models/gguf/edgevoice-qwen3-1.7b-q4_k_m.gguf"
export PATH="$EDGEVOICE_ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$EDGEVOICE_ROOT/.tools/llama.cpp/build-jetson/bin:$EDGEVOICE_ROOT/.tools/llama.cpp/build-jetson/lib:$EDGEVOICE_ROOT/.tools/whisper.cpp/build-jetson/bin:$EDGEVOICE_ROOT/.tools/whisper.cpp/build-jetson/lib:${LD_LIBRARY_PATH:-}"
