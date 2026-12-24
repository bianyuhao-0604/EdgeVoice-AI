#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/deployment/jetson/env.sh"
cd "$ROOT"
.venv/bin/python -m uvicorn backend.app:app \
    --host "${EDGEVOICE_HOST:-127.0.0.1}" \
    --port "${EDGEVOICE_PORT:-8765}"
