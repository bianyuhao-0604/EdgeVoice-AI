#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTPUT="$ROOT/logs/jetson-offline"
STAGE="$OUTPUT/staging"
ARCHIVE="$OUTPUT/EdgeVoice-AI-offline.tar.gz"
PART_SIZE="${PART_SIZE:-2500M}"
REQUIRED_SOURCES=(
    "deployment/jetson/install_offline.sh"
    "voice/realtime_vad.py"
    "voice/realtime_conversation.py"
    "voice/realtime_chat.py"
    "voice/audio.py"
    "voice/assistant.py"
    "inference/conversation.py"
    "backend/factory.py"
    "deployment/jetson/env.sh"
)

for source in "${REQUIRED_SOURCES[@]}"; do
    if ! git -C "$ROOT" cat-file -e "HEAD:$source" 2>/dev/null; then
        echo "Required runtime source is not committed in HEAD: $source" >&2
        exit 1
    fi
    if ! git -C "$ROOT" diff --quiet HEAD -- "$source"; then
        echo "Runtime source differs from HEAD; commit it before packaging: $source" >&2
        exit 1
    fi
done

rm -rf "$STAGE"
mkdir -p "$STAGE/EdgeVoice-AI" "$STAGE/models/gguf" "$STAGE/models/whisper" "$STAGE/models/tts" "$STAGE/models/vad" "$STAGE/vendor"

git -C "$ROOT" archive --format=tar HEAD | tar -x -C "$STAGE/EdgeVoice-AI"
git -C "$ROOT/.tools/llama.cpp" archive --format=tar HEAD | tar -x -C "$STAGE/vendor" --transform='s,^,llama.cpp/,'
git -C "$ROOT/.tools/whisper.cpp" archive --format=tar HEAD | tar -x -C "$STAGE/vendor" --transform='s,^,whisper.cpp/,'

cp "$ROOT/models/gguf/edgevoice-qwen3-1.7b-q4_k_m.gguf" "$STAGE/models/gguf/"
cp "$ROOT/models/whisper/ggml-small.bin" "$STAGE/models/whisper/"
cp "$ROOT/models/whisper/ggml-silero-v6.2.0.bin" "$STAGE/models/whisper/"
cp "$ROOT/models/vad/silero_vad.onnx" "$STAGE/models/vad/"
cp -a "$ROOT/models/tts/vits-melo-tts-zh_en" "$STAGE/models/tts/"
cp -a "$OUTPUT/vendor/." "$STAGE/vendor/"

mkdir -p "$OUTPUT"
(cd "$STAGE" && find EdgeVoice-AI models vendor -type f -print0 | sort -z | xargs -0 sha256sum) > "$OUTPUT/SHA256SUMS"
tar -czf "$ARCHIVE" -C "$STAGE" EdgeVoice-AI models vendor
sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"

archive_bytes="$(wc -c < "$ARCHIVE")"
if (( archive_bytes > 2500000000 )); then
    split -b "$PART_SIZE" -d -a 2 "$ARCHIVE" "$ARCHIVE.part-"
    sha256sum "$ARCHIVE".part-* > "$ARCHIVE.parts.sha256"
    echo "Created split archive: $ARCHIVE.part-*"
else
    echo "Created single archive: $ARCHIVE"
fi
echo "Archive bytes: $archive_bytes"
