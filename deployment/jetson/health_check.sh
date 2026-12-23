#!/usr/bin/env bash
set -uo pipefail

status=0

section() {
    printf '\n== %s ==\n' "$1"
}

section "System"
uname -a
architecture="$(uname -m)"
if [[ "$architecture" != "aarch64" ]]; then
    printf 'Expected aarch64 on Jetson, found %s\n' "$architecture"
    status=1
fi

section "JetPack / L4T"
if [[ -r /etc/nv_tegra_release ]]; then
    while IFS= read -r line; do
        printf '%s\n' "$line"
    done < /etc/nv_tegra_release
else
    echo "/etc/nv_tegra_release is unavailable"
    status=1
fi

section "CUDA"
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
else
    echo "nvcc was not found on PATH"
    status=1
fi

section "TensorRT"
if command -v dpkg-query >/dev/null 2>&1; then
    dpkg-query -W tensorrt tensorrt-libs libnvinfer10 libnvinfer-dev 2>/dev/null || status=1
else
    echo "dpkg-query is unavailable"
    status=1
fi

section "Python"
python3 --version || status=1
python3 -m pip --version || status=1

section "Memory and disk"
free -h || status=1
df -h "$HOME" || status=1

section "USB audio capture"
if command -v arecord >/dev/null 2>&1; then
    arecord -l || status=1
else
    echo "arecord is unavailable; ALSA utilities require separate validation"
    status=1
fi

section "Audio playback"
if command -v aplay >/dev/null 2>&1; then
    aplay -l || status=1
else
    echo "aplay is unavailable; ALSA utilities require separate validation"
    status=1
fi

section "USB devices"
if command -v lsusb >/dev/null 2>&1; then
    lsusb || status=1
else
    echo "lsusb is unavailable"
fi

printf '\nJetson health check exit status: %s\n' "$status"
exit "$status"
