from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
from typing import Any, Callable
import urllib.request


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_range(
    url: str,
    start: int,
    end: int,
    opener: Callable[..., Any],
) -> bytes:
    expected_length = end - start + 1
    for attempt in range(1, 5):
        try:
            request = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "EdgeVoice-AI/1.0"},
            )
            with opener(request, timeout=120) as response:
                payload = response.read()
                content_range = getattr(response, "headers", {}).get("Content-Range")
            if content_range and not content_range.startswith(f"bytes {start}-{end}/"):
                raise ValueError(f"Unexpected Content-Range for {start}-{end}: {content_range}")
            if len(payload) != expected_length:
                raise ValueError(
                    f"Range {start}-{end} returned length {len(payload)}, expected {expected_length}"
                )
            return payload
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError("Unreachable range retry state")


def download_github_asset(
    url: str,
    output_path: str | Path,
    sha256: str | None,
    expected_size: int,
    chunk_size: int = 8 * 1024 * 1024,
    workers: int = 4,
    opener: Callable[..., Any] | None = None,
) -> Path:
    if expected_size <= 0 or chunk_size <= 0 or workers <= 0:
        raise ValueError("expected_size, chunk_size and workers must be positive")
    output = Path(output_path).absolute()
    expected_sha256 = sha256.lower() if sha256 else None
    if expected_sha256 and output.is_file() and file_digest(output) == expected_sha256:
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    partial.unlink(missing_ok=True)
    if opener is None:
        opener = urllib.request.urlopen
    ranges = [
        (start, min(start + chunk_size - 1, expected_size - 1))
        for start in range(0, expected_size, chunk_size)
    ]

    try:
        with partial.open("wb") as destination:
            destination.truncate(expected_size)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(download_range, url, start, end, opener): (start, end)
                    for start, end in ranges
                }
                for future in as_completed(futures):
                    start, _ = futures[future]
                    payload = future.result()
                    destination.seek(start)
                    destination.write(payload)
        if expected_sha256 and file_digest(partial) != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {output.name}")
        partial.replace(output)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a GitHub release asset with bounded Range requests")
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    path = download_github_asset(
        args.url,
        args.output,
        args.sha256,
        args.expected_size,
        chunk_size=args.chunk_size,
        workers=args.workers,
    )
    print(f"Asset ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
