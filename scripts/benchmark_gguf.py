from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gguf_utils import gguf_file_info, size_reduction_percent

PROMPTS = (
    "请用两句话说明什么是过拟合。",
    "用一句话说明RGB和BGR的区别。",
    "请简要介绍YOLO目标检测算法。",
)


def parse_timings(text: str) -> dict[str, float]:
    match = re.search(r"Prompt:\s*([0-9.]+) t/s\s*\|\s*Generation:\s*([0-9.]+) t/s", text)
    if not match:
        return {}
    return {"prompt_tokens_per_second": float(match.group(1)), "generation_tokens_per_second": float(match.group(2))}


def parse_perplexity(text: str) -> dict[str, float]:
    match = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", text)
    if not match:
        raise ValueError("Could not parse final perplexity")
    return {"ppl": float(match.group(1)), "ppl_uncertainty": float(match.group(2))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark F16 and Q4_K_M GGUF models")
    parser.add_argument("--llama-dir", type=Path, default=PROJECT_ROOT / ".tools" / "llama-bin" / "llama-b13642")
    parser.add_argument("--f16", type=Path, default=PROJECT_ROOT / "models" / "gguf" / "edgevoice-qwen3-1.7b-f16.gguf")
    parser.add_argument("--q4", type=Path, default=PROJECT_ROOT / "models" / "gguf" / "edgevoice-qwen3-1.7b-q4_k_m.gguf")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "evaluation" / "gguf_quantization_results.json")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skip-perplexity", action="store_true")
    args = parser.parse_args()

    env = dict(os.environ)
    library_paths = [
        str(PROJECT_ROOT / ".tools" / "sysroot" / "usr" / "lib" / "x86_64-linux-gnu"),
        str(args.llama_dir.resolve()),
    ]
    env["LD_LIBRARY_PATH"] = ":".join(library_paths + [env.get("LD_LIBRARY_PATH", "")])
    log_dir = PROJECT_ROOT / "logs" / "gguf"
    log_dir.mkdir(parents=True, exist_ok=True)
    models = {"f16": args.f16.resolve(), "q4_k_m": args.q4.resolve()}
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "llama_cpp": {"tag": "b13642", "commit": "b580dc116e822c85138c7dfcfc396ec60645cb23", "backend": "CPU", "threads": args.threads},
        "files": {name: gguf_file_info(path) for name, path in models.items()},
        "generation": [],
        "benchmark": {},
        "perplexity": {},
    }
    report["size_reduction_percent"] = size_reduction_percent(
        report["files"]["f16"]["size_bytes"],
        report["files"]["q4_k_m"]["size_bytes"],
    )

    def save() -> None:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def run(command: list[str], log_name: str) -> tuple[str, float]:
        started = time.perf_counter()
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        elapsed = time.perf_counter() - started
        output = result.stdout + "\n" + result.stderr
        (log_dir / log_name).write_text(output, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"Command failed ({log_name}): {output[-2000:]}")
        return output, elapsed

    save()
    try:
        for model_name, model_path in models.items():
            for index, prompt in enumerate(PROMPTS):
                answer_path = log_dir / f"{model_name}-answer-{index}.txt"
                command = [
                    str(args.llama_dir / "llama-cli"),
                    "-m", str(model_path),
                    "-sys", "你是简洁的中文AI助手。",
                    "-p", prompt,
                    "--single-turn",
                    "--reasoning", "off",
                    "-n", "128",
                    "-c", "2048",
                    "-ngl", "0",
                    "-t", str(args.threads),
                    "--seed", "42",
                    "--temp", "0.7",
                    "--top-p", "0.8",
                    "--top-k", "20",
                    "--min-p", "0",
                    "--no-display-prompt",
                    "--simple-io",
                    "--output", str(answer_path),
                ]
                output, elapsed = run(command, f"{model_name}-generation-{index}.log")
                answer = answer_path.read_text(encoding="utf-8").split("Assistant:\n", 1)[-1].strip()
                report["generation"].append({
                    "model": model_name,
                    "prompt": prompt,
                    "text": answer,
                    "wall_seconds": round(elapsed, 6),
                    **parse_timings(output),
                })
                save()

            output, elapsed = run(
                [
                    str(args.llama_dir / "llama-bench"),
                    "-m", str(model_path),
                    "-p", "64",
                    "-n", "64",
                    "-t", str(args.threads),
                    "-ngl", "0",
                ],
                f"{model_name}-bench.log",
            )
            report["benchmark"][model_name] = {"raw": output, "wall_seconds": round(elapsed, 6)}
            save()

            if not args.skip_perplexity:
                output, elapsed = run(
                    [
                        str(args.llama_dir / "llama-perplexity"),
                        "-m", str(model_path),
                        "-f", str(PROJECT_ROOT / "evaluation" / "gguf_perplexity_text.txt"),
                        "-c", "512",
                        "-b", "512",
                        "-t", str(args.threads),
                        "-ngl", "0",
                        "--no-warmup",
                    ],
                    f"{model_name}-perplexity.log",
                )
                report["perplexity"][model_name] = {
                    **parse_perplexity(output),
                    "wall_seconds": round(elapsed, 6),
                    "text_characters": len((PROJECT_ROOT / "evaluation" / "gguf_perplexity_text.txt").read_text(encoding="utf-8")),
                    "source_samples": 163,
                }
                save()

        if not args.skip_perplexity:
            f16_ppl = report["perplexity"]["f16"]["ppl"]
            q4_ppl = report["perplexity"]["q4_k_m"]["ppl"]
            report["perplexity_increase_percent"] = round(100 * (q4_ppl - f16_ppl) / f16_ppl, 6)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise
    save()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
