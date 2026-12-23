from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.conversation import ConversationManager
from inference.qwen_model import QwenConfig, QwenModel

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "qwen" / "Qwen3-1.7B"


def print_metrics(result) -> None:
    print("\n" + json.dumps(asdict(result.metrics), ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat locally with Qwen3-1.7B")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--max-context-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--prompt", help="Run one prompt instead of interactive chat")
    parser.add_argument("--session", type=Path, default=PROJECT_ROOT / "logs" / "qwen-session.json")
    args = parser.parse_args()

    model = QwenModel(
        QwenConfig(
            model_path=args.model_path,
            device=args.device,
            dtype=args.dtype,
            max_context_length=args.max_context_length,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    )
    print("Loading local Qwen model...", flush=True)
    print(json.dumps(model.load(), ensure_ascii=False), flush=True)
    conversation = ConversationManager()

    def ask(content: str) -> None:
        conversation.add_user(content)
        print("Qwen: ", end="", flush=True)
        result = model.generate(conversation, on_chunk=lambda chunk: print(chunk, end="", flush=True))
        conversation.add_assistant(result.text)
        print_metrics(result)

    if args.prompt:
        ask(args.prompt)
        return 0

    print("Commands: /clear, /save, /exit")
    while True:
        try:
            content = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not content:
            continue
        if content == "/exit":
            break
        if content == "/clear":
            conversation.clear()
            print("Conversation cleared.")
            continue
        if content == "/save":
            conversation.save(args.session)
            print(f"Session saved: {args.session}")
            continue
        ask(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
