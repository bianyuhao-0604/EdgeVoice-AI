from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.conversation import ConversationManager
from inference.qwen_model import QwenConfig, QwenModel

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "qwen" / "Qwen3-1.7B"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "qwen_base_benchmark.json"

CASES = (
    {
        "id": "chinese_basic",
        "prompt": "用三句话介绍什么是人工智能。",
        "max_new_tokens": 128,
    },
    {
        "id": "ai_knowledge",
        "prompt": "什么是机器学习中的过拟合？请给出定义和两种缓解方法。",
        "max_new_tokens": 192,
    },
    {
        "id": "long_generation",
        "prompt": "请面向初学者介绍卷积神经网络，说明卷积、特征提取和常见应用，组织成三个小节。",
        "max_new_tokens": 384,
    },
)

MULTI_TURN_PROMPTS = (
    ("请简要介绍YOLO目标检测算法。", 160),
    ("它通常如何预测目标的位置？请承接上一个回答，用两句话说明。", 128),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the original local Qwen3-1.7B model")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    args = parser.parse_args()

    import torch

    config = QwenConfig(model_path=args.model_path, dtype=args.dtype, max_context_length=2048)
    model = QwenModel(config)
    load_info = model.load()
    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": "Qwen/Qwen3-1.7B",
        "status": "running",
        "load_info": load_info,
        "runtime": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "max_context_length": config.max_context_length,
            "temperature": config.temperature,
            "top_p": config.top_p,
        },
        "cases": [],
        "multi_turn": [],
    }

    def save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        for case in CASES:
            print(f"Running {case['id']}...", flush=True)
            conversation = ConversationManager()
            conversation.add_user(case["prompt"])
            result = model.generate(conversation, max_new_tokens=case["max_new_tokens"])
            conversation.add_assistant(result.text)
            report["cases"].append({**case, "text": result.text, "metrics": asdict(result.metrics)})
            save()
            print(result.text, flush=True)
            print(json.dumps(asdict(result.metrics), ensure_ascii=False), flush=True)

        conversation = ConversationManager()
        for index, (prompt, max_new_tokens) in enumerate(MULTI_TURN_PROMPTS, start=1):
            print(f"Running multi_turn_{index}...", flush=True)
            conversation.add_user(prompt)
            result = model.generate(conversation, max_new_tokens=max_new_tokens)
            conversation.add_assistant(result.text)
            report["multi_turn"].append(
                {
                    "turn": index,
                    "prompt": prompt,
                    "text": result.text,
                    "metrics": asdict(result.metrics),
                    "history_messages": len(conversation.messages_for_generation()),
                }
            )
            save()
            print(result.text, flush=True)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise
    save()
    print(f"Benchmark report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
