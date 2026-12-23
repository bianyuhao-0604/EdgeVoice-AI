from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset_io import read_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a stratified external-sample audit document")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "evaluation" / "dataset_audit_samples.md")
    parser.add_argument("--per-category", type=int, default=5)
    args = parser.parse_args()

    lines = ["# 外部样本分层审读", ""]
    count = 0
    for split in ("train", "validation", "test"):
        records = [
            record
            for record in read_jsonl(args.dataset_dir / f"{split}.jsonl")
            if record["metadata"]["source"] == "belle"
        ]
        categories = sorted({record["metadata"]["category"] for record in records})
        for category in categories:
            candidates = sorted(
                (record for record in records if record["metadata"]["category"] == category),
                key=lambda record: hashlib.sha256(
                    f"audit-v3:{split}:{record['metadata']['sample_id']}".encode("utf-8")
                ).hexdigest(),
            )[: args.per_category]
            for record in candidates:
                count += 1
                lines.extend(
                    [
                        f"## {count}. {split} / {category} / {record['metadata']['sample_id']}",
                        "",
                        f"**user**：{record['messages'][-2]['content']}",
                        "",
                        f"**assistant**：{record['messages'][-1]['content']}",
                        "",
                    ]
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(line.rstrip() for line in "\n".join(lines).splitlines()).rstrip() + "\n"
    args.output.write_text(content, encoding="utf-8")
    print(f"External audit samples: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
