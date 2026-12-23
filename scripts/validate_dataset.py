from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset_io import read_jsonl, validate_splits
from scripts.dataset_utils import content_key


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate EdgeVoice-AI dataset files")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent
    output_dir = root / config["paths"]["output_dir"]
    splits = {
        name: read_jsonl(output_dir / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    validate_splits(splits)
    total = sum(len(samples) for samples in splits.values())
    minimum = int(config["validation"]["min_total_samples"])
    maximum = int(config["validation"]["max_total_samples"])
    if not minimum <= total <= maximum:
        raise ValueError(f"Dataset size {total} is outside {minimum}..{maximum}")
    if any(not samples for samples in splits.values()):
        raise ValueError("Every split must contain samples")

    all_samples = [sample for samples in splits.values() for sample in samples]
    categories = {sample["metadata"]["category"] for sample in all_samples}
    missing_categories = set(config["validation"]["required_categories"]) - categories
    if missing_categories:
        raise ValueError(f"Missing categories: {sorted(missing_categories)}")
    content_counts = Counter(content_key(sample) for sample in all_samples)
    duplicate_contents = sum(count - 1 for count in content_counts.values() if count > 1)
    if duplicate_contents:
        raise ValueError(f"Found {duplicate_contents} duplicate contents across splits")

    statistics_path = root / config["paths"]["statistics"]
    statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
    if statistics["total_samples"] != total:
        raise ValueError("Statistics total does not match dataset files")
    for name, samples in splits.items():
        if statistics["splits"][name]["samples"] != len(samples):
            raise ValueError(f"Statistics count mismatch for {name}")
    if any(statistics["group_overlap"].values()):
        raise ValueError("Statistics report group leakage")

    print(json.dumps({
        "status": "passed",
        "total_samples": total,
        "splits": {name: len(samples) for name, samples in splits.items()},
        "categories": dict(sorted(Counter(sample["metadata"]["category"] for sample in all_samples).items())),
        "duplicate_contents": duplicate_contents,
        "group_leakage": 0,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
