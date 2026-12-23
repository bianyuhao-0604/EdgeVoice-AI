from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset_io import iter_source_records, load_curated, validate_splits, write_jsonl
from scripts.dataset_utils import dataset_statistics, deduplicate_samples, split_samples


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the EdgeVoice-AI Chinese SFT dataset")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths = config["paths"]
    curated_path = config_path.parent.parent / paths["curated"]
    belle_path = config_path.parent.parent / paths["belle"]
    output_dir = config_path.parent.parent / paths["output_dir"]
    statistics_path = config_path.parent.parent / paths["statistics"]
    quotas = {key: int(value) for key, value in config["external_quotas"].items()}
    candidate_multiplier = int(config["candidate_multiplier"])
    seed = str(config["seed"])

    curated = load_curated(curated_path)

    from scripts.dataset_utils import convert_belle

    rng = random.Random(seed)
    reservoirs: dict[str, list[dict[str, Any]]] = {category: [] for category in quotas}
    accepted_counts: Counter = Counter()
    rejected = 0
    source_count = 0
    for index, item in enumerate(iter_source_records(belle_path), start=1):
        source_count = index
        sample = convert_belle(item, index)
        if sample is None:
            rejected += 1
            continue
        category = sample["metadata"]["category"]
        if category not in quotas:
            continue
        accepted_counts[category] += 1
        reservoir = reservoirs[category]
        limit = quotas[category] * candidate_multiplier
        count = accepted_counts[category]
        if len(reservoir) < limit:
            reservoir.append(sample)
        else:
            selected = rng.randrange(count)
            if selected < limit:
                reservoir[selected] = sample

    candidates = curated + [sample for reservoir in reservoirs.values() for sample in reservoir]
    deduplicated, duplicate_stats = deduplicate_samples(
        candidates,
        near_threshold=int(config["near_duplicate_threshold"]),
    )
    curated_ids = {sample["metadata"]["sample_id"] for sample in curated}
    curated_kept = [sample for sample in deduplicated if sample["metadata"]["sample_id"] in curated_ids]
    selected = list(curated_kept)
    for category, quota in quotas.items():
        external = [
            sample
            for sample in deduplicated
            if sample["metadata"]["source"] == "belle" and sample["metadata"]["category"] == category
        ]
        external.sort(
            key=lambda sample: hashlib.sha256(
                f"{seed}:{sample['metadata']['sample_id']}".encode("utf-8")
            ).hexdigest()
        )
        if len(external) < quota:
            raise RuntimeError(f"Not enough {category} samples: need {quota}, found {len(external)}")
        selected.extend(external[:quota])

    blocked_sample_ids = set(config.get("blocked_sample_ids", []))
    selected = [
        sample
        for sample in selected
        if sample["metadata"]["sample_id"] not in blocked_sample_ids
    ]
    final_samples, final_duplicate_stats = deduplicate_samples(selected, near_threshold=3)
    splits = split_samples(
        final_samples,
        validation_fraction=float(config["split"]["validation_fraction"]),
        test_fraction=float(config["split"]["test_fraction"]),
        seed=seed,
    )
    validate_splits(splits)
    output_paths = {}
    for split_name, samples in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        write_jsonl(path, samples)
        output_paths[split_name] = path

    processing = {
        "seed": seed,
        "source_dataset": "BelleGroup/train_1M_CN",
        "source_records": source_count,
        "source_rejected": rejected,
        "accepted_by_category": dict(sorted(accepted_counts.items())),
        "reservoir_candidates": {key: len(value) for key, value in reservoirs.items()},
        "curated_input": len(curated),
        "curated_after_deduplication": len(curated_kept),
        "external_selected": dict(quotas),
        "post_audit_blocked": sorted(blocked_sample_ids),
        **duplicate_stats,
        "final_exact_duplicates": final_duplicate_stats["exact_duplicates"],
        "final_near_duplicates": final_duplicate_stats["near_duplicates"],
    }
    statistics = dataset_statistics(splits, processing)
    statistics["files"] = {
        name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": file_sha256(path)}
        for name, path in output_paths.items()
    }
    statistics["generated_at"] = datetime.now(timezone.utc).isoformat()
    statistics_path.write_text(json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total": statistics["total_samples"], "splits": {k: v["samples"] for k, v in statistics["splits"].items()}, "processing": processing}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
