from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_training_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for section in ("model", "data", "lora", "training", "output", "recovery"):
        if section not in config:
            raise ValueError(f"Missing training config section: {section}")
    training = config["training"]
    for key in ("batch_size", "gradient_accumulation_steps", "max_length", "eval_steps", "save_steps"):
        if int(training[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if float(training["learning_rate"]) <= 0:
        raise ValueError("learning_rate must be positive")
    if int(config["lora"]["rank"]) <= 0 or int(config["lora"]["alpha"]) <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    return config


def training_attempt_configs(config: dict[str, Any]) -> list[dict[str, Any]]:
    attempts = [copy.deepcopy(config)]
    if config.get("recovery", {}).get("enabled", False):
        recovered = copy.deepcopy(config)
        recovered["training"]["max_length"] = int(config["recovery"]["reduced_max_length"])
        recovered["training"]["gradient_checkpointing"] = True
        recovered["recovery"]["recovered"] = True
        attempts.append(recovered)
    return attempts
