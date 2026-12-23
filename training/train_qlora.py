from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train_config import load_training_config, training_attempt_configs


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def trainable_parameters(model: Any) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable}


def run_training(
    config: dict[str, Any],
    root: Path,
    smoke: bool = False,
    resume_from_checkpoint: str | None = None,
    max_steps_override: int | None = None,
    recovery_history: list[str] | None = None,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    import bitsandbytes
    import datasets
    import peft
    import psutil
    import resource
    import torch
    import transformers
    from importlib.metadata import version as package_version
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from training.callbacks import LossLogCallback
    from training.dataset_loader import AssistantCollator, load_encoded_dataset

    training = config["training"]
    output = config["output"]
    set_seed(int(training["seed"]))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model_path = resolve_path(root, config["model"]["path"])
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset, train_stats = load_encoded_dataset(
        resolve_path(root, config["data"]["train"]),
        tokenizer,
        int(training["max_length"]),
    )
    validation_dataset, validation_stats = load_encoded_dataset(
        resolve_path(root, config["data"]["validation"]),
        tokenizer,
        int(training["max_length"]),
    )

    compute_dtype = torch.bfloat16 if config["model"]["bnb_4bit_compute_dtype"] == "bf16" else torch.float16
    model_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "low_cpu_mem_usage": True,
        "dtype": compute_dtype,
    }
    load_in_4bit = bool(config["model"]["load_in_4bit"])
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config["model"]["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=bool(config["model"]["bnb_4bit_use_double_quant"]),
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = {"": torch.cuda.current_device()}
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **model_kwargs)
    if load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(training["gradient_checkpointing"]),
        )
    model.config.use_cache = False

    lora = config["lora"]
    lora_config = LoraConfig(
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    parameter_counts = trainable_parameters(model)

    checkpoint_dir = resolve_path(root, output["checkpoints"])
    tensorboard_dir = resolve_path(root, output["tensorboard"])
    best_adapter_dir = resolve_path(root, output["best_adapter"])
    report_path = resolve_path(root, output["report"])
    loss_log_path = resolve_path(root, output["loss_log"])
    for directory in (checkpoint_dir, tensorboard_dir, best_adapter_dir, report_path.parent):
        directory.mkdir(parents=True, exist_ok=True)

    evaluation_enabled = not smoke
    max_steps = int(training["max_steps"]) if max_steps_override is None else max_steps_override
    args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=float(training["epochs"]),
        max_steps=max_steps,
        per_device_train_batch_size=int(training["batch_size"]),
        per_device_eval_batch_size=int(training["eval_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        learning_rate=float(training["learning_rate"]),
        optim="adamw_torch" if not load_in_4bit else training["optimizer"],
        lr_scheduler_type=training["lr_scheduler"],
        warmup_ratio=float(training["warmup_ratio"]),
        weight_decay=float(training["weight_decay"]),
        max_grad_norm=float(training["max_grad_norm"]),
        gradient_checkpointing=bool(training["gradient_checkpointing"]),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=int(training["logging_steps"]),
        logging_dir=str(tensorboard_dir),
        eval_strategy="steps" if evaluation_enabled else "no",
        eval_steps=int(training["eval_steps"]),
        save_strategy="steps" if evaluation_enabled else "no",
        save_steps=int(training["save_steps"]),
        save_total_limit=int(training["save_total_limit"]),
        load_best_model_at_end=evaluation_enabled,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16,
        report_to=["tensorboard"],
        remove_unused_columns=False,
        seed=int(training["seed"]),
        data_seed=int(training["seed"]),
        save_safetensors=True,
    )
    callbacks: list[Any] = [LossLogCallback(loss_log_path)]
    if evaluation_enabled:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=int(training["early_stopping_patience"])
            )
        )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset if evaluation_enabled else None,
        data_collator=AssistantCollator(tokenizer.pad_token_id),
        callbacks=callbacks,
    )
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    evaluation_metrics = trainer.evaluate() if evaluation_enabled else {}
    trainer.save_model(str(best_adapter_dir))
    tokenizer.save_pretrained(str(best_adapter_dir))
    adapter_file = best_adapter_dir / "adapter_model.safetensors"
    if not adapter_file.is_file():
        raise RuntimeError(f"Adapter was not saved: {adapter_file}")

    process = psutil.Process()
    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "smoke_test": smoke,
        "model_path": str(model_path),
        "wall_time_seconds": round(time.perf_counter() - started_at, 6),
        "training_config": config,
        "dataset": {"train": train_stats, "validation": validation_stats},
        "parameter_counts": parameter_counts,
        "trainable_fraction": parameter_counts["trainable"] / parameter_counts["total"],
        "training_metrics": train_result.metrics,
        "evaluation_metrics": evaluation_metrics,
        "global_step": trainer.state.global_step,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_adapter": str(best_adapter_dir),
        "adapter_file_bytes": adapter_file.stat().st_size,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "final_process_ram_bytes": process.memory_info().rss,
        "recovery_history": recovery_history or [],
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": package_version("trl"),
            "datasets": datasets.__version__,
            "bitsandbytes": bitsandbytes.__version__,
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(force_lora: bool = False) -> int:
    parser = argparse.ArgumentParser(description="Train Qwen3-1.7B with LoRA/QLoRA")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training" / "train_config.yaml")
    parser.add_argument("--smoke", action="store_true", help="Run two optimizer steps without evaluation")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    base_config = load_training_config(args.config)
    if force_lora:
        base_config["model"]["load_in_4bit"] = False
        for key in ("checkpoints", "best_adapter", "tensorboard", "report", "loss_log"):
            base_config["output"][key] = base_config["output"][key].replace("qlora", "lora")
    if args.smoke:
        base_config["recovery"]["enabled"] = False
        base_config["output"]["checkpoints"] = "models/qlora-smoke/checkpoints"
        base_config["output"]["best_adapter"] = "models/qlora-smoke/best_adapter"
        base_config["output"]["tensorboard"] = "logs/training/qlora-smoke"
        base_config["output"]["report"] = "evaluation/qlora_smoke_results.json"
        base_config["output"]["loss_log"] = "logs/training/qlora-smoke-losses.jsonl"

    attempts = training_attempt_configs(base_config)
    errors: list[str] = []
    for index, config in enumerate(attempts):
        if index > 0:
            for key in ("checkpoints", "best_adapter", "tensorboard", "loss_log"):
                config["output"][key] = f"{config['output'][key]}-len{config['training']['max_length']}"
        try:
            report = run_training(
                config=config,
                root=PROJECT_ROOT,
                smoke=args.smoke,
                resume_from_checkpoint=args.resume_from_checkpoint,
                max_steps_override=2 if args.smoke else args.max_steps,
                recovery_history=errors,
            )
            print(json.dumps({
                "status": report["status"],
                "global_step": report["global_step"],
                "training_metrics": report["training_metrics"],
                "evaluation_metrics": report["evaluation_metrics"],
                "best_adapter": report["best_adapter"],
                "peak_gpu_memory_bytes": report["peak_gpu_memory_bytes"],
            }, ensure_ascii=False, indent=2))
            return 0
        except Exception as error:
            message = f"max_length={config['training']['max_length']}: {error}"
            errors.append(message)
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            is_oom = "out of memory" in str(error).lower()
            if not is_oom or index == len(attempts) - 1:
                failure_path = resolve_path(PROJECT_ROOT, base_config["output"]["report"])
                failure_path.parent.mkdir(parents=True, exist_ok=True)
                failure_path.write_text(json.dumps({
                    "status": "failed",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "errors": errors,
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                raise
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
