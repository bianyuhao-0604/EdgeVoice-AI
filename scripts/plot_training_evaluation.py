from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot QLoRA training and model comparison metrics")
    parser.add_argument("--metrics", type=Path, default=PROJECT_ROOT / "evaluation" / "qlora_metrics.json")
    parser.add_argument("--comparison", type=Path, default=PROJECT_ROOT / "evaluation" / "model_comparison.json")
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    training = metrics["training"]
    validation = metrics["validation"]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot([item["step"] for item in training], [item["loss"] for item in training], label="Train loss", linewidth=1.5)
    axis.plot([item["step"] for item in validation], [item["eval_loss"] for item in validation], label="Validation loss", marker="o", markersize=3)
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Loss")
    axis.set_title("QLoRA training and validation loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    loss_path = PROJECT_ROOT / "evaluation" / "qlora_loss_curve.png"
    figure.savefig(loss_path, dpi=160)
    plt.close(figure)

    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    labels = ["Original", "QLoRA"]
    original = comparison["original"]
    tuned = comparison["qlora"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    values = [
        (
            "Mean response characters",
            [original["generation_summary"]["mean_response_characters"], tuned["generation_summary"]["mean_response_characters"]],
        ),
        (
            "Mean tokens / second",
            [original["generation_summary"]["mean_tokens_per_second"], tuned["generation_summary"]["mean_tokens_per_second"]],
        ),
        (
            "Independent test loss",
            [original["test_loss"]["loss"], tuned["test_loss"]["loss"]],
        ),
    ]
    for axis, (title, heights) in zip(axes, values):
        bars = axis.bar(labels, heights, color=("#6c8ebf", "#82b366"))
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.bar_label(bars, fmt="%.3f")
    figure.tight_layout()
    comparison_path = PROJECT_ROOT / "evaluation" / "model_comparison.png"
    figure.savefig(comparison_path, dpi=160)
    plt.close(figure)
    print(f"Charts saved: {loss_path}, {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
