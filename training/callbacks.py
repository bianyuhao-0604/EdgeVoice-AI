from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

try:
    from transformers import TrainerCallback
except ImportError:
    class TrainerCallback:
        def on_init_end(self, args, state, control, **kwargs):
            return control


class LossLogCallback(TrainerCallback):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_init_end(self, args, state, control, **kwargs):
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "step": state.global_step,
            "epoch": state.epoch,
            "metrics": logs or {},
        }
        if importlib.util.find_spec("torch") is not None:
            import torch

            if torch.cuda.is_available():
                record["gpu_memory_allocated_bytes"] = torch.cuda.memory_allocated()
                record["gpu_peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
