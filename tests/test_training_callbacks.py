import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from training.callbacks import LossLogCallback


class CallbackTests(unittest.TestCase):
    def test_loss_log_contains_step_and_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "losses.jsonl"
            callback = LossLogCallback(path)

            callback.on_log(
                args=None,
                state=SimpleNamespace(global_step=5, epoch=0.25),
                control=None,
                logs={"loss": 2.5},
            )

            record = json.loads(path.read_text(encoding="utf-8").strip())

        self.assertEqual(record["step"], 5)
        self.assertEqual(record["epoch"], 0.25)
        self.assertEqual(record["metrics"]["loss"], 2.5)

    def test_callback_implements_trainer_initialization_hook(self):
        callback = LossLogCallback(Path("logs/test-losses.jsonl"))

        self.assertTrue(callable(callback.on_init_end))


if __name__ == "__main__":
    unittest.main()
