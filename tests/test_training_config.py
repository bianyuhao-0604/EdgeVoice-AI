import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from training.train_config import load_training_config, training_attempt_configs


class TrainingConfigTests(unittest.TestCase):
    def test_project_config_has_required_resource_limits(self):
        config = load_training_config(Path("training/train_config.yaml"))

        self.assertEqual(config["lora"]["rank"], 16)
        self.assertEqual(config["lora"]["alpha"], 32)
        self.assertEqual(config["training"]["batch_size"], 1)
        self.assertEqual(config["training"]["gradient_accumulation_steps"], 8)
        self.assertEqual(config["training"]["max_length"], 1024)

    def test_oom_recovery_has_one_bounded_sequence_reduction(self):
        config = {
            "training": {"max_length": 1024, "gradient_checkpointing": True},
            "recovery": {"enabled": True, "reduced_max_length": 512},
        }

        attempts = training_attempt_configs(config)

        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0]["training"]["max_length"], 1024)
        self.assertEqual(attempts[1]["training"]["max_length"], 512)

    def test_recovery_can_be_disabled(self):
        config = {"training": {"max_length": 1024}, "recovery": {"enabled": False}}

        self.assertEqual(len(training_attempt_configs(config)), 1)

    def test_invalid_gradient_accumulation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.yaml"
            data = yaml.safe_load(Path("training/train_config.yaml").read_text(encoding="utf-8"))
            data["training"]["gradient_accumulation_steps"] = 0
            path.write_text(yaml.safe_dump(data), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps"):
                load_training_config(path)


if __name__ == "__main__":
    unittest.main()
