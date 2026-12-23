import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.check_environment import build_report, check_disk, check_torch


class FakeTensor:
    def __matmul__(self, other):
        return self

    def sum(self):
        return self

    def item(self):
        return 8.0


class FakeCuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def get_device_name(index):
        return "RTX 4060 Laptop GPU"

    @staticmethod
    def get_device_capability(index):
        return (8, 9)

    @staticmethod
    def synchronize():
        return None


class EnvironmentTests(unittest.TestCase):
    def test_missing_torch_is_skipped_when_cuda_is_optional(self):
        with patch.object(importlib, "import_module", side_effect=ModuleNotFoundError):
            result = check_torch()

        self.assertEqual(result["status"], "skipped")

    def test_missing_torch_fails_when_cuda_is_required(self):
        with patch.object(importlib, "import_module", side_effect=ModuleNotFoundError):
            result = check_torch(require_cuda=True)

        self.assertEqual(result["status"], "failed")

    def test_cpu_only_torch_fails_when_cuda_is_required(self):
        torch = SimpleNamespace(
            __version__="2.12.1+cpu",
            version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=lambda: False),
        )

        result = check_torch(torch_module=torch, require_cuda=True)

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["cuda_available"])

    def test_cuda_tensor_test_reports_actual_execution(self):
        torch = SimpleNamespace(
            __version__="2.8.0+cu126",
            version=SimpleNamespace(cuda="12.6"),
            cuda=FakeCuda(),
            float16="float16",
            ones=lambda *args, **kwargs: FakeTensor(),
        )

        result = check_torch(torch_module=torch, require_cuda=True, cuda_test=True)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["device_capability"], [8, 9])
        self.assertEqual(result["cuda_test"]["status"], "passed")
        self.assertEqual(result["cuda_test"]["result"], 8.0)

    def test_disk_check_uses_requested_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = check_disk(Path(temp_dir))

        self.assertEqual(result["status"], "passed")
        self.assertGreater(result["total_bytes"], 0)
        self.assertGreater(result["free_bytes"], 0)

    def test_report_is_json_serializable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "environment.yaml"
            config_path.write_text(
                "project:\n  name: EdgeVoice-AI\n  root: .\n"
                "python:\n  required_minor: '3.11'\n"
                "paths:\n  models: models\n  logs: logs\n  cache: models/cache\n",
                encoding="utf-8",
            )
            with patch("scripts.check_environment.check_torch", return_value={"status": "skipped"}):
                report = build_report(config_path)

        self.assertIn("overall_status", report)
        json.dumps(report)


if __name__ == "__main__":
    unittest.main()
