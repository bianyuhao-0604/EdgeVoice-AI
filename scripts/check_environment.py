from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "environment.yaml"


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    try:
        required_minor = str(config["python"]["required_minor"])
    except (KeyError, TypeError) as error:
        raise ValueError("Missing required config key: python.required_minor") from error

    major, separator, minor = required_minor.partition(".")
    if not separator or not major.isdigit() or not minor.isdigit():
        raise ValueError("python.required_minor must use the 'major.minor' format")

    project_root = (config_path.parent / config.get("project", {}).get("root", "..")).resolve()
    config["project"]["root"] = project_root
    for name, value in config.get("paths", {}).items():
        path_value = Path(value)
        config["paths"][name] = path_value if path_value.is_absolute() else project_root / path_value
    return config


def check_python(required_minor: str) -> dict[str, Any]:
    expected = tuple(int(part) for part in required_minor.split("."))
    actual = sys.version_info[:2]
    matches = actual == expected
    return {
        "status": "passed" if matches else "failed",
        "version": platform.python_version(),
        "executable": sys.executable,
        "required_minor": required_minor,
        "in_virtual_environment": sys.prefix != sys.base_prefix,
    }


def check_git() -> dict[str, Any]:
    executable = shutil.which("git")
    if executable is None:
        return {"status": "failed", "error": "git was not found on PATH"}
    try:
        result = subprocess.run(
            [executable, "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "failed", "error": str(error)}
    return {"status": "passed", "version": result.stdout.strip(), "executable": executable}


def check_disk(path: str | Path) -> dict[str, Any]:
    checked_path = Path(path).resolve()
    usage = shutil.disk_usage(checked_path)
    return {
        "status": "passed",
        "path": str(checked_path),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
    }


def check_torch(
    require_cuda: bool = False,
    cuda_test: bool = False,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    if torch_module is None:
        try:
            torch_module = importlib.import_module("torch")
        except (ImportError, ModuleNotFoundError) as error:
            return {
                "status": "failed" if require_cuda else "skipped",
                "installed": False,
                "error": str(error),
            }

    result: dict[str, Any] = {
        "installed": True,
        "version": torch_module.__version__,
        "torch_cuda_version": torch_module.version.cuda,
        "cuda_available": bool(torch_module.cuda.is_available()),
    }
    if not result["cuda_available"]:
        result["status"] = "failed" if require_cuda else "warning"
        return result

    result.update(
        {
            "status": "passed",
            "device_name": torch_module.cuda.get_device_name(0),
            "device_capability": list(torch_module.cuda.get_device_capability(0)),
        }
    )
    if hasattr(torch_module.cuda, "mem_get_info"):
        free_bytes, total_bytes = torch_module.cuda.mem_get_info(0)
        result["gpu_memory"] = {"free_bytes": free_bytes, "total_bytes": total_bytes}

    if cuda_test:
        try:
            left = torch_module.ones((2, 2), dtype=torch_module.float16, device="cuda")
            value = (left @ left).sum().item()
            torch_module.cuda.synchronize()
            result["cuda_test"] = {
                "status": "passed",
                "operation": "2x2 FP16 matrix multiplication and reduction",
                "result": value,
            }
        except Exception as error:
            result["status"] = "failed"
            result["cuda_test"] = {"status": "failed", "error": str(error)}
    return result


def build_report(
    config_path: str | Path = DEFAULT_CONFIG,
    require_cuda: bool = False,
    cuda_test: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)
    project_root = config["project"]["root"]
    checks = {
        "python": check_python(str(config["python"]["required_minor"])),
        "git": check_git(),
        "disk": check_disk(project_root),
        "torch": check_torch(require_cuda=require_cuda, cuda_test=cuda_test),
    }
    statuses = {check["status"] for check in checks.values()}
    overall_status = "failed" if "failed" in statuses else "warning" if "warning" in statuses else "passed"
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "name": config.get("project", {}).get("name", "EdgeVoice-AI"),
            "root": str(project_root),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "architecture": platform.machine(),
        },
        "paths": {name: str(value) for name, value in config.get("paths", {}).items()},
        "checks": checks,
        "overall_status": overall_status,
    }


def render_text(report: dict[str, Any]) -> str:
    lines = [
        f"EdgeVoice-AI environment: {report['overall_status'].upper()}",
        f"Project: {report['project']['name']} ({report['project']['root']})",
        f"Platform: {report['platform']['system']} {report['platform']['release']} {report['platform']['architecture']}",
    ]
    for name, check in report["checks"].items():
        lines.append(f"[{check['status'].upper()}] {name}")
        for key, value in check.items():
            if key != "status":
                lines.append(f"  {key}: {value}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the EdgeVoice-AI development environment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path")
    parser.add_argument("--require-cuda", action="store_true", help="Fail when CUDA is unavailable")
    parser.add_argument("--cuda-test", action="store_true", help="Run a small FP16 CUDA operation")
    args = parser.parse_args(argv)

    try:
        report = build_report(
            config_path=args.config,
            require_cuda=args.require_cuda or args.cuda_test,
            cuda_test=args.cuda_test,
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Environment check failed: {error}", file=sys.stderr)
        return 2

    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized if args.json else render_text(report))
    return 1 if report["overall_status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
