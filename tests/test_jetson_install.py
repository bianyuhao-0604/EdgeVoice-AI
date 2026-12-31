import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INSTALL_SCRIPT = PROJECT_ROOT / "deployment" / "jetson" / "install_offline.sh"
BUNDLE_SCRIPT = PROJECT_ROOT / "deployment" / "jetson" / "create_offline_bundle.sh"


class JetsonOfflineInstallTests(unittest.TestCase):
    def test_bundle_root_resolves_real_package_layout(self):
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("bash is unavailable")

        assignment = next(
            line
            for line in INSTALL_SCRIPT.read_text(encoding="utf-8").splitlines()
            if line.startswith("BUNDLE_ROOT=")
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle = Path(temp_dir)
            for relative in (
                "EdgeVoice-AI/deployment/jetson",
                "models",
                "vendor",
            ):
                (bundle / relative).mkdir(parents=True)
            probe = bundle / "EdgeVoice-AI/deployment/jetson/install_offline.sh"
            probe.write_text(
                "#!/usr/bin/env bash\n"
                "set -Eeuo pipefail\n"
                f"{assignment}\n"
                'test -d "$BUNDLE_ROOT/EdgeVoice-AI"\n'
                'test -d "$BUNDLE_ROOT/models"\n'
                'test -d "$BUNDLE_ROOT/vendor"\n',
                encoding="utf-8",
            )

            result = subprocess.run(
                [bash, probe.as_posix()],
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_offline_bundle_includes_silero_onnx_model(self):
        script = BUNDLE_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('"$STAGE/models/vad"', script)
        self.assertIn('cp "$ROOT/models/vad/silero_vad.onnx" "$STAGE/models/vad/"', script)

    def test_offline_bundle_requires_runtime_sources_in_head(self):
        script = BUNDLE_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('git -C "$ROOT" cat-file -e', script)
        for source in (
            "deployment/jetson/install_offline.sh",
            "voice/realtime_vad.py",
            "voice/realtime_conversation.py",
            "voice/realtime_chat.py",
            "voice/audio.py",
            "voice/assistant.py",
            "inference/conversation.py",
            "backend/factory.py",
            "deployment/jetson/env.sh",
        ):
            self.assertIn(f'"{source}"', script)


if __name__ == "__main__":
    unittest.main()
