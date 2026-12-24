from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import ApiClient
from frontend.main_window import MainWindow


class VerificationWindow(MainWindow):
    def __init__(self, screenshot: Path, audio_path: Path | None):
        super().__init__()
        self.screenshot = screenshot
        self.audio_path = audio_path
        self.fresh = False
        self.exit_code = 1

    def start(self) -> None:
        self.input.setPlainText("请用一句话说明什么是机器学习。")
        self.health_attempts = 0
        self.status.setText("等待 FastAPI")
        self.wait_for_server()

    def wait_for_server(self) -> None:
        try:
            self.api_client.health()
        except Exception:
            self.health_attempts += 1
            if self.health_attempts >= 30:
                self.capture_and_exit()
                return
            QTimer.singleShot(1000, self.wait_for_server)
            return
        if self.fresh:
            self.api_client.clear_session()
        QTimer.singleShot(100, self.submit_text)

    def _on_task_result(self, payload: dict) -> None:
        super()._on_task_result(payload)
        status = payload.get("status", "error")
        if status == "completed" and self.audio_path is not None:
            audio_path = self.audio_path
            self.audio_path = None
            QTimer.singleShot(100, lambda: self._start_task(lambda: self.api_client.submit_audio(audio_path)))
            return
        self.exit_code = 0 if status == "completed" else 1
        QTimer.singleShot(1000, self.capture_and_exit)

    def _on_error(self, message: str) -> None:
        super()._on_error(message)
        self.exit_code = 1
        QTimer.singleShot(1000, self.capture_and_exit)

    def capture_and_exit(self) -> None:
        self.screenshot.parent.mkdir(parents=True, exist_ok=True)
        if not self.grab().save(str(self.screenshot)):
            self.exit_code = 1
        self.close()
        QApplication.exit(self.exit_code)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the real PyQt frontend against FastAPI and capture the window")
    parser.add_argument("--api-url", default="http://127.0.0.1:8765")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--screenshot", type=Path, default=PROJECT_ROOT / "evaluation" / "frontend.png")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    font_path = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    if font_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if families:
            app.setFont(QFont(families[0], 10))
    window = VerificationWindow(args.screenshot, args.audio)
    window.api_client.base_url = args.api_url.rstrip("/")
    window.api_url.setText(args.api_url)
    window.fresh = args.fresh
    window.show()
    window.start()
    QTimer.singleShot(args.timeout * 1000, window.capture_and_exit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
