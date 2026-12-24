from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PyQt6.QtCore import QTimer, QUrl
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from frontend.api_client import ApiClient
from frontend.workers import FunctionWorker


class MainWindow(QMainWindow):
    def __init__(self, api_client: ApiClient | None = None):
        super().__init__()
        self.api_client = api_client or ApiClient("http://127.0.0.1:8765")
        self.current_task_id: str | None = None
        self.latest_audio: str | None = None
        self.workers: list[FunctionWorker] = []
        self.player: Any | None = None
        self.audio_output: Any | None = None
        self.setWindowTitle("EdgeVoice-AI 本地语音助手")
        self.resize(860, 640)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        self.api_url = QLineEdit(self.api_client.base_url)
        layout.addWidget(QLabel("FastAPI 地址"))
        layout.addWidget(self.api_url)
        self.input = QTextEdit()
        self.input.setPlaceholderText("输入中文问题，或选择 WAV 音频")
        self.input.setMaximumHeight(100)
        layout.addWidget(self.input)

        buttons = QHBoxLayout()
        self.send_button = QPushButton("发送文本")
        self.upload_button = QPushButton("选择 WAV")
        self.interrupt_button = QPushButton("中断任务")
        self.clear_button = QPushButton("清空会话")
        self.play_button = QPushButton("播放回答")
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.upload_button)
        buttons.addWidget(self.interrupt_button)
        buttons.addWidget(self.clear_button)
        buttons.addWidget(self.play_button)
        layout.addLayout(buttons)

        self.status = QLabel("idle")
        layout.addWidget(self.status)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        layout.addWidget(self.history)
        self.setCentralWidget(central)

        self.interrupt_button.setEnabled(False)
        self.play_button.setEnabled(False)
        self.send_button.clicked.connect(self.submit_text)
        self.upload_button.clicked.connect(self.select_audio)
        self.interrupt_button.clicked.connect(self.interrupt_task)
        self.clear_button.clicked.connect(self.clear_session)
        self.play_button.clicked.connect(self.play_audio)
        self.api_url.editingFinished.connect(self.update_api_url)

    def update_api_url(self) -> None:
        self.api_client.base_url = self.api_url.text().strip().rstrip("/")

    def set_task_active(self, active: bool) -> None:
        self.send_button.setEnabled(not active)
        self.upload_button.setEnabled(not active)
        self.interrupt_button.setEnabled(active)
        self.play_button.setEnabled(not active and self.latest_audio is not None)

    def submit_text(self) -> None:
        text = self.input.toPlainText().strip()
        if not text:
            self.status.setText("请输入文本")
            return
        self._start_task(lambda: self.api_client.submit_text(text))

    def select_audio(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "选择 WAV 音频", "", "WAV 音频 (*.wav)")
        if filename:
            self._start_task(lambda: self.api_client.submit_audio(filename))

    def _start_task(self, submission: Callable[[], dict]) -> None:
        self.set_task_active(True)
        self.status.setText("提交中")

        def poll(payload: dict) -> None:
            self.current_task_id = payload["task_id"]
            self.status.setText("运行中")
            self._start_worker(
                lambda: self.api_client.wait_for_task(self.current_task_id),
                self._on_task_result,
            )

        self._start_worker(submission, poll)

    def _start_worker(self, function: Callable[[], Any], on_result: Callable[[Any], None]) -> None:
        worker = FunctionWorker(function, self)
        self.workers.append(worker)
        worker.result.connect(on_result)
        worker.error.connect(self._on_error)
        worker.finished.connect(lambda: self._forget_worker(worker))
        worker.start()

    def _forget_worker(self, worker: FunctionWorker) -> None:
        if worker in self.workers:
            self.workers.remove(worker)
        worker.deleteLater()

    def interrupt_task(self) -> None:
        if self.current_task_id:
            self.status.setText("中断中")
            self._start_worker(
                lambda: self.api_client.interrupt(self.current_task_id),
                lambda result: self.status.setText(result.get("status", "interrupting")),
            )

    def clear_session(self) -> None:
        self._start_worker(self.api_client.clear_session, self._on_cleared)

    def _on_cleared(self, result: dict) -> None:
        self.history.clear()
        self.latest_audio = None
        self.current_task_id = None
        self.set_task_active(False)
        self.status.setText(result.get("status", "cleared"))

    def _on_task_result(self, payload: dict) -> None:
        self.current_task_id = None
        status = payload.get("status", "unknown")
        self.set_task_active(False)
        self.status.setText(status)
        result = payload.get("result") or {}
        recognized = result.get("recognized_text", "")
        answer = result.get("answer_text", "")
        if recognized or answer:
            self.history.appendPlainText(f"用户：{recognized}\n助手：{answer}\n")
        synthesis = result.get("synthesis") or {}
        output_path = synthesis.get("output_path")
        if status == "completed" and output_path:
            self.latest_audio = Path(output_path).name
            self.play_button.setEnabled(True)
        error = payload.get("error")
        if error:
            self.history.appendPlainText(f"错误：{error}")

    def _on_error(self, message: str) -> None:
        self.current_task_id = None
        self.set_task_active(False)
        self.status.setText(message)

    def play_audio(self) -> None:
        if not self.latest_audio:
            return
        from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer

        if self.player is None:
            self.audio_output = QAudioOutput(self)
            self.audio_output.setVolume(0.8)
            self.player = QMediaPlayer(self)
            self.player.setAudioOutput(self.audio_output)
            self.player.errorOccurred.connect(lambda error: self.status.setText(f"播放错误：{error}"))
        self.player.setSource(QUrl(self.api_client.audio_url(self.latest_audio)))
        self.player.play()
        self.status.setText("播放中")

    def closeEvent(self, event) -> None:
        if self.current_task_id:
            self.interrupt_task()
            event.ignore()
            QTimer.singleShot(1000, self.close)
            return
        if any(worker.isRunning() for worker in self.workers):
            event.ignore()
            QTimer.singleShot(100, self.close)
            return
        event.accept()
