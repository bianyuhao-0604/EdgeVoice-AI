from __future__ import annotations

from typing import Any, Callable

from PyQt6.QtCore import QThread, pyqtSignal


class FunctionWorker(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, function: Callable[[], Any], parent=None):
        super().__init__(parent)
        self.function = function

    def run(self) -> None:
        try:
            self.result.emit(self.function())
        except Exception as error:
            self.error.emit(str(error))
