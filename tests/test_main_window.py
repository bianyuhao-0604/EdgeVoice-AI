import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import unittest

from PyQt6.QtWidgets import QApplication

from frontend.main_window import MainWindow


class MainWindowTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.window = MainWindow()

    def tearDown(self):
        self.window.close()

    def test_initial_and_active_button_states(self):
        self.assertTrue(self.window.send_button.isEnabled())
        self.assertFalse(self.window.interrupt_button.isEnabled())
        self.assertFalse(self.window.play_button.isEnabled())

        self.window.set_task_active(True)
        self.assertFalse(self.window.send_button.isEnabled())
        self.assertTrue(self.window.interrupt_button.isEnabled())

        self.window.set_task_active(False)
        self.assertTrue(self.window.send_button.isEnabled())
        self.assertFalse(self.window.interrupt_button.isEnabled())

    def test_completed_task_updates_history_and_enables_playback(self):
        result = {
            "status": "completed",
            "result": {
                "recognized_text": "问题",
                "answer_text": "回答",
                "synthesis": {"output_path": str(Path("turn-001.wav"))},
            },
        }

        self.window.current_task_id = "task-1"
        self.window._on_task_result(result)

        self.assertIsNone(self.window.current_task_id)
        self.assertIn("问题", self.window.history.toPlainText())
        self.assertIn("回答", self.window.history.toPlainText())
        self.assertTrue(self.window.play_button.isEnabled())
        self.assertEqual(self.window.status.text(), "completed")

    def test_error_restores_controls(self):
        self.window.set_task_active(True)

        self.window._on_error("API offline")

        self.assertTrue(self.window.send_button.isEnabled())
        self.assertEqual(self.window.status.text(), "API offline")

    def test_clear_history_resets_playback(self):
        self.window._on_task_result({
            "status": "completed",
            "result": {
                "recognized_text": "问题",
                "answer_text": "回答",
                "synthesis": {"output_path": "turn-001.wav"},
            },
        })

        self.window._on_cleared({"status": "cleared"})

        self.assertEqual(self.window.history.toPlainText(), "")
        self.assertFalse(self.window.play_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
