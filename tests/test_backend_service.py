from pathlib import Path
import tempfile
import threading
import time
import unittest

from backend.service import TaskManager, TaskStateError
from inference.conversation import ConversationManager
from voice.assistant import VoiceTurnResult


def wait_for_status(manager, task_id, target, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = manager.get(task_id)
        if record["status"] == target:
            return record
        time.sleep(0.01)
    raise AssertionError(f"Task did not reach {target}: {manager.get(task_id)}")


class FakeAssistant:
    def __init__(self):
        self.conversation = ConversationManager()
        self.state = "idle"
        self.interrupted = False
        self.release = threading.Event()
        self.release.set()

    def ask_text(self, text):
        self.release.wait()
        if self.interrupted:
            self.state = "interrupted"
            return VoiceTurnResult("interrupted", 1, 0.0, text)
        self.conversation.add_exchange(text, "回答")
        self.state = "completed"
        return VoiceTurnResult("completed", 1, 0.0, text, "回答")

    def ask(self, path):
        return self.ask_text(Path(path).stem)

    def interrupt(self):
        self.interrupted = True
        self.state = "interrupting"
        self.release.set()

    def clear(self):
        self.conversation.clear()
        self.state = "idle"

    def save(self, path):
        self.saved_path = path


class TaskManagerTests(unittest.TestCase):
    def test_text_task_runs_in_background_and_saves_result(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(FakeAssistant(), Path(temp_dir) / "session.json")
            try:
                record = manager.submit_text("问题")

                completed = wait_for_status(manager, record["task_id"], "completed")

                self.assertEqual(completed["result"]["answer_text"], "回答")
                self.assertEqual(manager.session()["turns"][0]["user"], "问题")
            finally:
                manager.close()

    def test_interrupt_marks_active_task(self):
        assistant = FakeAssistant()
        assistant.release.clear()
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(assistant, Path(temp_dir) / "session.json")
            try:
                record = manager.submit_text("问题")
                time.sleep(0.05)

                interrupting = manager.interrupt(record["task_id"])
                assistant.release.set()
                wait_for_status(manager, record["task_id"], "interrupted")

                self.assertEqual(interrupting["status"], "interrupting")
                self.assertTrue(assistant.interrupted)
            finally:
                assistant.release.set()
                manager.close()

    def test_interrupt_queued_task_does_not_interrupt_running_task(self):
        assistant = FakeAssistant()
        assistant.release.clear()
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(assistant, Path(temp_dir) / "session.json")
            try:
                first = manager.submit_text("A")
                second = manager.submit_text("B")
                wait_for_status(manager, first["task_id"], "running")

                interrupted = manager.interrupt(second["task_id"])
                assistant.release.set()
                wait_for_status(manager, first["task_id"], "completed")
                wait_for_status(manager, second["task_id"], "interrupted")

                self.assertEqual(interrupted["status"], "interrupted")
                self.assertFalse(assistant.interrupted)
                self.assertEqual(
                    [turn["user"] for turn in assistant.conversation.turns], ["A"]
                )
            finally:
                assistant.release.set()
                manager.close()

    def test_close_interrupts_running_and_cancels_queued_tasks(self):
        assistant = FakeAssistant()
        assistant.release.clear()
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(assistant, Path(temp_dir) / "session.json")
            try:
                first = manager.submit_text("A")
                second = manager.submit_text("B")
                wait_for_status(manager, first["task_id"], "running")

                manager.close()

                self.assertNotIn(
                    manager.get(first["task_id"])["status"],
                    {"queued", "running", "interrupting"},
                )
                self.assertNotIn(
                    manager.get(second["task_id"])["status"],
                    {"queued", "running", "interrupting"},
                )
                with self.assertRaises(RuntimeError):
                    manager.submit_text("C")
            finally:
                assistant.release.set()
                manager.close()

    def test_clear_rejects_active_task_and_clears_finished_session(self):
        assistant = FakeAssistant()
        assistant.release.clear()
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(assistant, Path(temp_dir) / "session.json")
            try:
                record = manager.submit_text("问题")
                with self.assertRaises(TaskStateError):
                    manager.clear()

                assistant.release.set()
                wait_for_status(manager, record["task_id"], "completed")
                manager.clear()
                self.assertEqual(manager.session()["turns"], [])
            finally:
                assistant.release.set()
                manager.close()

    def test_unknown_task_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(FakeAssistant(), Path(temp_dir) / "session.json")
            try:
                with self.assertRaises(KeyError):
                    manager.get("missing")
            finally:
                manager.close()


if __name__ == "__main__":
    unittest.main()
