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
        self._interrupt_event = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.start_release = threading.Event()
        self.start_release.set()
        self.ask_entered = threading.Event()
        self.save_started = threading.Event()
        self.save_release = threading.Event()
        self.save_release.set()

    @property
    def interrupted(self):
        return self._interrupt_event.is_set()

    def ask_text(self, text, *, interrupt_event=None):
        self.ask_entered.set()
        self.start_release.wait()
        self._interrupt_event.clear()
        while not self.release.wait(0.01):
            if self._interrupt_event.is_set() or (
                interrupt_event is not None and interrupt_event.is_set()
            ):
                break
        if self._interrupt_event.is_set() or (
            interrupt_event is not None and interrupt_event.is_set()
        ):
            self.state = "interrupted"
            return VoiceTurnResult("interrupted", 1, 0.0, text)
        self.conversation.add_exchange(text, "回答")
        self.state = "completed"
        return VoiceTurnResult("completed", 1, 0.0, text, "回答")

    def ask(self, path, *, interrupt_event=None):
        return self.ask_text(Path(path).stem, interrupt_event=interrupt_event)

    def interrupt(self):
        self._interrupt_event.set()
        self.state = "interrupting"

    def clear(self):
        self.conversation.clear()
        self.state = "idle"

    def save(self, path):
        self.save_started.set()
        self.save_release.wait()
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

    def test_interrupt_before_ask_start_survives_internal_event_clear(self):
        assistant = FakeAssistant()
        assistant.start_release.clear()
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(assistant, Path(temp_dir) / "session.json")
            try:
                record = manager.submit_text("问题")
                self.assertTrue(assistant.ask_entered.wait(2.0))

                interrupting = manager.interrupt(record["task_id"])
                assistant.start_release.set()

                wait_for_status(manager, record["task_id"], "interrupted")
                self.assertEqual(interrupting["status"], "interrupting")
            finally:
                assistant.start_release.set()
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

    def test_close_preserves_completed_status_while_save_is_blocked(self):
        assistant = FakeAssistant()
        assistant.save_release.clear()
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = TaskManager(assistant, Path(temp_dir) / "session.json")
            close_thread = None
            try:
                record = manager.submit_text("问题")
                wait_for_status(manager, record["task_id"], "completed")
                self.assertTrue(assistant.save_started.wait(2.0))

                close_thread = threading.Thread(target=manager.close)
                close_thread.start()
                deadline = time.monotonic() + 2.0
                while not manager._closed and time.monotonic() < deadline:
                    time.sleep(0.01)

                self.assertTrue(manager._closed)
                self.assertEqual(manager.get(record["task_id"])["status"], "completed")
                assistant.save_release.set()
                close_thread.join(2.0)
                self.assertFalse(close_thread.is_alive())
                self.assertEqual(manager.get(record["task_id"])["status"], "completed")
            finally:
                assistant.save_release.set()
                assistant.release.set()
                if close_thread is not None:
                    close_thread.join(2.0)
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
