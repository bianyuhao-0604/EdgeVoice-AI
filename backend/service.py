from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from voice.voice_chat import result_to_dict

ACTIVE_STATUSES = {"queued", "running", "interrupting"}


class TaskStateError(RuntimeError):
    pass


@dataclass
class TaskRecord:
    task_id: str
    status: str
    result: dict[str, Any] | None = None
    error: str | None = None


class TaskManager:
    def __init__(self, assistant: Any, session_path: str | Path):
        self.assistant = assistant
        self.session_path = Path(session_path)
        self._tasks: dict[str, TaskRecord] = {}
        self._futures: dict[str, Future] = {}
        self._interrupt_events: dict[str, threading.Event] = {}
        self._running_task_id: str | None = None
        self._closed = False
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edgevoice-api")

    def submit_text(self, text: str) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("Text is empty")
        return self._submit("text", text)

    def submit_audio(self, audio_path: str | Path) -> dict[str, Any]:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio not found: {path}")
        return self._submit("audio", path)

    def _submit(self, kind: str, payload: Any) -> dict[str, Any]:
        task_id = uuid4().hex
        with self._lock:
            if self._closed:
                raise RuntimeError("Task manager is closed")
            self._tasks[task_id] = TaskRecord(task_id=task_id, status="queued")
            self._interrupt_events[task_id] = threading.Event()
            self._futures[task_id] = self._executor.submit(self._run, task_id, kind, payload)
        return asdict(self._tasks[task_id])

    def _run(self, task_id: str, kind: str, payload: Any) -> None:
        with self._lock:
            record = self._tasks[task_id]
            if record.status != "queued":
                return
            record.status = "running"
            self._running_task_id = task_id
        try:
            if kind == "text":
                result = self.assistant.ask_text(
                    payload, interrupt_event=self._interrupt_events[task_id]
                )
            else:
                result = self.assistant.ask(
                    payload, interrupt_event=self._interrupt_events[task_id]
                )
            with self._lock:
                record = self._tasks[task_id]
                record.result = result_to_dict(result)
                record.status = result.status
                record.error = result.error
            self.assistant.save(self.session_path)
        except Exception as error:
            with self._lock:
                record = self._tasks[task_id]
                record.status = "error"
                record.error = str(error)
        finally:
            with self._lock:
                if self._running_task_id == task_id:
                    self._running_task_id = None

    def get(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(task_id)
            return copy.deepcopy(asdict(self._tasks[task_id]))

    def interrupt(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(task_id)
            record = self._tasks[task_id]
            if record.status not in ACTIVE_STATUSES:
                raise TaskStateError(f"Task {task_id} has already finished")
            if record.status == "queued":
                self._interrupt_events[task_id].set()
                self._futures[task_id].cancel()
                record.status = "interrupted"
            elif record.status == "running":
                record.status = "interrupting"
                self._interrupt_events[task_id].set()
                self.assistant.interrupt()
            return copy.deepcopy(asdict(record))

    def clear(self) -> None:
        with self._lock:
            if any(record.status in ACTIVE_STATUSES for record in self._tasks.values()):
                raise TaskStateError("Cannot clear while a task is active")
            self.assistant.clear()

    def save(self) -> None:
        with self._lock:
            if any(record.status in ACTIVE_STATUSES for record in self._tasks.values()):
                raise TaskStateError("Cannot save while a task is active")
            self.assistant.save(self.session_path)

    def session(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.assistant.state,
                "turns": self.assistant.conversation.turns,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for task_id, record in self._tasks.items():
                if record.status == "queued":
                    self._interrupt_events[task_id].set()
                    self._futures[task_id].cancel()
                    record.status = "interrupted"
            if self._running_task_id is not None:
                record = self._tasks[self._running_task_id]
                if record.status == "running":
                    record.status = "interrupting"
                    self._interrupt_events[self._running_task_id].set()
                    self.assistant.interrupt()
        self._executor.shutdown(wait=True, cancel_futures=True)
