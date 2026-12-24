from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

TERMINAL_STATUSES = {"completed", "interrupted", "error"}


class ApiError(RuntimeError):
    def __init__(self, status_code: int, detail: str):
        super().__init__(f"API {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._opener = build_opener(ProxyHandler({}))

    def _request(self, method: str, path: str, payload: Any = None, content_type: str | None = None) -> Any:
        data = None
        if payload is not None:
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": content_type or "application/json"},
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                body = response.read()
        except HTTPError as error:
            body = error.read()
            try:
                detail = json.loads(body).get("detail", str(error))
            except (json.JSONDecodeError, UnicodeDecodeError):
                detail = str(error)
            raise ApiError(error.code, detail) from error
        return json.loads(body) if body else {}

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health")

    def submit_text(self, text: str) -> dict[str, Any]:
        return self._request("POST", "/api/tasks/text", {"text": text})

    def submit_audio(self, audio_path: str | Path) -> dict[str, Any]:
        path = Path(audio_path)
        boundary = f"----EdgeVoice{uuid4().hex}"
        disposition = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{path.name.replace(chr(34), "")}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        )
        body = disposition.encode("utf-8") + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("ascii")
        return self._request("POST", "/api/tasks/audio", body, f"multipart/form-data; boundary={boundary}")

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/tasks/{quote(task_id, safe='')}")

    def wait_for_task(self, task_id: str, timeout: float = 900.0, poll_interval: float = 0.5) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            result = self.get_task(task_id)
            if result["status"] in TERMINAL_STATUSES:
                return result
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Task {task_id} did not finish within {timeout} seconds")
            time.sleep(poll_interval)

    def interrupt(self, task_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/tasks/{quote(task_id, safe='')}/interrupt", b"")

    def session(self) -> dict[str, Any]:
        return self._request("GET", "/api/session")

    def clear_session(self) -> dict[str, Any]:
        return self._request("POST", "/api/session/clear", b"")

    def save_session(self) -> dict[str, Any]:
        return self._request("POST", "/api/session/save", b"")

    def audio_url(self, filename: str) -> str:
        return f"{self.base_url}/api/audio/{quote(filename, safe='')}"
