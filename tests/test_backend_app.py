from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient
import numpy as np

from backend.app import create_app
from backend.service import TaskManager
from inference.conversation import ConversationManager
from voice.assistant import VoiceTurnResult
from voice.audio import write_pcm16_wav


def wait_for_task(client, task_id):
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        response = client.get(f"/api/tasks/{task_id}")
        if response.json()["status"] == "completed":
            return response.json()
        time.sleep(0.01)
    raise AssertionError(response.json())


class BackendAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        assistant = Mock()
        assistant.conversation = ConversationManager()
        assistant.state = "idle"
        assistant.output_dir = root

        def ask_text(text, *, interrupt_event=None):
            assistant.conversation.add_exchange(text, "回答")
            assistant.state = "completed"
            return VoiceTurnResult("completed", 1, 0.0, text, "回答")

        assistant.ask_text.side_effect = ask_text
        assistant.ask.side_effect = lambda path, *, interrupt_event=None: ask_text(
            path.stem, interrupt_event=interrupt_event
        )
        assistant.clear.side_effect = assistant.conversation.clear
        self.manager = TaskManager(assistant, root / "session.json")
        self.client = TestClient(create_app(self.manager, upload_dir=root / "uploads"))

    def tearDown(self):
        self.manager.close()
        self.temp_dir.cleanup()

    def test_health_check(self):
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_text_task_can_be_polled(self):
        response = self.client.post("/api/tasks/text", json={"text": "问题"})
        self.assertEqual(response.status_code, 202)

        result = wait_for_task(self.client, response.json()["task_id"])

        self.assertEqual(result["result"]["answer_text"], "回答")

    def test_empty_text_is_rejected(self):
        response = self.client.post("/api/tasks/text", json={"text": " "})

        self.assertEqual(response.status_code, 422)

    def test_wav_upload_and_audio_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            audio = Path(temp_dir) / "question.wav"
            write_pcm16_wav(audio, np.zeros(1600, dtype=np.int16))
            with audio.open("rb") as source:
                response = self.client.post(
                    "/api/tasks/audio",
                    files={"file": ("question.wav", source, "audio/wav")},
                )
            self.assertEqual(response.status_code, 202)
            wait_for_task(self.client, response.json()["task_id"])

        wav_path = self.manager.assistant.output_dir / "turn-001.wav"
        wav_path.write_bytes(b"RIFF")
        download = self.client.get("/api/audio/turn-001.wav")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.content, b"RIFF")
        self.assertEqual(self.client.get("/api/audio/..%2Fsession.json").status_code, 404)

    def test_non_wav_upload_is_rejected(self):
        response = self.client.post(
            "/api/tasks/audio",
            files={"file": ("question.mp3", b"not audio", "audio/mpeg")},
        )

        self.assertEqual(response.status_code, 415)

    def test_unknown_task_returns_404(self):
        self.assertEqual(self.client.get("/api/tasks/missing").status_code, 404)
        self.assertEqual(self.client.post("/api/tasks/missing/interrupt").status_code, 404)

    def test_session_can_be_read_and_cleared(self):
        response = self.client.post("/api/tasks/text", json={"text": "问题"})
        wait_for_task(self.client, response.json()["task_id"])

        session = self.client.get("/api/session")
        self.assertEqual(len(session.json()["turns"]), 1)
        cleared = self.client.post("/api/session/clear")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(self.client.get("/api/session").json()["turns"], [])


if __name__ == "__main__":
    unittest.main()
