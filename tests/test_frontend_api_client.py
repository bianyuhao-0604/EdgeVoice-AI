import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest

from frontend.api_client import ApiClient, ApiError


class FakeAPIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.path == "/api/tasks/text":
            self.server.last_json = json.loads(body)
            self.send_json({"task_id": "text-1", "status": "queued"}, 202)
        elif self.path == "/api/tasks/audio":
            self.server.upload_content_type = self.headers.get("Content-Type")
            self.server.upload_body = body
            self.send_json({"task_id": "audio-1", "status": "queued"}, 202)
        elif self.path == "/api/session/clear":
            self.send_json({"status": "cleared"})
        else:
            self.send_json({"detail": "Task not found"}, 404)

    def do_GET(self):
        if self.path == "/api/health":
            self.send_json({"status": "ok"})
        elif self.path == "/api/tasks/text-1":
            self.send_json({"task_id": "text-1", "status": "completed", "result": {"answer_text": "回答"}})
        elif self.path == "/api/session":
            self.send_json({"state": "completed", "turns": []})
        else:
            self.send_json({"detail": "Task not found"}, 404)


class FrontendAPIClientTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPIHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = ApiClient(f"http://127.0.0.1:{self.server.server_port}")

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()

    def test_local_client_disables_system_proxy(self):
        self.assertTrue(all(
            not getattr(handler, "proxies", {})
            for handler in self.client._opener.handlers
        ))

    def test_health_text_and_wait(self):
        self.assertEqual(self.client.health()["status"], "ok")
        submission = self.client.submit_text("问题")
        result = self.client.wait_for_task(submission["task_id"])

        self.assertEqual(result["result"]["answer_text"], "回答")
        self.assertEqual(self.server.last_json, {"text": "问题"})

    def test_audio_upload_uses_multipart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "question.wav"
            path.write_bytes(b"RIFF-data")

            submission = self.client.submit_audio(path)

        self.assertEqual(submission["task_id"], "audio-1")
        self.assertIn("multipart/form-data; boundary=", self.server.upload_content_type)
        self.assertIn(b"RIFF-data", self.server.upload_body)

    def test_unknown_task_raises_api_error(self):
        with self.assertRaises(ApiError) as context:
            self.client.get_task("missing")

        self.assertEqual(context.exception.status_code, 404)
        self.assertIn("Task not found", str(context.exception))


if __name__ == "__main__":
    unittest.main()
