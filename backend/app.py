from __future__ import annotations

from contextlib import asynccontextmanager
import io
from pathlib import Path
from uuid import uuid4
import wave

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.factory import create_default_manager
from backend.service import TaskManager, TaskStateError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class TextRequest(BaseModel):
    text: str = Field(min_length=1)


def create_app(manager: TaskManager | None = None, upload_dir: Path | None = None) -> FastAPI:
    owns_manager = manager is None
    if manager is None:
        manager = create_default_manager()
    upload_directory = upload_dir or PROJECT_ROOT / "logs" / "api" / "uploads"
    upload_directory.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if owns_manager:
            manager.close()

    app = FastAPI(title="EdgeVoice-AI", version="0.10.0", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/tasks/text", status_code=202)
    def create_text_task(request: TextRequest) -> dict:
        try:
            return manager.submit_text(request.text)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/api/tasks/audio", status_code=202)
    async def create_audio_task(file: UploadFile = File(...)) -> dict:
        if not file.filename or not file.filename.lower().endswith(".wav"):
            raise HTTPException(status_code=415, detail="Only WAV audio is accepted")
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="WAV upload exceeds 20 MiB")
        try:
            with wave.open(io.BytesIO(contents), "rb") as source:
                if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != 16000:
                    raise ValueError("Audio must be 16 kHz mono PCM16")
                if source.getnframes() == 0:
                    raise ValueError("Audio is empty")
        except (wave.Error, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        upload_path = upload_directory / f"{uuid4().hex}.wav"
        upload_path.write_bytes(contents)
        return manager.submit_audio(upload_path)

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str) -> dict:
        try:
            return manager.get(task_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Task not found") from error

    @app.post("/api/tasks/{task_id}/interrupt", status_code=202)
    def interrupt_task(task_id: str) -> dict:
        try:
            return manager.interrupt(task_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Task not found") from error
        except TaskStateError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.get("/api/session")
    def get_session() -> dict:
        return manager.session()

    @app.post("/api/session/clear")
    def clear_session() -> dict[str, str]:
        try:
            manager.clear()
        except TaskStateError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {"status": "cleared"}

    @app.post("/api/session/save")
    def save_session() -> dict[str, str]:
        try:
            manager.save()
        except (RuntimeError, TaskStateError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {"status": "saved", "path": str(manager.session_path)}

    @app.get("/api/audio/{filename}")
    def get_audio(filename: str) -> FileResponse:
        if not filename.startswith("turn-") or not filename.endswith(".wav") or not filename[5:-4].isdigit():
            raise HTTPException(status_code=404, detail="Audio not found")
        audio_path = manager.assistant.output_dir / filename
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Audio not found")
        return FileResponse(audio_path, media_type="audio/wav", filename=filename)

    return app


app = create_app()
