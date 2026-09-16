from __future__ import annotations

import asyncio
import ipaddress
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.app.db.database import EventRepository
from edge.event_bus import EventBus
from edge.orchestrator import EdgeOrchestrator

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = ROOT / "frontend" / "dist"
ASSET_DIR = FRONTEND_DIST / "assets"
DB_PATH = Path(os.getenv("DRIVERGUARD_DB", str(ROOT / "driverguard.db")))
try:
    CAMERA_INDEX = int(os.getenv("DRIVERGUARD_CAMERA", "0"))
except ValueError as error:
    raise RuntimeError("DRIVERGUARD_CAMERA must be an integer") from error
SOURCE = os.getenv("DRIVERGUARD_SOURCE", "simulation").strip().upper()

bus = EventBus()
repository = EventRepository(DB_PATH)
orchestrator = EdgeOrchestrator(
    bus,
    repository.add_event,
    camera_index=CAMERA_INDEX,
    initial_mode=SOURCE,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    repository.initialize()
    await orchestrator.start()
    yield
    await orchestrator.stop()


app = FastAPI(title="DriverGuard API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class FeedbackRequest(BaseModel):
    feedback: Literal["CORRECT", "FALSE_POSITIVE", "UNSURE"]


class ControlRequest(BaseModel):
    mode: Literal["SIMULATION", "LIVE_CV"] | None = None
    scenario: str | None = None
    speed_kmh: float | None = Field(default=None, ge=0, le=120, allow_inf_nan=False)


class SettingsRequest(BaseModel):
    ear_closed_threshold: float | None = Field(default=None, ge=.1, le=.4, allow_inf_nan=False)
    perclos_warning_threshold: float | None = Field(default=None, ge=.1, le=.8, allow_inf_nan=False)
    look_away_ms: float | None = Field(default=None, ge=200, le=10000, allow_inf_nan=False)
    phone_presence_ms: float | None = Field(default=None, ge=200, le=10000, allow_inf_nan=False)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "driverguard", "mode": orchestrator.mode}


@app.get("/api/events")
async def events(limit: int = 50) -> list[dict[str, object]]:
    return repository.list_events(min(max(limit, 1), 200))


@app.get("/api/control")
async def get_control() -> dict[str, object]:
    return orchestrator.status()


@app.post("/api/control")
async def set_control(body: ControlRequest) -> dict[str, object]:
    try:
        return orchestrator.configure(body.mode, body.scenario, body.speed_kmh)
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/trip/reset")
async def reset_trip() -> dict[str, object]:
    removed_events = repository.clear_events()
    return orchestrator.reset_trip() | {"removed_events": removed_events}


@app.get("/metrics")
async def metrics() -> dict[str, object]:
    return orchestrator.metrics() | {"feedback": repository.feedback_counts()}


@app.get("/api/settings")
async def get_settings() -> dict[str, float]:
    return orchestrator.settings()


@app.put("/api/settings")
async def put_settings(body: SettingsRequest) -> dict[str, float]:
    return orchestrator.update_settings(body.model_dump(exclude_none=True))


@app.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge(alert_id: str) -> dict[str, object]:
    if not orchestrator.acknowledge(alert_id):
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"ok": True, "alert_id": alert_id}


@app.post("/api/events/{event_id}/feedback")
async def feedback(event_id: int, body: FeedbackRequest) -> dict[str, object]:
    if not repository.add_feedback(event_id, body.feedback):
        raise HTTPException(status_code=404, detail="Event not found")
    return {"ok": True, "event_id": event_id, "feedback": body.feedback}


@app.websocket("/ws/telemetry")
async def telemetry_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        async for event in bus.subscribe():
            await websocket.send_json(event)
    except WebSocketDisconnect:
        return


@app.get("/api/preview.mjpeg", include_in_schema=False)
async def local_preview(request: Request) -> StreamingResponse:
    """Stream the latest annotated frame locally; nothing is persisted."""
    client_host = request.client.host if request.client else ""
    try:
        is_local = ipaddress.ip_address(client_host).is_loopback
    except ValueError:
        is_local = client_host in {"localhost", "testclient"}
    if not is_local:
        raise HTTPException(status_code=403, detail="Preview is available only on localhost")

    async def frames() -> AsyncIterator[bytes]:
        previous: bytes | None = None
        while True:
            if await request.is_disconnected():
                return
            jpeg = orchestrator.preview_jpeg()
            if jpeg is not None and jpeg is not previous:
                previous = jpeg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(1 / 15)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, max-age=0", "X-Content-Type-Options": "nosniff"},
    )


if ASSET_DIR.exists():
    app.mount("/assets", StaticFiles(directory=ASSET_DIR), name="assets")


@app.get("/", include_in_schema=False, response_model=None)
async def dashboard() -> HTMLResponse | FileResponse:
    index_html = FRONTEND_DIST / "index.html"
    if index_html.exists():
        return FileResponse(
            index_html,
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    return HTMLResponse(
        content="""
        <!doctype html>
        <html>
        <head><title>DriverGuard - Frontend Not Built</title></head>
        <body style="font-family: system-ui, sans-serif; background: #071015; color: #e9f3f5; padding: 40px; text-align: center;">
            <h1 style="color: #ff6b6b;">Frontend Build Missing</h1>
            <p>Production frontend assets were not found in <code>frontend/dist</code>.</p>
            <p>To generate the full React dashboard, run:</p>
            <pre style="background: #10232b; padding: 15px; border-radius: 8px; display: inline-block; color: #55e4b5;">cd frontend &amp;&amp; npm install &amp;&amp; npm run build</pre>
            <p>Or run the Vite dev server with <code>npm run dev</code> inside <code>frontend/</code> and access <a href="http://localhost:5173" style="color: #55e4b5;">http://localhost:5173</a>.</p>
        </body>
        </html>
        """,
        status_code=503,
    )
