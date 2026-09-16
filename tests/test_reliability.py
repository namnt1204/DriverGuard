import asyncio
import time

import pytest
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from edge.event_bus import EventBus
from edge.orchestrator import EdgeOrchestrator
from edge.schemas.vision import VisionResult

EXPECTED_TELEMETRY = {
    "mode", "scenario", "speed_kmh", "eye_state", "perclos_60s",
    "look_away_duration_ms", "phone_detected", "fatigue_trend",
    "mouth_state", "yawn_duration_ms", "yawns_5m",
    "head_pose", "head_down_duration_ms", "neck_tilt_duration_ms",
    "head_slump_duration_ms",
    "risk_score", "risk_level", "active_alert",
    "phone_detector_status",
}


def test_frontend_backend_contract_has_required_routes_and_fields() -> None:
    with TestClient(app) as client:
        paths = client.get("/openapi.json").json()["paths"]
        for path in (
            "/api/control", "/api/trip/reset", "/api/events",
            "/api/events/{event_id}/feedback",
            "/api/alerts/{alert_id}/acknowledge", "/metrics",
        ):
            assert path in paths
        assert client.get("/api/health").json()["mode"] == "SIMULATION"
        with client.websocket_connect("/ws/telemetry") as socket:
            payload = socket.receive_json()
    assert EXPECTED_TELEMETRY <= payload.keys()


def test_api_rejects_invalid_numeric_controls() -> None:
    with TestClient(app) as client:
        assert client.post("/api/control", json={"speed_kmh": -1}).status_code == 422
        assert client.post("/api/control", json={"speed_kmh": 121}).status_code == 422
        assert client.put(
            "/api/settings", json={"ear_closed_threshold": 2}
        ).status_code == 422


@pytest.mark.asyncio
async def test_event_bus_drops_oldest_instead_of_growing_unbounded() -> None:
    bus = EventBus(maxsize=4)
    subscription = bus.subscribe()
    first = asyncio.create_task(anext(subscription))
    await asyncio.sleep(0)
    for index in range(10):
        await bus.publish({"index": index})
    assert (await first)["index"] == 6
    assert [(await anext(subscription))["index"] for _ in range(3)] == [7, 8, 9]
    await subscription.aclose()


@pytest.mark.asyncio
async def test_blocking_worker_does_not_block_event_loop() -> None:
    orchestrator = EdgeOrchestrator(EventBus())
    worker = asyncio.create_task(orchestrator._in_worker(time.sleep, 0.08))  # noqa: SLF001
    await asyncio.sleep(0.01)
    assert worker.done() is False
    heartbeat = time.perf_counter()
    await asyncio.sleep(0.01)
    assert time.perf_counter() - heartbeat < 0.06
    await worker


@pytest.mark.asyncio
async def test_shutdown_releases_camera() -> None:
    class FakeCapture:
        released = False

        def release(self) -> None:
            self.released = True

    orchestrator = EdgeOrchestrator(EventBus())
    capture = FakeCapture()
    orchestrator._capture = capture  # type: ignore[assignment]  # noqa: SLF001
    await orchestrator.stop()
    assert capture.released is True
    assert orchestrator.camera_status == "OFF"


def test_invalid_source_fails_fast() -> None:
    with pytest.raises(ValueError, match="DRIVERGUARD_SOURCE"):
        EdgeOrchestrator(EventBus(), initial_mode="INVALID")


def test_live_phone_detection_uses_enter_and_exit_debounce() -> None:
    class Capture:
        def isOpened(self) -> bool: return True
        def read(self): return True, np.zeros((32, 32, 3), dtype=np.uint8)

    class Quality:
        def process(self, _frame): return object()

    class Vision:
        def process(self, _frame, _quality): return VisionResult(face_detected=True, face_confidence=1)

    class Detector:
        available = True
        results = iter([(True, .8), (True, .9), (False, 0), (False, 0), (False, 0)])
        def process(self, _frame): return next(self.results)

    orchestrator = EdgeOrchestrator(EventBus())
    orchestrator._capture = Capture()  # type: ignore[assignment]  # noqa: SLF001
    orchestrator.quality = Quality()  # type: ignore[assignment]
    orchestrator.vision = Vision()  # type: ignore[assignment]
    orchestrator.phone_detector = Detector()  # type: ignore[assignment]
    orchestrator.thresholds["phone"]["detection_interval_ms"] = 0

    assert orchestrator._read_and_process_frame().phone_detected is False  # noqa: SLF001
    assert orchestrator._read_and_process_frame().phone_detected is True  # noqa: SLF001
    assert orchestrator._read_and_process_frame().phone_detected is True  # noqa: SLF001
    assert orchestrator._read_and_process_frame().phone_detected is True  # noqa: SLF001
    assert orchestrator._read_and_process_frame().phone_detected is False  # noqa: SLF001
