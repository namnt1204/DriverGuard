import time

from fastapi.testclient import TestClient

from backend.app.main import app


def wait_for_level(socket: object, expected: str, timeout: float = 4) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = socket.receive_json()  # type: ignore[attr-defined]
        if payload["risk_level"] == expected:
            return payload
    raise AssertionError(f"Did not reach {expected}")


def wait_for_phone_persistence(socket: object, minimum_ms: int = 1500) -> dict[str, object]:
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        payload = socket.receive_json()  # type: ignore[attr-defined]
        if payload["phone_duration_ms"] >= minimum_ms:
            return payload
    raise AssertionError("Phone scenario did not reach persistence threshold")


def test_drowsy_scenario_reaches_high_without_single_frame_alert() -> None:
    with TestClient(app) as client:
        client.post("/api/control", json={"mode": "SIMULATION", "scenario": "DROWSY", "speed_kmh": 50})
        with client.websocket_connect("/ws/telemetry") as socket:
            first = socket.receive_json()
            assert first["risk_level"] == "LOW"
            high = wait_for_level(socket, "HIGH")
            assert high["eye_closed_duration_ms"] >= 1400


def test_phone_highway_risk_exceeds_phone_parked() -> None:
    with TestClient(app) as client:
        client.post("/api/control", json={"scenario": "PHONE_PARKED"})
        with client.websocket_connect("/ws/telemetry") as socket:
            parked = wait_for_phone_persistence(socket)
        client.post("/api/control", json={"scenario": "PHONE_HIGHWAY"})
        with client.websocket_connect("/ws/telemetry") as socket:
            highway = wait_for_phone_persistence(socket)
    assert parked["speed_kmh"] == 0
    assert highway["speed_kmh"] == 80
    assert highway["risk_score"] > parked["risk_score"]
    assert parked["risk_level"] == "LOW"
    assert highway["risk_level"] == "HIGH"
