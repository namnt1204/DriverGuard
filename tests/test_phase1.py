from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_and_dashboard() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert "DriverGuard" in client.get("/").text


def test_websocket_emits_metadata() -> None:
    with TestClient(app) as client:
        with client.websocket_connect("/ws/telemetry") as socket:
            message = socket.receive_json()
    assert message["risk_level"] == "LOW"
    assert not ({"frame", "image", "base64", "embedding"} & message.keys())

