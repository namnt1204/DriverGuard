from fastapi.testclient import TestClient

from backend.app.main import app, orchestrator
from edge.orchestrator import SCENARIOS, SCENARIO_SPEEDS


def observation(scenario: str, elapsed: float):
    orchestrator.configure(mode="SIMULATION", scenario=scenario)
    return orchestrator._simulation_observation(elapsed)  # noqa: SLF001 - deterministic fixture


def test_all_presentation_scenarios_emit_vision_metadata_not_risk() -> None:
    for scenario in SCENARIOS:
        message = observation(scenario, 2.0)
        fields = message.model_dump()
        assert "risk_score" not in fields
        assert "risk_level" not in fields
        assert orchestrator.can.speed_kmh == SCENARIO_SPEEDS[scenario]


def test_scenario_timelines_have_warmup_and_persistent_behavior() -> None:
    assert observation("BLINK", 1.1).eye_state == "CLOSED"
    assert observation("BLINK", 1.3).eye_state == "OPEN"
    assert observation("DROWSY", 0.5).eye_state == "OPEN"
    assert observation("DROWSY", 2.0).eye_state == "CLOSED"
    assert observation("YAWNING", 0.5).mouth_state == "NORMAL"
    assert observation("YAWNING", 1.5).mouth_state == "YAWN"
    assert abs(observation("LOOK_AWAY", 2.0).yaw or 0) > 25
    assert observation("PHONE_HIGHWAY", 0.3).phone_detected is False
    assert observation("PHONE_HIGHWAY", 2.0).phone_detected is True
    assert observation("SUNGLASSES", 2.0).eye_state == "UNKNOWN"


def test_reset_trip_returns_to_clean_normal_baseline() -> None:
    with TestClient(app) as client:
        client.post("/api/control", json={"scenario": "DROWSY"})
        response = client.post("/api/trip/reset")
        assert response.status_code == 200
        payload = response.json()
        assert payload["trip_reset"] is True
        assert payload["mode"] == "SIMULATION"
        assert payload["scenario"] == "NORMAL"
        assert payload["speed_kmh"] == 50
        assert client.get("/api/events").json() == []
