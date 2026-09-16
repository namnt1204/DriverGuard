import json
import sqlite3

from fastapi.testclient import TestClient

from backend.app.db.database import EventRepository
from backend.app.main import app
from edge.schemas.alert import AlertEvent
from edge.schemas.risk import RiskResult
from edge.schemas.temporal import TemporalMessage
from edge.schemas.vision import QualityResult, VisionMessage

FORBIDDEN = {"image", "frame", "base64", "embedding", "face_crop", "blob"}


def test_schemas_have_no_sensitive_fields() -> None:
    for schema in (QualityResult, VisionMessage, TemporalMessage, RiskResult, AlertEvent):
        fields = {name.lower() for name in schema.model_fields}
        assert not fields & FORBIDDEN, schema.__name__


def test_database_has_no_image_or_blob_columns(tmp_path) -> None:
    repository = EventRepository(tmp_path / "events.db")
    repository.initialize()
    with sqlite3.connect(repository.path) as connection:
        schema = list(connection.execute("PRAGMA table_info(events)"))
        columns = {row[1].lower() for row in schema}
        types = {row[2].upper() for row in schema}
    assert not columns & FORBIDDEN
    assert "BLOB" not in types


def test_database_creation_and_payload_are_metadata_only(tmp_path) -> None:
    repository = EventRepository(tmp_path / "nested" / "events.db")
    repository.initialize()
    repository.add_event({
        "timestamp": "2026-01-01T00:00:00+00:00",
        "event_type": "DROWSY",
        "duration_ms": 2000,
        "speed_kmh": 80,
        "risk_score": 0.7,
        "risk_level": "HIGH",
        "scenario": "DROWSY",
    })
    with sqlite3.connect(repository.path) as connection:
        stored_type, stored_json = connection.execute(
            "SELECT typeof(metadata_json), metadata_json FROM events"
        ).fetchone()
    assert stored_type == "text"
    assert all(word not in stored_json.lower() for word in FORBIDDEN)


def test_api_and_websocket_do_not_expose_frames() -> None:
    with TestClient(app) as client:
        assert not FORBIDDEN & set(json.dumps(client.get("/api/events").json()).lower().split('"'))
        with client.websocket_connect("/ws/telemetry") as socket:
            payload = socket.receive_json()
    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return {str(key).lower() for key in value} | set().union(
                *(keys(item) for item in value.values()), set()
            )
        if isinstance(value, list):
            return set().union(*(keys(item) for item in value), set())
        return set()

    assert not keys(payload) & FORBIDDEN
