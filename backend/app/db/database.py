from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import Lock
from typing import Any


class EventRepository:
    """SQLite metadata store. The schema deliberately has no image/blob columns."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = Lock()

    def initialize(self) -> None:
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    speed_kmh REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    feedback TEXT
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, check_same_thread=False, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) | {"metadata": json.loads(row["metadata_json"])} for row in rows]

    def add_event(self, event: dict[str, Any]) -> int:
        safe_metadata = {k: v for k, v in event.items() if k not in {
            "timestamp", "event_type", "duration_ms", "speed_kmh", "risk_score", "risk_level"
        }}
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO events
                (timestamp, event_type, duration_ms, speed_kmh, risk_score, risk_level, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (event["timestamp"], event["event_type"], event.get("duration_ms", 0),
                 event["speed_kmh"], event["risk_score"], event["risk_level"],
                 json.dumps(safe_metadata)),
            )
            return int(cursor.lastrowid)

    def feedback_counts(self) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT feedback, COUNT(*) count FROM events WHERE feedback IS NOT NULL GROUP BY feedback"
            ).fetchall()
        return {str(row["feedback"]): int(row["count"]) for row in rows}

    def clear_events(self) -> int:
        """Clear metadata events when the presenter explicitly resets a trip."""
        with self._lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM events")
            return cursor.rowcount

    def add_feedback(self, event_id: int, feedback: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "UPDATE events SET feedback = ? WHERE id = ?", (feedback, event_id)
            )
            return cursor.rowcount == 1
