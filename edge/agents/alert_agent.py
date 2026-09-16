from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from edge.schemas.alert import AlertEvent
from edge.schemas.risk import RiskResult


class AlertAgent:
    def __init__(self, config: dict[str, object]) -> None:
        self.cooldown = float(config["cooldown_seconds"])
        self.messages = config["messages"]
        self.last_alert_at = -1e9
        self.last_level = "LOW"
        self.active: AlertEvent | None = None

    async def start(self) -> None: pass
    async def stop(self) -> None: pass

    def process(self, risk: RiskResult, now: float | None = None) -> AlertEvent | None:
        clock = time.monotonic() if now is None else now
        if risk.risk_level == "LOW":
            self.active = None
            self.last_level = "LOW"
            return None
        severity = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        escalated = severity[risk.risk_level] > severity[self.last_level]
        if not escalated and clock - self.last_alert_at < self.cooldown:
            return self.active
        messages = self.messages
        assert isinstance(messages, dict)
        self.active = AlertEvent(alert_id=str(uuid.uuid4()), timestamp=datetime.now(timezone.utc).isoformat(),
                                 level=risk.risk_level, message=str(messages[risk.risk_level]),
                                 sound=risk.risk_level in {"HIGH", "CRITICAL"},
                                 vibration=risk.risk_level == "CRITICAL")
        self.last_alert_at = clock
        self.last_level = risk.risk_level
        return self.active

    def acknowledge(self, alert_id: str) -> bool:
        if self.active and self.active.alert_id == alert_id:
            self.active.acknowledged = True
            return True
        return False

