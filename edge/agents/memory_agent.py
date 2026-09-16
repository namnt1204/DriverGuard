from __future__ import annotations

import time
from collections import deque

from edge.schemas.risk import RiskResult
from edge.schemas.temporal import TemporalFeatures


class MemoryAgent:
    def __init__(self) -> None:
        self.started_at = time.monotonic()
        self.warning_count = 0
        self.fatigue_history: deque[dict[str, float]] = deque(maxlen=120)
        self.ewma_fatigue = 0.0

    async def start(self) -> None: pass
    async def stop(self) -> None: pass

    def process(self, temporal: TemporalFeatures, risk: RiskResult, now: float) -> dict[str, object]:
        self.ewma_fatigue = 0.2 * risk.fatigue_score + 0.8 * self.ewma_fatigue
        self.fatigue_history.append({"t": now, "value": risk.fatigue_score})
        return {"trip_duration_minutes": (time.monotonic() - self.started_at) / 60,
                "yawn_count": temporal.yawns_5m, "warning_count": self.warning_count,
                "fatigue_trend": self.ewma_fatigue, "fatigue_history": list(self.fatigue_history)}

